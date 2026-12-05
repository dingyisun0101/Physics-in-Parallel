use crate::{B,U};
pub(super) fn f64_binary<const OP: u8, const ZERO_PREFIX: bool>(source:&[f64],right:&[f64],scalar:Option<f64>,output:&mut Vec<f64>,check:bool)->Option<bool>{
 if source.len()<32 || output.capacity()-output.len()<source.len() || (scalar.is_none() && right.len()!=source.len()) || !std::arch::is_x86_feature_detected!("sse4.1") {return None;}
 let previous=output.len();
 let spare=&mut output.spare_capacity_mut()[..source.len()];
 let valid=unsafe {match (scalar.is_some(),check) {
  (true,true)=>f64_binary_sse41::<OP,ZERO_PREFIX,true,true>(source,right,scalar,spare,check),
  (true,false)=>f64_binary_sse41::<OP,ZERO_PREFIX,true,false>(source,right,scalar,spare,check),
  (false,true)=>f64_binary_sse41::<OP,ZERO_PREFIX,false,true>(source,right,scalar,spare,check),
  (false,false)=>f64_binary_sse41::<OP,ZERO_PREFIX,false,false>(source,right,scalar,spare,check),
 }};
 unsafe {output.set_len(previous+source.len());}
 Some(valid)
}
#[cfg(target_arch="x86_64")]
#[target_feature(enable="sse4.1")]
unsafe fn f64_binary_sse41<
    const OP: u8,
    const ZERO_PREFIX: bool,
    const SCALAR: bool,
    const CHECK: bool,
>(
    source: &[f64],
    right: &[f64],
    scalar: Option<f64>,
    output: &mut [std::mem::MaybeUninit<f64>],
    _check: bool,
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: each full chunk lies inside the source slice and spare output
    // allocation. Source/output cannot alias through these safe input borrows.
    // f32/f64 admit every initialized bit pattern, including failed candidates.
    unsafe {
        let check = CHECK;
        let mut maximum_exponent = _mm_setzero_si128();
        let exponent_mask = _mm_set1_epi64x(f64::INFINITY.to_bits() as i64);
        let sign = _mm_set1_pd(-0.0);
        let mut position = 0;
        let previous = 0;
        let pointer = output.as_mut_ptr().cast::<f64>().add(previous);
        let fixed = _mm_set1_pd(scalar.unwrap_or(0.0));
        while position + 2 <= source.len() {
            let left = _mm_loadu_pd(source.as_ptr().add(position));
            let right = if SCALAR {
                fixed
            } else {
                _mm_loadu_pd(right.as_ptr().add(position))
            };
            let value = if OP == B::Addition as u8 {
                _mm_add_pd(left, right)
            } else if OP == B::Subtraction as u8 {
                _mm_sub_pd(left, right)
            } else if OP == B::Multiplication as u8 {
                _mm_mul_pd(left, right)
            } else {
                _mm_div_pd(left, right)
            };
            let value = if ZERO_PREFIX {
                _mm_add_pd(_mm_setzero_pd(), value)
            } else {
                value
            };
            _mm_storeu_pd(pointer.add(position), value);
            if check {
                maximum_exponent = _mm_max_epu32(
                    maximum_exponent,
                    _mm_and_si128(_mm_castpd_si128(value), exponent_mask),
                );
            }
            position += 2;
        }
        let mut finite = !check || _mm_movemask_pd(_mm_castsi128_pd(_mm_cmpeq_epi64(maximum_exponent, exponent_mask))) == 0;
        while position < source.len() {
            let left = source[position];
            let right = if SCALAR {
                scalar.unwrap_or(0.0)
            } else {
                right[position]
            };
            let value = if OP == B::Addition as u8 {
                left + right
            } else if OP == B::Subtraction as u8 {
                left - right
            } else if OP == B::Multiplication as u8 {
                left * right
            } else {
                left / right
            };
            let value = if ZERO_PREFIX { 0.0 + value } else { value };
            pointer.add(position).write(value);
            if check {
                finite &= value.is_finite();
            }
            position += 1;
        }
        // Every new slot was written above; the buffer remains private until its
        // caller rejects nonfinite candidates or publishes the validated owner.
        debug_assert_eq!(output.len(), source.len());
        finite
    }
}
