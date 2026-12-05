use crate::{B,U};
pub(super) fn f64_binary<const OP: u8, const ZERO_PREFIX: bool>(
    source: &[f64],
    right: &[f64],
    scalar: Option<f64>,
    output: &mut Vec<f64>,
    check: bool,
) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    if source.len() >= 32
        && output.capacity() - output.len() >= source.len()
        && (scalar.is_some() || right.len() == source.len())
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: runtime feature detection establishes AVX2. The private kernel
        // initializes at most the proved capacity and reads only source slices.
        return Some(unsafe {
            match (scalar.is_some(), check) {
                (true, true) => f64_binary_avx2::<OP, ZERO_PREFIX, true, true>(
                    source, right, scalar, output, check,
                ),
                (true, false) => f64_binary_avx2::<OP, ZERO_PREFIX, true, false>(
                    source, right, scalar, output, check,
                ),
                (false, true) => f64_binary_avx2::<OP, ZERO_PREFIX, false, true>(
                    source, right, scalar, output, check,
                ),
                (false, false) => f64_binary_avx2::<OP, ZERO_PREFIX, false, false>(
                    source, right, scalar, output, check,
                ),
            }
        });
    }
    let _ = (source, right, scalar, output, check);
    None
}
/// Unaligned vector loads/stores permit ordinary native Vec alignment. The
/// caller proves capacity, lengths, unique output and AVX2 availability.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f64_binary_avx2<
    const OP: u8,
    const ZERO_PREFIX: bool,
    const SCALAR: bool,
    const CHECK: bool,
>(
    source: &[f64],
    right: &[f64],
    scalar: Option<f64>,
    output: &mut Vec<f64>,
    _check: bool,
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: each full chunk lies inside the source slice and spare output
    // allocation. Source/output cannot alias through these safe input borrows.
    // f32/f64 admit every initialized bit pattern, including failed candidates.
    unsafe {
        let check = CHECK;
        let mut maximum_exponent = _mm256_setzero_si256();
        let exponent_mask = _mm256_set1_epi64x(f64::INFINITY.to_bits() as i64);
        let sign = _mm256_set1_pd(-0.0);
        let mut position = 0;
        let previous = output.len();
        let pointer = output.as_mut_ptr().add(previous);
        let fixed = _mm256_set1_pd(scalar.unwrap_or(0.0));
        while position + 4 <= source.len() {
            let left = _mm256_loadu_pd(source.as_ptr().add(position));
            let right = if SCALAR {
                fixed
            } else {
                _mm256_loadu_pd(right.as_ptr().add(position))
            };
            let value = if OP == B::Addition as u8 {
                _mm256_add_pd(left, right)
            } else if OP == B::Subtraction as u8 {
                _mm256_sub_pd(left, right)
            } else if OP == B::Multiplication as u8 {
                _mm256_mul_pd(left, right)
            } else {
                _mm256_div_pd(left, right)
            };
            let value = if ZERO_PREFIX {
                _mm256_add_pd(_mm256_setzero_pd(), value)
            } else {
                value
            };
            _mm256_storeu_pd(pointer.add(position), value);
            if check {
                maximum_exponent = _mm256_max_epu32(
                    maximum_exponent,
                    _mm256_and_si256(_mm256_castpd_si256(value), exponent_mask),
                );
            }
            position += 4;
        }
        let mut finite = !check || _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(maximum_exponent, exponent_mask))) == 0;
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
        output.set_len(previous + source.len());
        finite
    }
}
