//! Runtime-selected native CPU batches. Each lane uses the same IEEE operation
//! as the scalar path: no contraction, approximation, precision change or
//! reduction reordering. Validation is fused before private-buffer publication.
//! Other architectures, short arrays and unavailable AVX2 use portable kernels.
use crate::object::{BinaryArithmetic as B, UnaryArithmetic as U};
/// Returns None without touching the destination when no vector implementation
/// applies. Otherwise appends initialized entries and reports their finite validity.
pub(super) fn f32_binary<const OP: u8, const ZERO_PREFIX: bool>(
    source: &[f32],
    right: &[f32],
    scalar: Option<f32>,
    output: &mut Vec<f32>,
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
                (true, true) => f32_binary_avx2::<OP, ZERO_PREFIX, true, true>(
                    source, right, scalar, output, check,
                ),
                (true, false) => f32_binary_avx2::<OP, ZERO_PREFIX, true, false>(
                    source, right, scalar, output, check,
                ),
                (false, true) => f32_binary_avx2::<OP, ZERO_PREFIX, false, true>(
                    source, right, scalar, output, check,
                ),
                (false, false) => f32_binary_avx2::<OP, ZERO_PREFIX, false, false>(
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
unsafe fn f32_binary_avx2<
    const OP: u8,
    const ZERO_PREFIX: bool,
    const SCALAR: bool,
    const CHECK: bool,
>(
    source: &[f32],
    right: &[f32],
    scalar: Option<f32>,
    output: &mut Vec<f32>,
    _check: bool,
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: each full chunk lies inside the source slice and spare output
    // allocation. Source/output cannot alias through these safe input borrows.
    // f32/f64 admit every initialized bit pattern, including failed candidates.
    unsafe {
        let check = CHECK;
        let mut valid = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        let infinity = _mm256_set1_ps(f32::INFINITY);
        let sign = _mm256_set1_ps(-0.0);
        let mut position = 0;
        let previous = output.len();
        let pointer = output.as_mut_ptr().add(previous);
        let fixed = _mm256_set1_ps(scalar.unwrap_or(0.0));
        while position + 8 <= source.len() {
            let left = _mm256_loadu_ps(source.as_ptr().add(position));
            let right = if SCALAR {
                fixed
            } else {
                _mm256_loadu_ps(right.as_ptr().add(position))
            };
            let value = if OP == B::Addition as u8 {
                _mm256_add_ps(left, right)
            } else if OP == B::Subtraction as u8 {
                _mm256_sub_ps(left, right)
            } else if OP == B::Multiplication as u8 {
                _mm256_mul_ps(left, right)
            } else {
                _mm256_div_ps(left, right)
            };
            let value = if ZERO_PREFIX {
                _mm256_add_ps(_mm256_setzero_ps(), value)
            } else {
                value
            };
            _mm256_storeu_ps(pointer.add(position), value);
            if check {
                valid = _mm256_and_ps(
                    valid,
                    _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_andnot_ps(sign, value), infinity),
                );
            }
            position += 8;
        }
        let mut finite = !check || _mm256_movemask_ps(valid) == 255;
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
/// Returns None without touching the destination when no vector implementation
/// applies. Otherwise appends initialized entries and reports their finite validity.
pub(super) fn f32_unary<const OP: u8>(
    source: &[f32],
    output: &mut Vec<f32>,
    check: bool,
) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    if source.len() >= 32
        && output.is_empty()
        && output.capacity() >= source.len()
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: runtime feature detection establishes AVX2. The private kernel
        // initializes at most the proved capacity and reads only source slices.
        return Some(unsafe {
            if check {
                f32_unary_avx2::<OP, true>(source, output, check)
            } else {
                f32_unary_avx2::<OP, false>(source, output, check)
            }
        });
    }
    let _ = (source, output, check);
    None
}
/// Unaligned vector loads/stores permit ordinary native Vec alignment. The
/// caller proves capacity, lengths, unique output and AVX2 availability.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f32_unary_avx2<const OP: u8, const CHECK: bool>(
    source: &[f32],
    output: &mut Vec<f32>,
    _check: bool,
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: each full chunk lies inside the source slice and spare output
    // allocation. Source/output cannot alias through these safe input borrows.
    // f32/f64 admit every initialized bit pattern, including failed candidates.
    unsafe {
        let check = CHECK;
        let mut valid = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        let infinity = _mm256_set1_ps(f32::INFINITY);
        let sign = _mm256_set1_ps(-0.0);
        let mut position = 0;
        let pointer = output.as_mut_ptr();
        while position + 8 <= source.len() {
            let value = _mm256_loadu_ps(source.as_ptr().add(position));
            let value = if OP == U::SquareRoot as u8 {
                _mm256_sqrt_ps(value)
            } else if OP == U::SquaredMagnitude as u8 {
                _mm256_mul_ps(value, value)
            } else if OP == U::Negation as u8 {
                _mm256_xor_ps(value, sign)
            } else if OP == U::AbsoluteValue as u8 {
                _mm256_andnot_ps(sign, value)
            } else if OP == U::Floor as u8 {
                _mm256_floor_ps(value)
            } else if OP == U::Ceiling as u8 {
                _mm256_ceil_ps(value)
            } else if OP == U::Truncation as u8 {
                _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(value)
            } else if OP == U::NearestInteger as u8 {
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(value)
            } else {
                value
            };
            _mm256_storeu_ps(pointer.add(position), value);
            if check {
                valid = _mm256_and_ps(
                    valid,
                    _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_andnot_ps(sign, value), infinity),
                );
            }
            position += 8;
        }
        let mut finite = !check || _mm256_movemask_ps(valid) == 255;
        while position < source.len() {
            let value = <f32 as super::arithmetic::Arithmetic>::real_unary_candidate::<OP>(
                source[position],
            );
            pointer.add(position).write(value);
            if check {
                finite &= value.is_finite();
            }
            position += 1;
        }
        // Every new slot was written above; the buffer remains private until its
        // caller rejects nonfinite candidates or publishes the validated owner.
        output.set_len(source.len());
        finite
    }
}
/// Returns None without touching the destination when no vector implementation
/// applies. Otherwise appends initialized entries and reports their finite validity.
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
        if let Some(value) = scalar
            && OP != B::Division as u8
            && super::cpu_bulk_sse2::prefers_output(output.as_ptr().wrapping_add(output.len()))
        {
            return Some(super::cpu_bulk_sse2::scalar_binary::<OP, ZERO_PREFIX>(
                source, value, output, check,
            ));
        }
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
        let mut valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        let infinity = _mm256_set1_pd(f64::INFINITY);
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
                valid = _mm256_and_pd(
                    valid,
                    _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, value), infinity),
                );
            }
            position += 4;
        }
        let mut finite = !check || _mm256_movemask_pd(valid) == 15;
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
/// Returns None without touching the destination when no vector implementation
/// applies. Otherwise appends initialized entries and reports their finite validity.
pub(super) fn f64_unary<const OP: u8>(
    source: &[f64],
    output: &mut Vec<f64>,
    check: bool,
) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    if source.len() >= 32
        && output.is_empty()
        && output.capacity() >= source.len()
        && std::arch::is_x86_feature_detected!("avx2")
    {
        if (OP == U::SquaredMagnitude as u8
            || OP == U::Negation as u8
            || OP == U::AbsoluteValue as u8)
            && super::cpu_bulk_sse2::prefers_output(output.as_ptr())
        {
            return Some(super::cpu_bulk_sse2::unary::<OP>(source, output, check));
        }
        // SAFETY: runtime feature detection establishes AVX2. The private kernel
        // initializes at most the proved capacity and reads only source slices.
        return Some(unsafe {
            if check {
                f64_unary_avx2::<OP, true>(source, output, check)
            } else {
                f64_unary_avx2::<OP, false>(source, output, check)
            }
        });
    }
    let _ = (source, output, check);
    None
}
/// Unaligned vector loads/stores permit ordinary native Vec alignment. The
/// caller proves capacity, lengths, unique output and AVX2 availability.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f64_unary_avx2<const OP: u8, const CHECK: bool>(
    source: &[f64],
    output: &mut Vec<f64>,
    _check: bool,
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: each full chunk lies inside the source slice and spare output
    // allocation. Source/output cannot alias through these safe input borrows.
    // f32/f64 admit every initialized bit pattern, including failed candidates.
    unsafe {
        let check = CHECK;
        let mut valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        let infinity = _mm256_set1_pd(f64::INFINITY);
        let sign = _mm256_set1_pd(-0.0);
        let mut position = 0;
        let pointer = output.as_mut_ptr();
        while position + 4 <= source.len() {
            let value = _mm256_loadu_pd(source.as_ptr().add(position));
            let value = if OP == U::SquareRoot as u8 {
                _mm256_sqrt_pd(value)
            } else if OP == U::SquaredMagnitude as u8 {
                _mm256_mul_pd(value, value)
            } else if OP == U::Negation as u8 {
                _mm256_xor_pd(value, sign)
            } else if OP == U::AbsoluteValue as u8 {
                _mm256_andnot_pd(sign, value)
            } else if OP == U::Floor as u8 {
                _mm256_floor_pd(value)
            } else if OP == U::Ceiling as u8 {
                _mm256_ceil_pd(value)
            } else if OP == U::Truncation as u8 {
                _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(value)
            } else if OP == U::NearestInteger as u8 {
                _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(value)
            } else {
                value
            };
            _mm256_storeu_pd(pointer.add(position), value);
            if check {
                valid = _mm256_and_pd(
                    valid,
                    _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, value), infinity),
                );
            }
            position += 4;
        }
        let mut finite = !check || _mm256_movemask_pd(valid) == 15;
        while position < source.len() {
            let value = <f64 as super::arithmetic::Arithmetic>::real_unary_candidate::<OP>(
                source[position],
            );
            pointer.add(position).write(value);
            if check {
                finite &= value.is_finite();
            }
            position += 1;
        }
        // Every new slot was written above; the buffer remains private until its
        // caller rejects nonfinite candidates or publishes the validated owner.
        output.set_len(source.len());
        finite
    }
}
