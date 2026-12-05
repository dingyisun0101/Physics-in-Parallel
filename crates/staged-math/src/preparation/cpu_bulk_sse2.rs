//! Native double batches for the measured 128-bit-aligned store regime.
//! Only register width and exact bit validation differ from the AVX2 path.
use crate::object::{BinaryArithmetic as Binary, UnaryArithmetic as Unary};
use std::{arch::x86_64::*, mem::MaybeUninit};

/// Ordinary Vec buffers need not have 256-bit alignment. The measured 128-bit
/// path avoids the slower store regime for an address aligned to 128 but not
/// 256 bits; other addresses retain the established AVX2 implementation.
#[inline]
pub(super) fn prefers_output(pointer: *const f64) -> bool {
    pointer as usize % std::mem::align_of::<__m256d>() == std::mem::align_of::<__m128d>()
}

/// Appends independent scalar actions under the caller's capacity proof. A false
/// result leaves initialized private candidates for the existing diagnostic replay.
pub(super) fn scalar_binary<const OP: u8, const ZERO_PREFIX: bool>(
    source: &[f64],
    scalar: f64,
    output: &mut Vec<f64>,
    check: bool,
) -> bool {
    let previous = output.len();
    let spare = &mut output.spare_capacity_mut()[..source.len()];
    let valid = if check {
        binary::<OP, ZERO_PREFIX, true>(source, scalar, spare)
    } else {
        binary::<OP, ZERO_PREFIX, false>(source, scalar, spare)
    };
    // SAFETY: both kernels initialize every spare slot, including invalid f64
    // candidates. They remain private until the owning mathematical check passes.
    unsafe { output.set_len(previous + source.len()) };
    valid
}

/// Appends native squares or exact sign-bit operations. The width choice changes
/// neither represented bits nor validation; every candidate remains private.
pub(super) fn unary<const OP: u8>(source: &[f64], output: &mut Vec<f64>, check: bool) -> bool {
    assert!(
        OP == Unary::SquaredMagnitude as u8
            || OP == Unary::Negation as u8
            || OP == Unary::AbsoluteValue as u8
    );
    let previous = output.len();
    let spare = &mut output.spare_capacity_mut()[..source.len()];
    let valid = if check {
        unary_into::<OP, true>(source, spare)
    } else {
        unary_into::<OP, false>(source, spare)
    };
    // SAFETY: every slot was initialized as an f64, regardless of its finite status.
    unsafe { output.set_len(previous + source.len()) };
    valid
}

/// The exponent occupies the high 16-bit word and is always nonnegative after
/// masking. Its signed 16-bit maximum equals the all-ones exponent iff at least
/// one candidate is infinite or NaN. Other words stay zero. This is an exact
/// validity reduction, with no floating-point reassociation or false positives.
#[inline]
unsafe fn include_exponent(maximum: __m128i, value: __m128d, mask: __m128i) -> __m128i {
    // SAFETY: SSE2 is mandatory on this module's x86-64 target.
    unsafe { _mm_max_epi16(maximum, _mm_and_si128(_mm_castpd_si128(value), mask)) }
}

/// Only the upper 32-bit comparison of each f64 contributes to movemask_pd.
#[inline]
unsafe fn finite_exponents(maximum: __m128i, mask: __m128i) -> bool {
    // SAFETY: no memory is accessed; masked exponent words were built above.
    unsafe { _mm_movemask_pd(_mm_castsi128_pd(_mm_cmpeq_epi32(maximum, mask))) == 0 }
}

/// Concrete native slices make the independently owned output borrow explicit.
fn binary<const OP: u8, const ZERO_PREFIX: bool, const CHECK: bool>(
    source: &[f64],
    scalar: f64,
    output: &mut [MaybeUninit<f64>],
) -> bool {
    assert!(output.len() >= source.len());
    // SAFETY: x86-64 supplies SSE2. Each full pair is in the input and spare
    // output spans; unaligned loads/stores support every valid slice address.
    unsafe {
        let fixed = _mm_set1_pd(scalar);
        let mask = _mm_set1_epi64x(f64::INFINITY.to_bits() as i64);
        let mut maximum = _mm_setzero_si128();
        let pointer = output.as_mut_ptr().cast::<f64>();
        let mut position = 0;
        while position + 2 <= source.len() {
            let left = _mm_loadu_pd(source.as_ptr().add(position));
            let value = if OP == Binary::Addition as u8 {
                _mm_add_pd(left, fixed)
            } else if OP == Binary::Subtraction as u8 {
                _mm_sub_pd(left, fixed)
            } else if OP == Binary::Multiplication as u8 {
                _mm_mul_pd(left, fixed)
            } else {
                _mm_div_pd(left, fixed)
            };
            let value = if ZERO_PREFIX {
                _mm_add_pd(_mm_setzero_pd(), value)
            } else {
                value
            };
            _mm_storeu_pd(pointer.add(position), value);
            if CHECK {
                maximum = include_exponent(maximum, value, mask);
            }
            position += 2;
        }
        let mut finite = !CHECK || finite_exponents(maximum, mask);
        while position < source.len() {
            let value = if OP == Binary::Addition as u8 {
                source[position] + scalar
            } else if OP == Binary::Subtraction as u8 {
                source[position] - scalar
            } else if OP == Binary::Multiplication as u8 {
                source[position] * scalar
            } else {
                source[position] / scalar
            };
            let value = if ZERO_PREFIX { 0.0 + value } else { value };
            pointer.add(position).write(value);
            if CHECK {
                finite &= value.is_finite();
            }
            position += 1;
        }
        finite
    }
}

/// Squares use native multiplication; negation/absolute value change only the
/// sign bit. Every full pair and tail retains the exact finite-status rule.
fn unary_into<const OP: u8, const CHECK: bool>(
    source: &[f64],
    output: &mut [MaybeUninit<f64>],
) -> bool {
    assert!(output.len() >= source.len());
    // SAFETY: full pairs and the scalar tail stay within both proved spans.
    unsafe {
        let mask = _mm_set1_epi64x(f64::INFINITY.to_bits() as i64);
        let sign = _mm_set1_pd(-0.0);
        let mut maximum = _mm_setzero_si128();
        let pointer = output.as_mut_ptr().cast::<f64>();
        let mut position = 0;
        while position + 2 <= source.len() {
            let value = _mm_loadu_pd(source.as_ptr().add(position));
            let value = if OP == Unary::Negation as u8 {
                _mm_xor_pd(value, sign)
            } else if OP == Unary::AbsoluteValue as u8 {
                _mm_andnot_pd(sign, value)
            } else {
                _mm_mul_pd(value, value)
            };
            _mm_storeu_pd(pointer.add(position), value);
            if CHECK {
                maximum = include_exponent(maximum, value, mask);
            }
            position += 2;
        }
        let mut finite = !CHECK || finite_exponents(maximum, mask);
        while position < source.len() {
            let value = if OP == Unary::Negation as u8 {
                -source[position]
            } else if OP == Unary::AbsoluteValue as u8 {
                source[position].abs()
            } else {
                source[position] * source[position]
            };
            pointer.add(position).write(value);
            if CHECK {
                finite &= value.is_finite();
            }
            position += 1;
        }
        finite
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Vector pairs, scalar tails, offsets, signed zeros, exponent mixtures and
    /// invalid candidates must agree with the scalar operation and finite predicate.
    #[test]
    fn native_bits_and_finite_status_survive_every_pair_and_tail_position() {
        for length in [0, 1, 2, 3, 7, 31, 32, 33, 64, 65] {
            let mut source: Vec<_> = (0..length)
                .map(|entry| match entry % 8 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f64::MIN_POSITIVE,
                    3 => f64::from_bits(1),
                    4 => f64::MAX / 4.0,
                    5 => -f64::MAX / 4.0,
                    6 => 1.25,
                    _ => -3.5,
                })
                .collect();
            for prefix in [0, 1, 2, 3] {
                verify::<{ Binary::Addition as u8 }, false>(&source, prefix, 2.0);
                verify::<{ Binary::Subtraction as u8 }, false>(&source, prefix, 2.0);
                verify::<{ Binary::Multiplication as u8 }, false>(&source, prefix, 0.5);
                verify::<{ Binary::Multiplication as u8 }, true>(&source, prefix, 0.5);
                verify_square(&source, prefix);
                verify_bits::<{ Unary::Negation as u8 }>(&source, prefix);
                verify_bits::<{ Unary::AbsoluteValue as u8 }>(&source, prefix);
            }
            for position in 0..length {
                let old = source[position];
                for invalid in [f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                    source[position] = invalid;
                    verify::<{ Binary::Addition as u8 }, false>(&source, 1, 2.0);
                    verify::<{ Binary::Multiplication as u8 }, true>(&source, 1, 2.0);
                    verify_square(&source, 1);
                    verify_bits::<{ Unary::Negation as u8 }>(&source, 1);
                    verify_bits::<{ Unary::AbsoluteValue as u8 }>(&source, 1);
                }
                source[position] = old;
            }
        }
    }
    fn same_bits(actual: &[f64], expected: &[f64]) {
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
        }
    }
    fn verify<const OP: u8, const PREFIX: bool>(source: &[f64], prefix: usize, scalar: f64) {
        let expected: Vec<_> = source
            .iter()
            .map(|value| {
                let value = if OP == Binary::Addition as u8 {
                    *value + scalar
                } else if OP == Binary::Subtraction as u8 {
                    *value - scalar
                } else {
                    *value * scalar
                };
                if PREFIX { 0.0 + value } else { value }
            })
            .collect();
        let mut output = Vec::with_capacity(prefix + source.len());
        output.resize(prefix, 19.0);
        assert_eq!(
            scalar_binary::<OP, PREFIX>(source, scalar, &mut output, true),
            expected.iter().all(|v| v.is_finite())
        );
        assert_eq!(&output[..prefix], vec![19.0; prefix]);
        same_bits(&output[prefix..], &expected);
    }
    fn verify_square(source: &[f64], prefix: usize) {
        let expected: Vec<_> = source.iter().map(|value| value * value).collect();
        let mut output = Vec::with_capacity(prefix + source.len());
        output.resize(prefix, 19.0);
        assert_eq!(
            unary::<{ Unary::SquaredMagnitude as u8 }>(source, &mut output, true),
            expected.iter().all(|v| v.is_finite())
        );
        same_bits(&output[prefix..], &expected);
    }
    /// Exact sign bits, including signaling NaN payloads, are independent of the
    /// finite-status option and of the scalar tail's position.
    fn verify_bits<const OP: u8>(source: &[f64], prefix: usize) {
        let expected: Vec<_> = source
            .iter()
            .map(|value| {
                if OP == Unary::Negation as u8 {
                    -*value
                } else {
                    value.abs()
                }
            })
            .collect();
        for check in [false, true] {
            let mut output = Vec::with_capacity(prefix + source.len());
            output.resize(prefix, 19.0);
            assert_eq!(
                unary::<OP>(source, &mut output, check),
                !check || expected.iter().all(|value| value.is_finite())
            );
            assert_eq!(&output[..prefix], vec![19.0; prefix]);
            for (actual, expected) in output[prefix..].iter().zip(&expected) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}
