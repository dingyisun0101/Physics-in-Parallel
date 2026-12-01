//! Scalar-precision kernels; default CubeCL options contain no fast-math flags.
use cubecl::prelude::*;

/// One checked real addition per logical entry, with a first-failure ordinal.
#[cube(launch)]
pub(super) fn addition<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    left: &[F],
    right: &[F],
    output: &mut [F],
    failure: &mut [Atomic<u32>],
) {
    if ABSOLUTE_POS < output.len() {
        let value = left[ABSOLUTE_POS] + right[ABSOLUTE_POS];
        output[ABSOLUTE_POS] = value;
        if value.is_nan() || value.is_inf() {
            failure[0].fetch_min(ABSOLUTE_POS as u32);
        }
    }
}

/// Broadcasts one already validated finite scalar without changing precision.
#[cube(launch)]
pub(super) fn broadcast<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    output: &mut [F],
) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = source[0];
    }
}

/// The current summation contract requires the original logical fold order.
/// This deliberately uses one unit; it does not claim parallel-reduction speed.
#[cfg(feature = "tensor")]
#[cube(launch)]
pub(super) fn summation<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    output: &mut [F],
    failure: &mut [Atomic<u32>],
) {
    if ABSOLUTE_POS == 0 {
        let mut total = F::new(0.0_f32);
        let mut entry = 0;
        while entry < source.len() {
            total += source[entry];
            if total.is_nan() || total.is_inf() {
                failure[0].fetch_min(entry as u32);
            }
            entry += 1;
        }
        output[0] = total;
    }
}
