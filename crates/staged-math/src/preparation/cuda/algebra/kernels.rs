//! Each output owns an ordered fold; independent outputs run concurrently.
use super::super::addressing::argument;
use super::super::arithmetic::checked_product;
use cubecl::prelude::*;
/// A single mathematical recurrence covers contractions, traces and axis sums.
/// Products and every partial sum are checked before any result is published.
#[cube(launch)]
pub(super) fn fold<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    left: &[F],
    right: &[F],
    left_map: &[u32],
    right_map: &[u32],
    output: &mut [F],
    failure: &mut [Atomic<u32>],
    #[comptime] free: usize,
    #[comptime] terms: usize,
    #[comptime] product: bool,
    #[comptime] complex: bool,
    #[comptime] conjugate: bool,
) {
    let width = comptime!(if complex { 2 } else { 1 });
    if ABSOLUTE_POS < output.len() / width {
        let mut sum = F::new(0.0_f32);
        let mut imaginary = F::new(0.0_f32);
        for term in 0..comptime!(terms) {
            let left_index = argument(left_map, ABSOLUTE_POS, term, free) * width;
            let mut value = left[left_index];
            let mut im = F::new(0.0_f32);
            if comptime!(complex) {
                im = left[left_index + 1];
                if comptime!(conjugate) {
                    im = -im;
                }
            }
            if comptime!(product) {
                let right_index = argument(right_map, ABSOLUTE_POS, term, free) * width;
                let right_real = right[right_index];
                if comptime!(complex) {
                    let right_imaginary = right[right_index + 1];
                    let re = checked_product::<F>(value, right_real, failure, ABSOLUTE_POS as u32)
                        - checked_product::<F>(im, right_imaginary, failure, ABSOLUTE_POS as u32);
                    im = checked_product::<F>(value, right_imaginary, failure, ABSOLUTE_POS as u32)
                        + checked_product::<F>(im, right_real, failure, ABSOLUTE_POS as u32);
                    value = re;
                } else {
                    value *= right_real;
                }
                if value.is_nan() || value.is_inf() || im.is_nan() || im.is_inf() {
                    failure[0].fetch_min(ABSOLUTE_POS as u32);
                }
            }
            sum += value;
            imaginary += im;
            if sum.is_nan() || sum.is_inf() || imaginary.is_nan() || imaginary.is_inf() {
                failure[0].fetch_min(ABSOLUTE_POS as u32);
            }
        }
        output[ABSOLUTE_POS * width] = sum;
        if comptime!(complex) {
            output[ABSOLUTE_POS * width + 1] = imaginary;
        }
    }
}
