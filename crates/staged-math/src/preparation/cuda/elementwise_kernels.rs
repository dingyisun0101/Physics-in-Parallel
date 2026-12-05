//! Checked real elementwise kernels preserve native dtype and expose first failure.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use super::addressing::position;
use cubecl::prelude::*;
/// Native binary arithmetic with scalar-right addressing selected at preparation.
#[cube(launch)]
pub(super) fn binary<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    left: &[F],
    right: &[F],
    left_map: &[u32],
    right_map: &[u32],
    output: &mut [F],
    failure: &mut [Atomic<u32>],
    #[comptime] operation: u32,
    #[comptime] scalar: bool,
) {
    if ABSOLUTE_POS < output.len() {
        let entry = ABSOLUTE_POS as u32;
        let a = left[position(left_map, ABSOLUTE_POS)];
        let mut right_entry = ABSOLUTE_POS;
        if comptime!(scalar) {
            right_entry = 0;
        }
        let b = right[position(right_map, right_entry)];
        let mut value = F::new(0.0_f32);
        if comptime!(operation == 0) {
            value = a + b;
        }
        if comptime!(operation == 1) {
            value = a - b;
        }
        if comptime!(operation == 2) {
            value = a * b;
        }
        if comptime!(operation == 3) {
            if b == F::new(0.0_f32) {
                failure[0].fetch_min(entry * 16 + 3);
            }
            value = a / b;
        }
        output[ABSOLUTE_POS] = value;
        if value.is_nan() || value.is_inf() {
            failure[0].fetch_min(entry * 16 + 4);
        }
    } else if comptime!(scalar && operation == 3) {
        if ABSOLUTE_POS == 0 && right[position(right_map, 0)] == F::new(0.0_f32) {
            failure[0].fetch_min(3);
        }
    }
}
/// Native unary operations; ties-to-even is specified explicitly rather than delegated.
#[cube(launch)]
pub(super) fn unary<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    mapping: &[u32],
    output: &mut [F],
    failure: &mut [Atomic<u32>],
    negative_zero: InputScalar,
    #[comptime] operation: u32,
) {
    if ABSOLUTE_POS < output.len() {
        let entry = ABSOLUTE_POS as u32;
        let a = source[position(mapping, ABSOLUTE_POS)];
        let mut value = a;
        if comptime!(operation == 0) {
            value = -a;
        }
        if comptime!(operation == 2) {
            value = F::abs(a);
        }
        if comptime!(operation == 3) {
            if a < F::new(0.0_f32) {
                failure[0].fetch_min(entry * 16 + 2);
            }
            value = F::sqrt(a);
        }
        if comptime!(operation == 4) {
            value = F::floor(a);
        }
        if comptime!(operation == 5) {
            value = F::ceil(a);
        }
        if comptime!(operation == 6) {
            if a < F::new(0.0_f32) {
                value = F::ceil(a);
            } else {
                value = F::floor(a);
            }
        }
        if comptime!(operation == 7) {
            let low = F::floor(a);
            let delta = a - low;
            value = low;
            if delta > F::new(0.5_f32)
                || (delta == F::new(0.5_f32) && low % F::new(2.0_f32) != F::new(0.0_f32))
            {
                value = low + F::new(1.0_f32);
            }
            if value == F::new(0.0_f32) {
                if a < F::new(0.0_f32) {
                    value = negative_zero.get::<F>();
                } else if a == F::new(0.0_f32) {
                    value = a;
                }
            }
        }
        if comptime!(operation == 9) {
            value = a * a;
        }
        output[ABSOLUTE_POS] = value;
        if value.is_nan() || value.is_inf() {
            failure[0].fetch_min(entry * 16 + 4);
        }
    }
}
