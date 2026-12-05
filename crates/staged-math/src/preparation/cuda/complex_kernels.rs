//! Native component formulas for checked complex arithmetic.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use super::addressing::position;
use super::arithmetic::checked_product;
use cubecl::prelude::*;
/// A product used in division must not lose a nonzero contribution before amplification.
#[cube]
fn division_product<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    a: F,
    b: F,
    minimum: F,
    status: &mut [Atomic<u32>],
    entry: u32,
) -> F {
    let value = a * b;
    if value.is_nan() || value.is_inf() {
        status[0].fetch_min(entry * 16 + 4);
    }
    if a != F::new(0.0_f32) && b != F::new(0.0_f32) && F::abs(value) < minimum {
        status[0].fetch_min(entry * 16 + 5);
    }
    value
}
/// Checked complex addition, subtraction, multiplication and division.
#[cube(launch)]
pub(super) fn binary<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    left: &[F],
    right: &[F],
    left_map: &[u32],
    right_map: &[u32],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    minimum: InputScalar,
    #[comptime] operation: u32,
    #[comptime] scalar: bool,
) {
    if ABSOLUTE_POS < output.len() / 2 {
        let entry = ABSOLUTE_POS as u32;
        let a = position(left_map, ABSOLUTE_POS) * 2;
        let mut other = ABSOLUTE_POS;
        if comptime!(scalar) {
            other = 0;
        }
        let b = position(right_map, other) * 2;
        let ar = left[a];
        let ai = left[a + 1];
        let br = right[b];
        let bi = right[b + 1];
        let mut re = ar;
        let mut im = ai;
        if comptime!(operation == 0) {
            re = ar + br;
            im = ai + bi;
        }
        if comptime!(operation == 1) {
            re = ar - br;
            im = ai - bi;
        }
        if comptime!(operation == 2) {
            re = checked_product::<F>(ar, br, status, entry * 16 + 4)
                - checked_product::<F>(ai, bi, status, entry * 16 + 4);
            im = checked_product::<F>(ar, bi, status, entry * 16 + 4)
                + checked_product::<F>(ai, br, status, entry * 16 + 4);
        }
        if comptime!(operation == 3) {
            if br == F::new(0.0_f32) && bi == F::new(0.0_f32) {
                status[0].fetch_min(entry * 16 + 3);
            }
            let normal = minimum.get::<F>();
            let denominator = division_product::<F>(br, br, normal, status, entry)
                + division_product::<F>(bi, bi, normal, status, entry);
            let real = division_product::<F>(ar, br, normal, status, entry)
                + division_product::<F>(ai, bi, normal, status, entry);
            let imaginary = division_product::<F>(ai, br, normal, status, entry)
                - division_product::<F>(ar, bi, normal, status, entry);
            if denominator.is_inf()
                || real.is_inf()
                || imaginary.is_inf()
                || real.is_nan()
                || imaginary.is_nan()
            {
                status[0].fetch_min(entry * 16 + 4);
            }
            re = real / denominator;
            im = imaginary / denominator;
        }
        output[ABSOLUTE_POS * 2] = re;
        output[ABSOLUTE_POS * 2 + 1] = im;
        if re.is_nan() || re.is_inf() || im.is_nan() || im.is_inf() {
            status[0].fetch_min(entry * 16 + 4);
        }
    } else if comptime!(scalar && operation == 3) {
        if ABSOLUTE_POS == 0 {
            let b = position(right_map, 0) * 2;
            if right[b] == F::new(0.0_f32) && right[b + 1] == F::new(0.0_f32) {
                status[0].fetch_min(3);
            }
        }
    }
}
/// Negation, conjugation, and a scaled principal complex square root.
#[cube(launch)]
pub(super) fn unary<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    mapping: &[u32],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    #[comptime] operation: u32,
) {
    if ABSOLUTE_POS < output.len() / 2 {
        let entry = position(mapping, ABSOLUTE_POS) * 2;
        let a = source[entry];
        let b = source[entry + 1];
        let mut re = a;
        let mut im = b;
        if comptime!(operation == 0) {
            re = -a;
            im = -b;
        }
        if comptime!(operation == 1) {
            im = -b;
        }
        if comptime!(operation == 3) {
            let negative = b < F::new(0.0_f32)
                || (b == F::new(0.0_f32) && F::new(1.0_f32) / b < F::new(0.0_f32));
            if b == F::new(0.0_f32) {
                if a >= F::new(0.0_f32) {
                    re = F::sqrt(F::abs(a));
                    im = b;
                } else {
                    re = F::new(0.0_f32);
                    im = F::sqrt(-a);
                    if negative {
                        im = -im;
                    }
                }
            } else {
                let am = F::abs(a);
                let bm = F::abs(b);
                let scale = am.max(bm);
                let ars = am / scale;
                let bis = bm / scale;
                let norm = F::sqrt(ars * ars + bis * bis);
                let dominant = F::sqrt(scale) * F::sqrt((norm + ars) * F::new(0.5_f32));
                if a >= F::new(0.0_f32) {
                    re = dominant;
                    im = b / (F::new(2.0_f32) * dominant);
                } else {
                    re = bm / (F::new(2.0_f32) * dominant);
                    im = dominant;
                    if negative {
                        im = -im;
                    }
                }
            }
        }
        output[ABSOLUTE_POS * 2] = re;
        output[ABSOLUTE_POS * 2 + 1] = im;
        if re.is_nan() || re.is_inf() || im.is_nan() || im.is_inf() {
            status[0].fetch_min(ABSOLUTE_POS as u32 * 16 + 4);
        }
    }
}
