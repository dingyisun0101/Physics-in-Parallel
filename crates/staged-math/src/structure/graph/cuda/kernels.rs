//! Neighborhood folds retain insertion order, with independent nodes in parallel.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use crate::preparation::device::checked_product;
use crate::preparation::device::position;
use cubecl::prelude::*;
#[cube(launch)]
pub(super) fn reduce<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    rows: &[u32],
    neighbors: &[u32],
    edges: &[u32],
    weights: &[F],
    weight_map: &[u32],
    field: &[F],
    selected: &[u8],
    field_map: &[u32],
    divisors: &[F],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    #[comptime] complex: bool,
    #[comptime] weighted: bool,
    #[comptime] normalized: bool,
) {
    let width = comptime!(if complex { 2 } else { 1 });
    if ABSOLUTE_POS < output.len() / width {
        let start = rows[ABSOLUTE_POS] as usize;
        let end = rows[ABSOLUTE_POS + 1] as usize;
        let mut real = F::new(0.0_f32);
        let mut imaginary = F::new(0.0_f32);
        for index in start..end {
            let neighbor = position(field_map, neighbors[index] as usize);
            let mut include = true;
            if comptime!(!weighted) {
                include = selected[neighbor] != 0;
            }
            if include {
                let edge = position(weight_map, edges[index] as usize) * width;
                let mut re = weights[edge];
                let mut im = F::new(0.0_f32);
                if comptime!(complex) {
                    im = weights[edge + 1];
                }
                if comptime!(weighted) {
                    let other = neighbor * width;
                    let a = field[other];
                    let mut product = re * a;
                    if comptime!(complex) {
                        let b = field[other + 1];
                        product = checked_product::<F>(re, a, status, ABSOLUTE_POS as u32)
                            - checked_product::<F>(im, b, status, ABSOLUTE_POS as u32);
                        im = checked_product::<F>(re, b, status, ABSOLUTE_POS as u32)
                            + checked_product::<F>(im, a, status, ABSOLUTE_POS as u32);
                    }
                    re = product;
                    if re.is_nan() || re.is_inf() || im.is_nan() || im.is_inf() {
                        status[0].fetch_min(ABSOLUTE_POS as u32);
                    }
                }
                real += re;
                imaginary += im;
                if real.is_nan() || real.is_inf() || imaginary.is_nan() || imaginary.is_inf() {
                    status[0].fetch_min(ABSOLUTE_POS as u32);
                }
            }
        }
        if comptime!(normalized) {
            if start != end {
                let divisor = divisors[ABSOLUTE_POS];
                real /= divisor;
                imaginary /= divisor;
            }
        }
        output[ABSOLUTE_POS * width] = real;
        if comptime!(complex) {
            output[ABSOLUTE_POS * width + 1] = imaginary;
        }
        if real.is_nan() || real.is_inf() || imaginary.is_nan() || imaginary.is_inf() {
            status[0].fetch_min(ABSOLUTE_POS as u32);
        }
    }
}
