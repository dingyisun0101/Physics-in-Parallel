//! GPU structure checks precede vendor writes; factor extraction preserves ownership.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use cubecl::prelude::*;
#[cube(launch)]
pub(super) fn validate<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    status: &mut [Atomic<u32>],
    #[comptime] n: usize,
    #[comptime] complex: bool,
    #[comptime] triangular: bool,
    #[comptime] upper: bool,
) {
    let width = comptime!(if complex { 2 } else { 1 });
    if ABSOLUTE_POS < source.len() / width {
        let row = ABSOLUTE_POS / comptime!(n);
        let column = ABSOLUTE_POS % comptime!(n);
        let real = source[ABSOLUTE_POS * width];
        let mut imaginary = F::new(0.0_f32);
        if comptime!(complex) {
            imaginary = source[ABSOLUTE_POS * width + 1];
        }
        if comptime!(triangular) {
            if row == column && real == F::new(0.0_f32) && imaginary == F::new(0.0_f32) {
                status[0].fetch_min(ABSOLUTE_POS as u32 * 4 + 2);
            }
            if (comptime!(upper) && row > column) || (!comptime!(upper) && row < column) {
                if real != F::new(0.0_f32) || imaginary != F::new(0.0_f32) {
                    status[0].fetch_min(ABSOLUTE_POS as u32 * 4 + 3);
                }
            }
        } else {
            let reflected = (column * comptime!(n) + row) * width;
            if real != source[reflected] {
                status[0].fetch_min(ABSOLUTE_POS as u32 * 4 + 3);
            }
            if comptime!(complex) {
                if imaginary != -source[reflected + 1] {
                    status[0].fetch_min(ABSOLUTE_POS as u32 * 4 + 3);
                }
            }
        }
    }
}
#[cube(launch)]
pub(super) fn lower<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    output: &mut [F],
    #[comptime] n: usize,
    #[comptime] complex: bool,
) {
    let width = comptime!(if complex { 2 } else { 1 });
    if ABSOLUTE_POS < output.len() / width {
        let row = ABSOLUTE_POS / comptime!(n);
        let column = ABSOLUTE_POS % comptime!(n);
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        if row >= column {
            let index = (column * comptime!(n) + row) * width;
            re = source[index];
            if comptime!(complex) {
                im = source[index + 1];
            }
        }
        output[ABSOLUTE_POS * width] = re;
        if comptime!(complex) {
            output[ABSOLUTE_POS * width + 1] = im;
        }
    }
}
