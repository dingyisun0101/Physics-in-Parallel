//! Ordered CSR actions distribute independent output entries across the device.
use super::super::arithmetic::checked_product;
use cubecl::prelude::*;
#[allow(
    clippy::needless_range_loop,
    reason = "Device buffers use staged index loops, not host iterators."
)]
#[cube(launch)]
pub(super) fn product<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    rows: &[u32],
    columns: &[u32],
    values: &[F],
    right: &[F],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    #[comptime] result_columns: usize,
    #[comptime] complex: bool,
) {
    let width = comptime!(if complex { 2 } else { 1 });
    if ABSOLUTE_POS < output.len() / width {
        let row = ABSOLUTE_POS / comptime!(result_columns);
        let column = ABSOLUTE_POS % comptime!(result_columns);
        let start = rows[row] as usize;
        let end = rows[row + 1] as usize;
        let mut real = F::new(0.0_f32);
        let mut imaginary = F::new(0.0_f32);
        for entry in start..end {
            let a = entry * width;
            let b = (columns[entry] as usize * comptime!(result_columns) + column) * width;
            let ar = values[a];
            let br = right[b];
            let mut re = ar * br;
            let mut im = F::new(0.0_f32);
            if comptime!(complex) {
                let ai = values[a + 1];
                let bi = right[b + 1];
                re = checked_product::<F>(ar, br, status, ABSOLUTE_POS as u32)
                    - checked_product::<F>(ai, bi, status, ABSOLUTE_POS as u32);
                im = checked_product::<F>(ar, bi, status, ABSOLUTE_POS as u32)
                    + checked_product::<F>(ai, br, status, ABSOLUTE_POS as u32);
            }
            if re.is_nan() || re.is_inf() || im.is_nan() || im.is_inf() {
                status[0].fetch_min(ABSOLUTE_POS as u32);
            }
            real += re;
            imaginary += im;
            if real.is_nan() || real.is_inf() || imaginary.is_nan() || imaginary.is_inf() {
                status[0].fetch_min(ABSOLUTE_POS as u32);
            }
        }
        output[ABSOLUTE_POS * width] = real;
        if comptime!(complex) {
            output[ABSOLUTE_POS * width + 1] = imaginary;
        }
    }
}
