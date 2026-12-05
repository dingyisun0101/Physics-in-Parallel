//! Canonical Fourier endpoint validation and one normalized layout publication.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use crate::preparation::device::position;
use cubecl::prelude::*;
/// A real inverse is defined only for real DC and, for even N, Nyquist values.
#[cube(launch)]
pub(super) fn hermitian<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    status: &mut [Atomic<u32>],
    #[comptime] frequencies: usize,
    #[comptime] even: bool,
) {
    if ABSOLUTE_POS < source.len() / (2 * comptime!(frequencies)) {
        let base = ABSOLUTE_POS * 2 * comptime!(frequencies);
        if source[base + 1] != F::new(0.0_f32) {
            status[0].fetch_min(ABSOLUTE_POS as u32);
        }
        if comptime!(even) {
            if source[base + 2 * (comptime!(frequencies) - 1) + 1] != F::new(0.0_f32) {
                status[0].fetch_min(ABSOLUTE_POS as u32);
            }
        }
    }
}
/// Combines normalization, optional conjugate reflection and the inverse axis permutation.
#[cube(launch)]
pub(super) fn publish<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    mapping: &[u32],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    scale: InputScalar,
    #[comptime] source_length: usize,
    #[comptime] result_length: usize,
    #[comptime] real_result: bool,
    #[comptime] reflected: bool,
) {
    let width = comptime!(if real_result { 1 } else { 2 });
    if ABSOLUTE_POS < output.len() / width {
        let batch = ABSOLUTE_POS / comptime!(result_length);
        let frequency = ABSOLUTE_POS % comptime!(result_length);
        let mut sample = frequency;
        let mut reflect = false;
        if comptime!(reflected) {
            if frequency >= comptime!(source_length) {
                sample = comptime!(result_length) - frequency;
                reflect = true;
            }
        }
        let destination = position(mapping, ABSOLUTE_POS) * width;
        let input = (batch * comptime!(source_length) + sample) * width;
        let value = source[input] * scale.get::<F>();
        output[destination] = value;
        if value.is_nan() || value.is_inf() {
            status[0].fetch_min(ABSOLUTE_POS as u32);
        }
        if comptime!(!real_result) {
            let mut imaginary = source[input + 1];
            if reflect {
                imaginary = -imaginary;
            }
            imaginary *= scale.get::<F>();
            output[destination + 1] = imaginary;
            if imaginary.is_nan() || imaginary.is_inf() {
                status[0].fetch_min(ABSOLUTE_POS as u32);
            }
        }
    }
}
