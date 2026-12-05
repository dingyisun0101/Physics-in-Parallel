//! Bounded scaled sums combine on the GPU without changing native precision.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use super::super::addressing::{argument, position};
use cubecl::prelude::*;
/// Each independent thread accumulates at most 256 mathematical entries.
#[cube(launch)]
pub(super) fn blocks<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    mapping: &[u32],
    partials: &mut [F],
    #[comptime] vectors: usize,
    #[comptime] terms: usize,
    #[comptime] parts: usize,
    #[comptime] free: usize,
    #[comptime] complex: bool,
    #[comptime] maximum: bool,
) {
    if ABSOLUTE_POS < comptime!(vectors * parts) {
        let vector = ABSOLUTE_POS / comptime!(parts);
        let part = ABSOLUTE_POS % comptime!(parts);
        let start = part * 256;
        let end = (start + 256).min(comptime!(terms));
        let width = comptime!(if complex { 2 } else { 1 });
        let mut scale = F::new(0.0_f32);
        let mut squares = F::new(0.0_f32);
        for term in start..end {
            let index = argument(mapping, vector, term, free) * width;
            let real = F::abs(source[index]);
            let mut imaginary = F::new(0.0_f32);
            if comptime!(complex) {
                imaginary = F::abs(source[index + 1]);
            }
            let component = real.max(imaginary);
            if comptime!(maximum) {
                let mut magnitude = component;
                if component != F::new(0.0_f32) {
                    let re = real / component;
                    let im = imaginary / component;
                    magnitude = component * F::sqrt(re * re + im * im);
                }
                scale = scale.max(magnitude);
            } else {
                scale = scale.max(component);
            }
        }
        if comptime!(!maximum) {
            if scale != F::new(0.0_f32) {
                for term in start..end {
                    let index = argument(mapping, vector, term, free) * width;
                    let real = source[index] / scale;
                    squares += real * real;
                    if comptime!(complex) {
                        let imaginary = source[index + 1] / scale;
                        squares += imaginary * imaginary;
                    }
                }
            }
        }
        partials[ABSOLUTE_POS * 2] = scale;
        partials[ABSOLUTE_POS * 2 + 1] = squares;
    }
}
/// Adjacent scaled pairs merge with ratios no greater than one.
#[cube(launch)]
pub(super) fn merge<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    output: &mut [F],
    #[comptime] parts: usize,
    #[comptime] next: usize,
    #[comptime] maximum: bool,
) {
    if ABSOLUTE_POS < output.len() / 2 {
        let vector = ABSOLUTE_POS / comptime!(next);
        let part = ABSOLUTE_POS % comptime!(next);
        let first = (vector * comptime!(parts) + part * 2) * 2;
        let mut scale = source[first];
        let mut squares = source[first + 1];
        if part * 2 + 1 < comptime!(parts) {
            let other = source[first + 2];
            let larger = scale.max(other);
            if comptime!(!maximum) {
                if larger != F::new(0.0_f32) {
                    let left = scale / larger;
                    let right = other / larger;
                    squares = squares * left * left + source[first + 3] * right * right;
                }
            }
            scale = larger;
        }
        output[ABSOLUTE_POS * 2] = scale;
        output[ABSOLUTE_POS * 2 + 1] = squares;
    }
}
/// Publishes one norm per vector or one normalized value per original entry.
#[cube(launch)]
pub(super) fn publish<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    mapping: &[u32],
    pairs: &[F],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    #[comptime] terms: usize,
    #[comptime] trailing: usize,
    #[comptime] complex: bool,
    #[comptime] normalization: bool,
    #[comptime] squared: bool,
    #[comptime] maximum: bool,
) {
    let width = comptime!(if normalization && complex { 2 } else { 1 });
    if ABSOLUTE_POS < output.len() / width {
        let mut vector = ABSOLUTE_POS;
        if comptime!(normalization) {
            vector = (ABSOLUTE_POS / (comptime!(terms * trailing))) * comptime!(trailing)
                + ABSOLUTE_POS % comptime!(trailing);
        }
        let scale = pairs[vector * 2];
        let sum = pairs[vector * 2 + 1];
        if comptime!(normalization) {
            if scale == F::new(0.0_f32) {
                status[0].fetch_min(ABSOLUTE_POS as u32 * 2 + 1);
            } else {
                let index = position(mapping, ABSOLUTE_POS) * width;
                let divisor = F::sqrt(sum);
                let re = (source[index] / scale) / divisor;
                output[ABSOLUTE_POS * width] = re;
                if re.is_nan() || re.is_inf() {
                    status[0].fetch_min(ABSOLUTE_POS as u32 * 2);
                }
                if comptime!(complex) {
                    let im = (source[index + 1] / scale) / divisor;
                    output[ABSOLUTE_POS * width + 1] = im;
                    if im.is_nan() || im.is_inf() {
                        status[0].fetch_min(ABSOLUTE_POS as u32 * 2);
                    }
                }
            }
        } else {
            let mut value = scale;
            if comptime!(!maximum) {
                value = scale * F::sqrt(sum);
                if comptime!(squared) {
                    value *= value;
                }
            }
            output[ABSOLUTE_POS] = value;
            if value.is_nan() || value.is_inf() {
                status[0].fetch_min(ABSOLUTE_POS as u32 * 2);
            }
        }
    }
}
