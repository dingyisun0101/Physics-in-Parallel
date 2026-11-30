//! Explicit vector arithmetic and scalar tails, preserving each element's order.
use cubecl::prelude::*;

/// Adds immutable inputs; fusion repeats the same ordered addition three times.
#[cube(launch)]
pub(super) fn pointwise<F: Float, N: Size>(
    a: &[Vector<F, N>],
    b: &[Vector<F, N>],
    out: &mut [Vector<F, N>],
    #[comptime] tile: usize,
    #[comptime] chain: bool,
) {
    let start = ABSOLUTE_POS * (tile / N::value());
    let end = usize::min(start + tile / N::value(), a.len());
    for i in start..end {
        let mut value = a[i] + b[i];
        if chain {
            value += b[i];
            value += b[i];
        }
        out[i] = value;
    }
}

/// Vectorizes interiors with lane shifts; scalar edge reads handle periodic wrap.
#[cube(launch)]
pub(super) fn stencil<F: Float, N: Size>(
    a: &[Vector<F, N>],
    scalar: &[F],
    out: &mut [Vector<F, N>],
    #[comptime] tile: usize,
) {
    let width = N::value();
    let start = ABSOLUTE_POS * (tile / N::value());
    let end = usize::min(start + tile / N::value(), a.len());
    for i in start..end {
        let offset = i * N::value();
        let center = a[i];
        let mut left = Vector::<F, N>::empty();
        let mut right = Vector::<F, N>::empty();
        let previous = if offset == 0_usize {
            scalar.len() - 1_usize
        } else {
            offset - 1_usize
        };
        let next = if offset + N::value() == scalar.len() {
            0_usize
        } else {
            offset + N::value()
        };
        left.insert(0_usize, scalar[previous]);
        right.insert(comptime!(width - 1), scalar[next]);
        #[unroll]
        for lane in 1..N::value() {
            left.insert(lane, center.extract(comptime!(lane - 1)));
        }
        #[unroll]
        for lane in 0..comptime!(width - 1) {
            right.insert(lane, center.extract(comptime!(lane + 1)));
        }
        out[i] = (right + left) - Vector::<F, N>::new(F::new(2.0_f32)) * center;
    }
}

/// Handles every scalar remainder without padding, unaligned IO or masked OOB reads.
#[cube(launch)]
pub(super) fn tail<F: Float>(
    a: &[F],
    b: &[F],
    out: &mut [F],
    #[comptime] lanes: usize,
    #[comptime] stencil: bool,
    #[comptime] chain: bool,
) {
    let start = a.len() / lanes * lanes;
    for i in start..a.len() {
        if stencil {
            let left = if i == 0_usize {
                a.len() - 1_usize
            } else {
                i - 1_usize
            };
            let right = if i + 1_usize == a.len() {
                0_usize
            } else {
                i + 1_usize
            };
            out[i] = (a[right] + a[left]) - F::new(2.0_f32) * a[i];
        } else {
            let mut value = a[i] + b[i];
            if chain {
                value += b[i];
                value += b[i];
            }
            out[i] = value;
        }
    }
}
