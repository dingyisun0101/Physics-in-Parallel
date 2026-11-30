//! Identical blocked kernels for raw CubeCL and staged measurements.
use super::state::{Kind, Spec};
use crate::Precision;
use cubecl::{prelude::*, server::Handle};

/// Contiguous elements per independent CPU work unit; no inter-unit barriers.
pub(super) const TILE: usize = 4096;

/// Immutable inputs and reusable output, with contiguous work per unit.
#[cube(launch)]
fn add<F: Float>(a: &[F], b: &[F], out: &mut [F], #[comptime] tile: usize) {
    let start = ABSOLUTE_POS * tile;
    let end = usize::min(start + tile, a.len());
    for i in start..end {
        out[i] = a[i] + b[i];
    }
}

/// Periodic one-dimensional, unit-spacing Laplacian; no physical time update.
#[cube(launch)]
fn stencil<F: Float>(a: &[F], out: &mut [F], #[comptime] tile: usize) {
    let start = ABSOLUTE_POS * tile;
    let end = usize::min(start + tile, a.len());
    for i in start..end {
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
    }
}

/// Serial order inside each disjoint partial; exact for the bounded dyadic inputs.
// CubeCL lowers index ranges; ordinary Rust slice iterators are not its kernel DSL.
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn partial_sum<F: Float>(a: &[F], partial: &mut [F], #[comptime] tile: usize) {
    let start = ABSOLUTE_POS * tile;
    let end = usize::min(start + tile, a.len());
    let mut sum = F::new(0.0_f32);
    for i in start..end {
        sum += a[i];
    }
    if ABSOLUTE_POS < partial.len() {
        partial[ABSOLUTE_POS] = sum;
    }
}

/// Second pass keeps the complete reduction resident until explicit observation.
// Keep this loop in CubeCL's supported index-range grammar.
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn finish_sum<F: Float>(partial: &[F], out: &mut [F]) {
    let mut sum = F::new(0.0_f32);
    for i in 0..partial.len() {
        sum += partial[i];
    }
    out[0] = sum;
}

/// Submits the shared implementation; the caller owns completion and lifetimes.
pub(super) fn launch(client: &Client, handles: &[Handle], spec: Spec) {
    let blocks = spec.len.div_ceil(TILE);
    let units = blocks.min(spec.workers);
    let cubes = CubeCount::Static(blocks.div_ceil(units) as u32, 1, 1);
    let dim = CubeDim::new_1d(units as u32);
    // All benchmark lengths are positive and <= 2^20. Every buffer has exactly
    // its typed declared extent; output/scratch never alias immutable inputs.
    unsafe {
        macro_rules! typed {
            ($ty:ty) => {{
                let a = BufferArg::from_raw_parts(handles[0].clone(), spec.len);
                let out = BufferArg::from_raw_parts(handles[2].clone(), spec.output_len());
                match spec.kind {
                    Kind::Add => add::launch::<$ty>(
                        client,
                        cubes,
                        dim,
                        a,
                        BufferArg::from_raw_parts(handles[1].clone(), spec.len),
                        out,
                        TILE,
                    ),
                    Kind::Stencil => stencil::launch::<$ty>(client, cubes, dim, a, out, TILE),
                    Kind::Sum => {
                        partial_sum::launch::<$ty>(
                            client,
                            cubes,
                            dim,
                            a,
                            BufferArg::from_raw_parts(handles[3].clone(), spec.partials()),
                            TILE,
                        );
                        finish_sum::launch::<$ty>(
                            client,
                            CubeCount::new_single(),
                            CubeDim::new_1d(1),
                            BufferArg::from_raw_parts(handles[3].clone(), spec.partials()),
                            out,
                        );
                    }
                }
            }};
        }
        match spec.precision {
            Precision::F32 => typed!(f32),
            Precision::F64 => typed!(f64),
        }
    }
}
