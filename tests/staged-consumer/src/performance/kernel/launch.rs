//! Identical blocked kernels for raw CubeCL and staged measurements.
use super::super::state::{Kind, Spec};
use super::{Configuration, simd};
use crate::Precision;
use cubecl::{prelude::*, server::Handle};
use cubecl_environment::future::block_on;

/// Contiguous elements per independent CPU work unit; no inter-unit barriers.
pub(in crate::performance) const TILE: usize = 4096;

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
pub(in crate::performance) fn launch_configured(
    client: &Client,
    handles: &[Handle],
    spec: Spec,
    config: Configuration,
) {
    assert_eq!(handles.len(), 4);
    assert!(spec.len <= u32::MAX as usize);
    assert!(config.units > 0 && config.units <= spec.workers);
    assert!(matches!(config.lanes, 1 | 2 | 4 | 8));
    for (handle, bytes) in handles.iter().zip(spec.sizes()) {
        assert!(handle.size() >= bytes as u64);
    }
    let blocks = spec.len.div_ceil(TILE);
    let units = blocks.max(1).min(config.units);
    let cubes = CubeCount::Static(blocks.max(1).div_ceil(units) as u32, 1, 1);
    let dim = CubeDim::new_1d(units as u32);
    // Validate whole typed allocations before submitting generated kernels.
    // Fixture lengths fit the u32 grid. Full vectors and scalar tails stay
    // within their declared typed extents, including empty and odd lengths;
    // output/scratch never alias immutable inputs within a kernel invocation.
    unsafe {
        macro_rules! typed {
            ($ty:ty) => {{
                match spec.kind {
                    Kind::Add | Kind::Chain | Kind::SeparateChain => {
                        let stages: &[(usize, usize)] = if spec.kind == Kind::SeparateChain {
                            &[(0, 2), (2, 3), (3, 2)]
                        } else {
                            &[(0, 2)]
                        };
                        for (stage, &(input, output)) in stages.iter().enumerate() {
                            if spec.len >= config.lanes {
                                simd::pointwise::launch::<$ty>(
                                    client,
                                    cubes.clone(),
                                    dim,
                                    config.lanes,
                                    BufferArg::from_raw_parts(handles[input].clone(), spec.len),
                                    BufferArg::from_raw_parts(handles[1].clone(), spec.len),
                                    BufferArg::from_raw_parts(handles[output].clone(), spec.len),
                                    TILE,
                                    spec.kind == Kind::Chain,
                                );
                            }
                            if !spec.len.is_multiple_of(config.lanes) {
                                simd::tail::launch::<$ty>(
                                    client,
                                    CubeCount::new_single(),
                                    CubeDim::new_1d(1),
                                    BufferArg::from_raw_parts(handles[input].clone(), spec.len),
                                    BufferArg::from_raw_parts(handles[1].clone(), spec.len),
                                    BufferArg::from_raw_parts(handles[output].clone(), spec.len),
                                    config.lanes,
                                    false,
                                    spec.kind == Kind::Chain,
                                );
                            }
                            // Native CPU sequences complete each pass before
                            // scheduling the next. Matching that boundary also
                            // lets the pool reuse its first idle workers/cache
                            // rather than queuing dependent work on other cores.
                            if stage + 1 < stages.len() {
                                block_on(client.sync_buffers(handles.iter()))
                                    .expect("CPU chain pass failed checked completion");
                            }
                        }
                    }
                    Kind::Stencil => {
                        if spec.len >= config.lanes {
                            simd::stencil::launch::<$ty>(
                                client,
                                cubes,
                                dim,
                                config.lanes,
                                BufferArg::from_raw_parts(handles[0].clone(), spec.len),
                                BufferArg::from_raw_parts(handles[0].clone(), spec.len),
                                BufferArg::from_raw_parts(handles[2].clone(), spec.len),
                                TILE,
                            );
                        }
                        if !spec.len.is_multiple_of(config.lanes) {
                            simd::tail::launch::<$ty>(
                                client,
                                CubeCount::new_single(),
                                CubeDim::new_1d(1),
                                BufferArg::from_raw_parts(handles[0].clone(), spec.len),
                                BufferArg::from_raw_parts(handles[1].clone(), spec.len),
                                BufferArg::from_raw_parts(handles[2].clone(), spec.len),
                                config.lanes,
                                true,
                                false,
                            );
                        }
                    }
                    Kind::Sum => {
                        if spec.len != 0 {
                            partial_sum::launch::<$ty>(
                                client,
                                cubes,
                                dim,
                                BufferArg::from_raw_parts(handles[0].clone(), spec.len),
                                BufferArg::from_raw_parts(handles[3].clone(), spec.partials()),
                                TILE,
                            );
                        }
                        finish_sum::launch::<$ty>(
                            client,
                            CubeCount::new_single(),
                            CubeDim::new_1d(1),
                            BufferArg::from_raw_parts(handles[3].clone(), spec.partials()),
                            BufferArg::from_raw_parts(handles[2].clone(), spec.output_len()),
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
