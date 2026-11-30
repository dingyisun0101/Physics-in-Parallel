//! Primitive-owned disjoint partitioning over the executor's scoped job contract.
use super::kernel::Element;
use staged_compute::{KernelContext, Result};
use std::sync::Mutex;

/// Measured memory-kernel policy; generic compute imposes neither limit nor grain.
const PARTICIPANTS: usize = 8;
/// Multiple bounded tiles let fast cores help a slower caller or worker.
const TILE_BYTES: usize = 256 * 1024;

/// A safe shared iterator lends each disjoint output tile to exactly one job.
fn distribute<F: Element>(
    context: &KernelContext<'_>,
    out: &mut [F],
    kernel: impl Fn(usize, &mut [F]) + Sync,
) -> Result<()> {
    let grain = TILE_BYTES / F::WIDTH;
    let tiles = out.len().div_ceil(grain);
    let queue = Mutex::new(out.chunks_mut(grain).enumerate());
    let run = || loop {
        let next = queue.lock().unwrap().next();
        let Some((index, output)) = next else { break };
        kernel(index * grain, output);
    };
    context.cpu_scope(|scope| {
        let participants = scope.capacity().min(PARTICIPANTS).min(tiles);
        for _ in 1..participants {
            scope.spawn(run);
        }
        run();
    })
}

/// Reuses the fixed typed/ISA entry with no numeric dispatch inside each tile.
pub(super) fn pointwise<F: Element>(
    context: &KernelContext<'_>,
    a: &[F],
    b: &[F],
    out: &mut [F],
    kernel: unsafe fn(&[F], &[F], &mut [F]),
) -> Result<()> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    distribute(context, out, |start, output| {
        let left = &a[start..start + output.len()];
        let right = &b[start..start + output.len()];
        // SAFETY: ISA was selected once and all slices have equal lengths.
        unsafe { kernel(left, right, output) };
    })
}

/// Every tile reads the original global neighbors, including across tile edges.
pub(super) fn stencil<F: Element>(
    context: &KernelContext<'_>,
    a: &[F],
    out: &mut [F],
    kernel: unsafe fn(&[F], &mut [F], usize),
) -> Result<()> {
    assert_eq!(a.len(), out.len());
    distribute(context, out, |start, output| {
        // SAFETY: selected ISA, disjoint output tiles, validated global extent.
        unsafe { kernel(a, output, start) };
    })
}
