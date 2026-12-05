//! Consecutive argument groups form batched row/column products without relabeling.
use super::{algebra::ProductPrimitive, value::ObjectMetadata};
/// A logical flattening only; source owners, mathematical axes and dtypes stay fixed.
#[derive(Clone, Copy)]
pub(super) struct ContractionShape {
    pub(super) batches: usize,
    pub(super) rows: usize,
    pub(super) inner: usize,
    pub(super) columns: usize,
}
impl ContractionShape {
    /// Recognizes shared leading batches, left free arguments, matching contracted
    /// groups and right free arguments, all in their existing declared order.
    pub(super) fn new(output: &ObjectMetadata, operation: &ProductPrimitive) -> Option<Self> {
        let free = output.axes.len();
        let contracted = operation.contracted.len();
        if operation.conjugate_left || contracted == 0 {
            return None;
        }
        let shared = operation
            .left
            .iter()
            .zip(&operation.right)
            .take_while(|(left, right)| left == right && **left < free)
            .count();
        let left_free = operation.left.len().checked_sub(shared + contracted)?;
        let right_free = operation.right.len().checked_sub(shared + contracted)?;
        if shared + left_free + right_free != free
            || !operation.left[..shared + left_free]
                .iter()
                .copied()
                .eq(0..shared + left_free)
            || !operation.left[shared + left_free..]
                .iter()
                .copied()
                .eq(free..free + contracted)
            || !operation.right[..shared].iter().copied().eq(0..shared)
            || !operation.right[shared..shared + contracted]
                .iter()
                .copied()
                .eq(free..free + contracted)
            || !operation.right[shared + contracted..]
                .iter()
                .copied()
                .eq(shared + left_free..free)
        {
            return None;
        }
        let product = |axes: &[crate::domain::Axis]| {
            axes.iter()
                .try_fold(1usize, |n, axis| n.checked_mul(axis.len()))
        };
        Some(Self {
            batches: product(&output.axes[..shared])?,
            rows: product(&output.axes[shared..shared + left_free])?,
            inner: operation
                .contracted
                .iter()
                .try_fold(1usize, |n, length| n.checked_mul(*length))?,
            columns: product(&output.axes[shared + left_free..])?,
        })
    }
}
