use crate::domain::Axis;
#[cfg(feature = "tensor")]
use crate::domain::ResolvedSelection;

/// Prepared regular addressing, independent of logical index origins and names.
#[derive(Clone)]
pub(super) struct Layout {
    /// Position of the first selected value in the owning allocation.
    base: usize,
    /// Logical result lengths in declared order.
    lengths: Vec<usize>,
    /// Once-computed physical strides for those mathematical arguments.
    strides: Vec<usize>,
    /// Prevalidated cardinality, including order-zero and empty index sets.
    length: usize,
}

impl Layout {
    /// Reorders index slots without touching values or changing logical labels.
    #[cfg(feature = "tensor")]
    pub(super) fn permuted(&self, order: &[usize]) -> Self {
        Self {
            base: self.base,
            lengths: order.iter().map(|axis| self.lengths[*axis]).collect(),
            strides: order.iter().map(|axis| self.strides[*axis]).collect(),
            length: self.length,
        }
    }
    /// Chooses an internal dense layout without changing mathematical axis order.
    pub(super) fn dense(axes: &[Axis]) -> Self {
        let lengths: Vec<_> = axes.iter().map(Axis::len).collect();
        if lengths.contains(&0) {
            return Self {
                base: 0,
                strides: vec![0; lengths.len()],
                lengths,
                length: 0,
            };
        }
        let mut strides = vec![1; lengths.len()];
        let mut stride = 1;
        for (index, length) in lengths.iter().enumerate().rev() {
            strides[index] = stride;
            stride *= length;
        }
        Self {
            base: 0,
            lengths,
            strides,
            length: stride,
        }
    }
    /// Returns element cardinality; an order-zero scalar has one value.
    pub(super) fn len(&self) -> usize {
        self.length
    }
    /// Recognizes contiguous data once so core loops need no stride arithmetic.
    pub(super) fn contiguous_range(&self) -> Option<std::ops::Range<usize>> {
        let length = self.len();
        if length == 0 {
            return Some(self.base..self.base);
        }
        let mut expected = 1;
        for (length, stride) in self.lengths.iter().zip(&self.strides).rev() {
            if *length > 1 && *stride != expected {
                return None;
            }
            expected *= length;
        }
        Some(self.base..self.base + length)
    }
    /// Uses prepared strides only; no names or representation tags enter this loop.
    pub(super) fn position(&self, mut ordinal: usize) -> usize {
        let mut position = self.base;
        for (length, stride) in self.lengths.iter().zip(&self.strides).rev() {
            position += (ordinal % length) * stride;
            ordinal /= length;
        }
        position
    }
    /// Composes a checked regular region while preserving its selected labels.
    #[cfg(feature = "tensor")]
    pub(super) fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Self {
        let mut base = self.base;
        let mut strides = Vec::new();
        for ((axis, range), stride) in axes.iter().zip(&selection.ranges).zip(&self.strides) {
            base += range.start * stride;
            if selection
                .axes
                .iter()
                .any(|selected| selected.name() == axis.name())
            {
                strides.push(*stride);
            }
        }
        Self {
            base,
            lengths: selection.axes.iter().map(Axis::len).collect(),
            strides,
            length: if selection.axes.iter().any(Axis::is_empty) {
                0
            } else {
                selection.axes.iter().map(Axis::len).product()
            },
        }
    }
}
