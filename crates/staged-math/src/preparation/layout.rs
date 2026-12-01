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
    /// Rectangular coordinates in the original owning allocation's axis order.
    regions: Vec<std::ops::Range<usize>>,
    /// Original owning arguments represented by the current logical arguments.
    arguments: Vec<usize>,
    /// Prevalidated cardinality, including order-zero and empty index sets.
    length: usize,
}

impl Layout {
    /// Reorders index slots without touching values or changing logical labels.
    #[cfg(feature = "tensor")]
    pub(super) fn permuted(&self, order: &[usize]) -> Self {
        Self {
            base: self.base,
            regions: self.regions.clone(),
            arguments: order.iter().map(|axis| self.arguments[*axis]).collect(),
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
                regions: lengths.iter().map(|length| 0..*length).collect(),
                arguments: (0..lengths.len()).collect(),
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
            regions: lengths.iter().map(|length| 0..*length).collect(),
            arguments: (0..lengths.len()).collect(),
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
        let mut arguments = Vec::new();
        let mut regions = self.regions.clone();
        for (logical, ((axis, range), stride)) in axes
            .iter()
            .zip(&selection.ranges)
            .zip(&self.strides)
            .enumerate()
        {
            let original = self.arguments[logical];
            let start = regions[original].start;
            regions[original] = start + range.start..start + range.end;
            base += range.start * stride;
            if selection
                .axes
                .iter()
                .any(|selected| selected.name() == axis.name())
            {
                strides.push(*stride);
                arguments.push(self.arguments[logical]);
            }
        }
        Self {
            base,
            regions,
            arguments,
            lengths: selection.axes.iter().map(Axis::len).collect(),
            strides,
            length: if selection.axes.iter().any(Axis::is_empty) {
                0
            } else {
                selection.axes.iter().map(Axis::len).product()
            },
        }
    }
    /// Proves rectangular containment in one original allocation, including empty regions.
    pub(super) fn contains(&self, other: &Self) -> bool {
        other.length == 0
            || (self.regions.len() == other.regions.len()
                && self
                    .regions
                    .iter()
                    .zip(&other.regions)
                    .all(|(a, b)| a.start <= b.start && b.end <= a.end))
    }
    /// Tests exact intersection for the supported regular rectangular alias mappings.
    pub(super) fn overlaps(&self, other: &Self) -> bool {
        self.length != 0
            && other.length != 0
            && self.regions.len() == other.regions.len()
            && self
                .regions
                .iter()
                .zip(&other.regions)
                .all(|(a, b)| a.start < b.end && b.start < a.end)
    }
    /// Tests whether one logical output entry is subject to an overlapping alias bound.
    pub(super) fn entry_is_within(&self, mut ordinal: usize, other: &Self) -> bool {
        for (original, region) in self.regions.iter().enumerate() {
            if !self.arguments.contains(&original)
                && !other.regions[original].contains(&region.start)
            {
                return false;
            }
        }
        for (logical, length) in self.lengths.iter().enumerate().rev() {
            let original = self.arguments[logical];
            let coordinate = self.regions[original].start + ordinal % length;
            ordinal /= length;
            if !other.regions[original].contains(&coordinate) {
                return false;
            }
        }
        true
    }
}
