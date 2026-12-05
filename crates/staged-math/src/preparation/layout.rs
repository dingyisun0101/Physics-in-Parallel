use crate::domain::Axis;
use crate::domain::Positions;
#[cfg(feature = "tensor")]
use crate::domain::ResolvedSelection;

/// Prepared regular addressing, independent of logical index origins and names.
#[derive(Clone)]
pub(super) struct Layout {
    /// Position of the first selected value in the owning allocation.
    base: usize,
    /// Original physical coordinates permit sparse aliases to invert their mapping.
    #[cfg(feature = "tensor")]
    owner_lengths: Vec<usize>,
    /// Logical result lengths in declared order.
    lengths: Vec<usize>,
    /// Once-computed physical strides for those mathematical arguments.
    strides: Vec<usize>,
    /// Signed traversal is separate from unsigned addresses and stride magnitudes.
    reversed: Vec<bool>,
    /// Exact coordinate progressions in the original allocation's axis order.
    regions: Vec<Positions>,
    /// Original owning arguments represented by the current logical arguments.
    arguments: Vec<usize>,
    /// Prevalidated cardinality, including order-zero and empty index sets.
    length: usize,
}

impl Layout {
    /// Compact checked device addressing. A single word denotes a contiguous span;
    /// other layouts store base/rank followed by length/stride/reversal triples.
    #[cfg(feature = "cuda")]
    pub(super) fn device_mapping(&self) -> Option<Vec<u32>> {
        if let Some(range) = self.contiguous_range() {
            u32::try_from(range.end).ok()?;
            return Some(vec![u32::try_from(range.start).ok()?]);
        }
        self.device_arguments(&(0..self.lengths.len()).collect::<Vec<_>>(), &self.lengths)
    }

    /// Maps logical operand arguments into free coordinates followed by folded
    /// coordinates. Repeated arguments (trace) add signed strides; absent
    /// arguments (broadcast) have zero stride. No Cartesian index array is built.
    #[cfg(feature = "cuda")]
    pub(super) fn device_arguments(
        &self,
        arguments: &[usize],
        lengths: &[usize],
    ) -> Option<Vec<u32>> {
        if arguments.len() != self.lengths.len() {
            return None;
        }
        let mut strides = vec![0_i128; lengths.len()];
        for (axis, &argument) in arguments.iter().enumerate() {
            if *lengths.get(argument)? != self.lengths[axis] {
                return None;
            }
            let stride = self.strides[axis] as i128;
            strides[argument] = strides[argument].checked_add(if self.reversed[axis] {
                -stride
            } else {
                stride
            })?;
        }
        let mut low = self.base as i128;
        let mut high = low;
        let mut words = vec![
            u32::try_from(self.base).ok()?,
            u32::try_from(lengths.len()).ok()?,
        ];
        for (&length, stride) in lengths.iter().zip(strides) {
            let distance = stride.checked_mul(length.saturating_sub(1) as i128)?;
            low = low.checked_add(distance.min(0))?;
            high = high.checked_add(distance.max(0))?;
            words.extend([
                u32::try_from(length).ok()?,
                u32::try_from(stride.unsigned_abs()).ok()?,
                u32::from(stride < 0),
            ]);
        }
        if low < 0 || high > u32::MAX as i128 {
            return None;
        }
        Some(words)
    }

    /// Cache identity depends on native addresses, not local mathematical labels.
    #[cfg(all(feature = "cuda", feature = "sparse"))]
    pub(super) fn same_addressing(&self, other: &Self) -> bool {
        self.base == other.base
            && self.lengths == other.lengths
            && self.strides == other.strides
            && self.reversed == other.reversed
    }

    /// Copies exact native values in maximal forward-contiguous trailing blocks.
    /// Common short blocks and up to two forward outer arguments use constant
    /// slice lengths and direct nested loops; other regular layouts retain carry
    /// addressing. The source is the complete prevalidated owning allocation.
    #[cfg(feature = "cpu")]
    pub(super) fn append_blocks<R: Copy>(&self, source: &[R], output: &mut Vec<R>) {
        if self.length == 0 {
            return;
        }
        let mut length = 1;
        let mut outer = self.lengths.len();
        for axis in (0..self.lengths.len()).rev() {
            if self.lengths[axis] > 1 && (self.reversed[axis] || self.strides[axis] != length) {
                break;
            }
            length *= self.lengths[axis];
            outer = axis;
        }
        if outer == 0 {
            output.extend_from_slice(&source[self.base..self.base + length]);
            return;
        }
        macro_rules! run {
            ($count:expr) => {
                self.append_fixed_blocks::<R, $count>(source, output, length, outer)
            };
        }
        match length {
            1 => run!(1),
            2 => run!(2),
            3 => run!(3),
            4 => run!(4),
            8 => run!(8),
            16 => run!(16),
            32 => run!(32),
            _ => run!(0),
        }
    }
    /// Constant short block lengths make ordinary copies inlineable; arbitrary
    /// lengths retain the same exact slice-copy behavior and admission proof.
    #[cfg(feature = "cpu")]
    fn append_fixed_blocks<R: Copy, const LENGTH: usize>(
        &self,
        source: &[R],
        output: &mut Vec<R>,
        length: usize,
        outer: usize,
    ) {
        let length = if LENGTH == 0 { length } else { LENGTH };
        if outer <= 2 && !self.reversed[..outer].iter().any(|reversed| *reversed) {
            if outer == 1 {
                for first in 0..self.lengths[0] {
                    let start = self.base + first * self.strides[0];
                    output.extend_from_slice(&source[start..start + length]);
                }
            } else {
                for first in 0..self.lengths[0] {
                    for second in 0..self.lengths[1] {
                        let start = self.base + first * self.strides[0] + second * self.strides[1];
                        output.extend_from_slice(&source[start..start + length]);
                    }
                }
            }
        } else {
            let positions = PositionIterator {
                layout: Some(self),
                coordinates: vec![0; outer],
                current: self.base,
                remaining: self.length / length,
            };
            for start in positions {
                output.extend_from_slice(&source[start..start + length]);
            }
        }
    }
    /// Iterates logical addresses with carry arithmetic rather than per-entry
    /// division. Contiguous layouts use a plain range and allocate no coordinates.
    pub(super) fn positions(&self) -> PositionIterator<'_> {
        if let Some(range) = self.contiguous_range() {
            return PositionIterator::linear(range.start, range.len());
        }
        PositionIterator {
            layout: Some(self),
            coordinates: vec![0; self.lengths.len()],
            current: self.base,
            remaining: self.length,
        }
    }
    /// Reorders index slots without touching values or changing logical labels.
    #[cfg(feature = "tensor")]
    pub(super) fn permuted(&self, order: &[usize]) -> Self {
        Self {
            base: self.base,
            #[cfg(feature = "tensor")]
            owner_lengths: self.owner_lengths.clone(),
            regions: self.regions.clone(),
            arguments: order.iter().map(|axis| self.arguments[*axis]).collect(),
            lengths: order.iter().map(|axis| self.lengths[*axis]).collect(),
            strides: order.iter().map(|axis| self.strides[*axis]).collect(),
            reversed: order.iter().map(|axis| self.reversed[*axis]).collect(),
            length: self.length,
        }
    }
    /// Chooses an internal dense layout without changing mathematical axis order.
    pub(super) fn dense(axes: &[Axis]) -> Self {
        let lengths: Vec<_> = axes.iter().map(Axis::len).collect();
        if lengths.contains(&0) {
            return Self {
                base: 0,
                #[cfg(feature = "tensor")]
                owner_lengths: lengths.clone(),
                regions: lengths
                    .iter()
                    .map(|length| Positions::full(*length))
                    .collect(),
                arguments: (0..lengths.len()).collect(),
                strides: vec![0; lengths.len()],
                reversed: vec![false; lengths.len()],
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
            #[cfg(feature = "tensor")]
            owner_lengths: lengths.clone(),
            regions: lengths
                .iter()
                .map(|length| Positions::full(*length))
                .collect(),
            arguments: (0..lengths.len()).collect(),
            lengths,
            strides,
            reversed: vec![false; axes.len()],
            length: stride,
        }
    }
    /// A pointwise result may share immutable addressing only when it describes
    /// a fresh dense owner completely. Noncanonical prefixes, permutations and
    /// selections require a new result layout.
    pub(super) fn is_canonical_dense(&self, axes: &[Axis]) -> bool {
        #[cfg(feature = "tensor")]
        if self.owner_lengths != self.lengths {
            return false;
        }
        self.base == 0
            && self.lengths.len() == axes.len()
            && self
                .lengths
                .iter()
                .zip(axes)
                .all(|(length, axis)| *length == axis.len())
            && self.arguments.len() == self.lengths.len()
            && self
                .arguments
                .iter()
                .enumerate()
                .all(|(index, argument)| index == *argument)
            && self.regions.len() == self.lengths.len()
            && self
                .regions
                .iter()
                .zip(&self.lengths)
                .all(|(region, length)| {
                    region.first == 0
                        && region.step == 1
                        && !region.reversed
                        && region.length == *length
                })
            && self.reversed.len() == self.lengths.len()
            && self.strides.len() == self.lengths.len()
            && self.reversed.iter().all(|reversed| !reversed)
            && self.contiguous_range() == Some(0..self.length)
    }
    /// Proves a complete owner borrow, excluding contiguous prefixes and selected aliases.
    #[cfg(feature = "sparse")]
    pub(super) fn is_complete_owner(&self) -> bool {
        let length = if self.owner_lengths.contains(&0) {
            0
        } else {
            self.owner_lengths.iter().product()
        };
        self.contiguous_range() == Some(0..length)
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
        for ((length, stride), reversed) in self
            .lengths
            .iter()
            .zip(&self.strides)
            .zip(&self.reversed)
            .rev()
        {
            if *length > 1 && (*stride != expected || *reversed) {
                return None;
            }
            expected *= length;
        }
        Some(self.base..self.base + length)
    }
    /// Uses prepared strides only; no names or representation tags enter this loop.
    pub(super) fn position(&self, mut ordinal: usize) -> usize {
        let mut position = self.base;
        for ((length, stride), reversed) in self
            .lengths
            .iter()
            .zip(&self.strides)
            .zip(&self.reversed)
            .rev()
        {
            let distance = (ordinal % length) * stride;
            if *reversed {
                position -= distance;
            } else {
                position += distance;
            }
            ordinal /= length;
        }
        position
    }
    /// Composes a checked regular region while preserving its selected labels.
    #[cfg(feature = "tensor")]
    pub(super) fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Self {
        let mut base = self.base;
        let mut strides = Vec::new();
        let mut reversed = Vec::new();
        let mut arguments = Vec::new();
        let mut regions = self.regions.clone();
        for (logical, ((_axis, positions), stride)) in axes
            .iter()
            .zip(&selection.positions)
            .zip(&self.strides)
            .enumerate()
        {
            let original = self.arguments[logical];
            regions[original] = regions[original].selected(positions);
            let distance = positions.first * stride;
            if self.reversed[logical] {
                base -= distance;
            } else {
                base += distance;
            }
            if selection.retained[logical] {
                strides.push(if positions.length > 1 {
                    *stride * positions.step
                } else {
                    *stride
                });
                reversed.push(self.reversed[logical] ^ positions.reversed);
                arguments.push(self.arguments[logical]);
            }
        }
        Self {
            base,
            #[cfg(feature = "tensor")]
            owner_lengths: self.owner_lengths.clone(),
            regions,
            arguments,
            lengths: selection.axes.iter().map(Axis::len).collect(),
            strides,
            reversed,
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
                    .all(|(a, b)| a.contains(b)))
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
                .all(|(a, b)| a.overlaps(b))
    }
    /// Inverts a regular alias without enumerating its logical entries.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) fn ordinal(&self, mut position: usize) -> Option<usize> {
        if self.length == 0 {
            return None;
        }
        let mut result = 0usize;
        for original in (0..self.owner_lengths.len()).rev() {
            let coordinate = position % self.owner_lengths[original];
            position /= self.owner_lengths[original];
            let region = &self.regions[original];
            if !region.contains_position(coordinate) {
                return None;
            }
            if let Some(logical) = self
                .arguments
                .iter()
                .position(|argument| *argument == original)
            {
                let distance = if region.reversed {
                    region.first - coordinate
                } else {
                    coordinate - region.first
                };
                let component = if region.length <= 1 {
                    0
                } else {
                    distance / region.step
                };
                result += component * self.lengths[logical + 1..].iter().product::<usize>();
            }
        }
        (position == 0).then_some(result)
    }
    /// Tests whether one logical output entry is subject to an overlapping alias bound.
    pub(super) fn entry_is_within(&self, mut ordinal: usize, other: &Self) -> bool {
        for (original, region) in self.regions.iter().enumerate() {
            if !self.arguments.contains(&original)
                && !other.regions[original].contains_position(region.first)
            {
                return false;
            }
        }
        for (logical, length) in self.lengths.iter().enumerate().rev() {
            let original = self.arguments[logical];
            let coordinate = self.regions[original].at(ordinal % length);
            ordinal /= length;
            if !other.regions[original].contains_position(coordinate) {
                return false;
            }
        }
        true
    }
}

/// One cursor per object traversal; no dtype, labels or allocation enters next().
pub(super) struct PositionIterator<'a> {
    layout: Option<&'a Layout>,
    coordinates: Vec<usize>,
    current: usize,
    remaining: usize,
}
impl PositionIterator<'_> {
    /// Already contiguous observations need no layout object or coordinate buffer.
    pub(super) fn linear(first: usize, length: usize) -> Self {
        Self {
            layout: None,
            coordinates: Vec::new(),
            current: first,
            remaining: length,
        }
    }
}
impl Iterator for PositionIterator<'_> {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        let result = self.current;
        self.remaining -= 1;
        if self.remaining == 0 {
            return Some(result);
        }
        if let Some(layout) = self.layout {
            for axis in (0..self.coordinates.len()).rev() {
                if self.coordinates[axis] + 1 < layout.lengths[axis] {
                    self.coordinates[axis] += 1;
                    if layout.reversed[axis] {
                        self.current -= layout.strides[axis];
                    } else {
                        self.current += layout.strides[axis];
                    }
                    break;
                }
                self.coordinates[axis] = 0;
                let distance = (layout.lengths[axis] - 1) * layout.strides[axis];
                if layout.reversed[axis] {
                    self.current += distance;
                } else {
                    self.current -= distance;
                }
            }
        } else {
            self.current += 1;
        }
        Some(result)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl ExactSizeIterator for PositionIterator<'_> {}
