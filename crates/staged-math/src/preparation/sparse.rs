//! Ordered native sparse owners. Stored entries include signed floating zeros;
//! only canonical positive zero (or false) is represented by absence.
#[cfg(feature = "cpu")]
use super::runtime::Payload;
#[cfg(feature = "cpu")]
use super::value::NativeSnapshot;
use super::{layout::Layout, output::OutputEntries, runtime::ResidentStorage};
#[cfg(feature = "cpu")]
use crate::domain::ResolvedSelection;
use crate::{domain::Axis, scalar::Representation};
use staged_compute::{HostAllocation, KernelContext, Phase};
use std::sync::Arc;
#[cfg(feature = "cpu")]
use std::sync::RwLock;

/// Native indexed payload and its capacity reservation live and drop together.
pub(super) struct SparseData<R> {
    /// Sorted original-owner ordinals; iteration never depends on hashing order.
    pub(super) entries: Vec<(usize, R)>,
    #[cfg(feature = "cuda")]
    pub(super) device: std::sync::OnceLock<std::sync::Mutex<Option<super::cuda::sparse::Csr>>>,
    /// Capacity bytes include index/value tuple padding, excluding allocator metadata.
    _reservation: Option<HostAllocation<()>>,
    #[cfg(feature = "cpu")]
    pub(super) facts: super::native_data::NumericalFacts,
}
impl<R> SparseData<R> {
    /// Access requires the sparse owner's read guard; commit replaces or invalidates facts.
    #[cfg(feature = "cpu")]
    pub(super) fn numerical_facts(&self) -> &super::native_data::NumericalFacts {
        &self.facts
    }

    fn new() -> Self {
        Self {
            entries: Vec::new(),
            #[cfg(feature = "cuda")]
            device: std::sync::OnceLock::new(),
            _reservation: None,
            #[cfg(feature = "cpu")]
            facts: super::native_data::NumericalFacts::new(),
        }
    }
    /// Admits a complete replacement capacity while the previous charge is held.
    #[inline]
    fn reserve(
        &mut self,
        context: &KernelContext<'_>,
        minimum: usize,
    ) -> staged_compute::Result<()> {
        if minimum <= self.entries.capacity() {
            return Ok(());
        }
        self.grow(context, minimum)
    }
    /// Allocating growth stays outside the common already-admitted append path.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, context: &KernelContext<'_>, minimum: usize) -> staged_compute::Result<()> {
        let capacity = minimum.max(self.entries.capacity().checked_mul(2).unwrap_or(minimum));
        let bytes = capacity
            .checked_mul(std::mem::size_of::<(usize, R)>())
            .ok_or_else(|| {
                staged_compute::Error::new(Phase::Resource, "sparse capacity byte count overflow")
            })?;
        #[cfg(feature = "cpu")]
        {
            let reservation = context.allocate_host(bytes, || Ok(()))?;
            self.entries
                .try_reserve_exact(capacity - self.entries.len())
                .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
            self._reservation = Some(reservation);
            Ok(())
        }
        #[cfg(not(feature = "cpu"))]
        {
            let _ = (context, bytes);
            Err(staged_compute::Error::new(
                Phase::Backend,
                "sparse initialization requires the cpu feature",
            ))
        }
    }
}
/// A launch-local streaming fill, with no array sized by logical cardinality.
pub(super) struct SparseOutput<'a, 'context, R: Representation> {
    /// The compute-owned admission scope, never another execution pool.
    context: &'a KernelContext<'context>,
    /// Indexed values accumulated by this uncommitted result.
    data: SparseData<R>,
    /// Declared full logical cardinality.
    length: usize,
    /// Number of initialized logical entries, including implicit background.
    next: usize,
}
impl<R: Representation> OutputEntries<R> for SparseOutput<'_, '_, R> {
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn reserve_hint(&mut self, entries: usize) {
        let _ = self.data.reserve(self.context, entries.min(self.length));
    }
    fn push_checked(&mut self, value: R) -> staged_compute::Result<()> {
        if self.next >= self.length {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "sparse fill exceeds declared cardinality",
            ));
        }
        if !value.is_storage_default() {
            self.data
                .reserve(self.context, self.data.entries.len() + 1)?;
            self.data.entries.push((self.next, value));
        }
        self.next += 1;
        Ok(())
    }
    fn resize_checked(&mut self, length: usize, value: R) -> staged_compute::Result<()> {
        if length > self.length {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "sparse fill exceeds declared cardinality",
            ));
        }
        if length < self.next {
            self.data.entries.retain(|(index, _)| *index < length);
            self.next = length;
        }
        if value.is_storage_default() {
            self.next = length;
            return Ok(());
        }
        while self.next < length {
            self.push_checked(value)?;
        }
        Ok(())
    }
    fn set_checked(&mut self, index: usize, value: R) -> staged_compute::Result<()> {
        if index >= self.next {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "sparse replacement precedes initialization",
            ));
        }
        match self
            .data
            .entries
            .binary_search_by_key(&index, |(index, _)| *index)
        {
            Ok(position) if value.is_storage_default() => {
                self.data.entries.remove(position);
            }
            Ok(position) => self.data.entries[position].1 = value,
            Err(_) if value.is_storage_default() => {}
            Err(position) => {
                self.data
                    .reserve(self.context, self.data.entries.len() + 1)?;
                self.data.entries.insert(position, (index, value));
            }
        }
        Ok(())
    }
}
/// Erases one completed typed sparse owner, after validating its logical fill.
pub(super) fn produce<R: Representation>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    fill: impl FnOnce(&mut SparseOutput<'_, '_, R>) -> staged_compute::Result<()>,
) -> staged_compute::Result<ResidentStorage> {
    let layout = Arc::new(Layout::dense(axes));
    let mut output = SparseOutput {
        context,
        data: SparseData::new(),
        length: layout.len(),
        next: 0,
    };
    fill(&mut output)?;
    if output.next != output.length {
        return Err(staged_compute::Error::new(
            Phase::Execution,
            "sparse kernel produced the wrong logical cardinality",
        ));
    }
    #[cfg(feature = "cpu")]
    {
        let owner = Arc::new(context.allocate_host(0, || Ok(RwLock::new(output.data)))?);
        Ok(ResidentStorage::from_payload(SparseValue::<R> {
            owner,
            layout,
        }))
    }
    #[cfg(not(feature = "cpu"))]
    {
        Err(staged_compute::Error::new(
            Phase::Backend,
            "sparse initialization requires the cpu feature",
        ))
    }
}
/// Builds a known-cardinality canonical sparse owner with one reservation.
/// The private producer proves sorted unique original ordinals and canonical
/// nondefault values; source copies retain that existing proof without rescanning.
/// Mappings filter canonical positive zeros before publication. Signed-zero
/// records and the complete admitted allocation capacity remain owned together.
#[cfg(feature = "cpu")]
pub(super) fn produce_sorted<R: Representation>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    count: usize,
    fill: impl FnOnce(&mut Vec<(usize, R)>) -> staged_compute::Result<()>,
) -> staged_compute::Result<ResidentStorage> {
    let bytes = count
        .checked_mul(std::mem::size_of::<(usize, R)>())
        .ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "sparse canonical capacity overflow")
        })?;
    let reservation = context.allocate_host(bytes, || Ok(()))?;
    let layout = Arc::new(Layout::dense(axes));
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
    fill(&mut entries)?;
    debug_assert!(entries.len() <= count);
    debug_assert!(
        entries
            .iter()
            .all(|(ordinal, value)| *ordinal < layout.len() && !value.is_storage_default())
    );
    debug_assert!(entries.windows(2).all(|pair| pair[0].0 < pair[1].0));
    let data = SparseData {
        entries,
        #[cfg(feature = "cuda")]
        device: std::sync::OnceLock::new(),
        _reservation: Some(reservation),
        facts: super::native_data::NumericalFacts::new(),
    };
    let owner = Arc::new(context.allocate_host(0, || Ok(RwLock::new(data)))?);
    Ok(ResidentStorage::from_payload(SparseValue::<R> {
        owner,
        layout,
    }))
}

/// Views share one authoritative sparse allocation and its admission lease.
#[cfg(feature = "cpu")]
pub(super) struct SparseValue<R: Representation> {
    /// One mutable allocation and its resident capacity reservations.
    owner: Arc<HostAllocation<RwLock<SparseData<R>>>>,
    /// Injective mapping from mathematical view order into original ordinals.
    layout: Arc<Layout>,
}
#[cfg(feature = "cpu")]
impl<R: Representation> SparseValue<R> {
    /// Observation is an explicit request for all logical native entries.
    fn snapshot_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
    ) -> staged_compute::Result<NativeSnapshot> {
        let source = context.host(&self.owner)?.read().map_err(|_| {
            staged_compute::Error::new(Phase::Observation, "sparse storage lock was poisoned")
        })?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(source.entries.len().min(layout.len()))
            .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
        if layout.len() == 1 {
            let position = layout.position(0);
            if let Ok(entry) = source
                .entries
                .binary_search_by_key(&position, |(index, _)| *index)
            {
                entries.push((0, source.entries[entry].1));
            }
        } else {
            entries.extend(source.entries.iter().filter_map(|(position, value)| {
                layout.ordinal(*position).map(|ordinal| (ordinal, *value))
            }));
        }
        entries.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        Ok(NativeSnapshot::new_indexed(entries, layout.len()))
    }
    /// Builds the complete replacement before the first numerical mutation.
    #[cfg(feature = "cpu")]
    fn write_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        snapshot: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        let source = snapshot
            .native_values::<R>()
            .map_err(super::general::failure)?;
        self.write_values(context, layout, || source.iter().copied())
    }
    /// Streams a checked independent result into the existing sparse allocation.
    #[cfg(feature = "cpu")]
    pub(super) fn copy_values(
        &self,
        context: &KernelContext<'_>,
        source: &super::runtime::ReadValues<'_, R>,
    ) -> staged_compute::Result<()> {
        self.write_values(context, &self.layout, || source.iter())
    }
    #[cfg(feature = "cpu")]
    /// Two passes over a checked immutable source count and commit its replacement.
    fn write_values<I: ExactSizeIterator<Item = R>>(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        source: impl Fn() -> I,
    ) -> staged_compute::Result<()> {
        if source().len() != layout.len() {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "sparse write cardinality differs from destination",
            ));
        }
        let mut current = context.host(&self.owner)?.write().map_err(|_| {
            staged_compute::Error::new(Phase::Execution, "sparse storage lock was poisoned")
        })?;
        // A single existing entry can be replaced/removed without moving any other entry.
        if source().len() == 1 {
            let value = source().next().expect("one checked source entry");
            let position = layout.position(0);
            if let Ok(entry) = current
                .entries
                .binary_search_by_key(&position, |(index, _)| *index)
            {
                current.facts.invalidate();
                #[cfg(feature = "cuda")]
                if let Some(cache) = current.device.get() {
                    *cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                }
                if value.is_storage_default() {
                    current.entries.remove(entry);
                } else {
                    current.entries[entry].1 = value;
                }
                return Ok(());
            }
            if value.is_storage_default() {
                return Ok(());
            }
        }
        let survivors = current
            .entries
            .iter()
            .filter(|(position, _)| layout.ordinal(*position).is_none())
            .count();
        let additions = source().filter(|value| !value.is_storage_default()).count();
        let count = survivors.checked_add(additions).ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "sparse replacement cardinality overflow")
        })?;
        let mut replacement = SparseData::new();
        replacement.reserve(context, count)?;
        replacement.entries.extend(
            current
                .entries
                .iter()
                .filter(|(position, _)| layout.ordinal(*position).is_none())
                .copied(),
        );
        replacement.entries.extend(
            layout
                .positions()
                .zip(source())
                .filter(|(_, value)| !value.is_storage_default()),
        );
        replacement
            .entries
            .sort_unstable_by_key(|(position, _)| *position);
        *current = replacement;
        Ok(())
    }
}
#[cfg(feature = "cpu")]
impl<R: Representation> Payload for SparseValue<R> {
    fn sparse_read(&self) -> Option<(&dyn std::any::Any, &Layout)> {
        Some((&self.owner, &self.layout))
    }
    fn alias(&self) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::clone(&self.layout),
        })
    }
    #[cfg(feature = "cpu")]
    fn len(&self) -> usize {
        self.layout.len()
    }
    fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::new(self.layout.selected(axes, selection)),
        })
    }
    fn permuted(&self, order: &[usize]) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::new(self.layout.permuted(order)),
        })
    }
    #[cfg(feature = "cpu")]
    fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout, values)
    }
    #[cfg(feature = "cpu")]
    fn write_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout.selected(axes, selection), values)
    }
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout)
    }
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout.selected(axes, selection))
    }
}
