//! Views preserve the original compact support; checked writes cannot alter unselected entries.
use super::{PackedData, check_background, reflection_failure};
use crate::preparation::{
    layout::Layout,
    runtime::{Payload, ReadValues},
    value::NativeSnapshot,
};
use crate::{
    domain::{Axis, ResolvedSelection},
    object::Storage,
    scalar::Representation,
};
use staged_compute::{HostAllocation, KernelContext, Phase};
use std::sync::{Arc, RwLock};

/// One launch-local packed allocation shared exclusively by validated aliases.
pub(in crate::preparation) struct PackedValue<R: Representation> {
    /// Canonical native values and their compute admission lease.
    owner: Arc<HostAllocation<RwLock<PackedData<R>>>>,
    /// Current injective mapping into original-owner logical positions.
    layout: Arc<Layout>,
    /// Original support kind remains fixed through all aliases.
    storage: Storage,
    /// Original mathematical labels retained for support-failure diagnostics.
    owner_axes: Arc<[Axis]>,
}
impl<R: Representation> PackedValue<R> {
    /// Copies an unchanged full-owner support in O(stored entries), without background work.
    pub(in crate::preparation) fn copy_canonical(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        storage: Storage,
    ) -> Option<staged_compute::Result<crate::preparation::runtime::ResidentStorage>> {
        let support = match crate::object::PackedLayout::new(storage, axes) {
            Ok(support) => support,
            Err(error) => return Some(Err(crate::preparation::general::failure(error))),
        };
        let source = match context.host(&self.owner).and_then(|owner| {
            owner.read().map_err(|_| {
                staged_compute::Error::new(Phase::Execution, "compact storage lock was poisoned")
            })
        }) {
            Ok(source) => source,
            Err(error) => return Some(Err(error)),
        };
        if source.support != support
            || self.layout.contiguous_range() != Some(0..support.logical_len())
        {
            return None;
        }
        if source.all_default {
            // Recreate the exact canonical bits in an independent concrete owner;
            // no shared zero buffer or delayed numeric fill is introduced.
            return Some(super::produce_zeroed::<R>(context, storage, axes));
        }
        Some(super::produce(context, storage, axes, |output| {
            output.data.values.extend_from_slice(&source.values);
            output.next = support.logical_len();
            Ok(())
        }))
    }
    /// Erases a completed owner only after its source has passed support validation.
    pub(super) fn new(
        owner: Arc<HostAllocation<RwLock<PackedData<R>>>>,
        layout: Layout,
        storage: Storage,
        owner_axes: Arc<[Axis]>,
    ) -> Self {
        Self {
            owner,
            layout: Arc::new(layout),
            storage,
            owner_axes,
        }
    }
    /// Builds a compressed independent observation, including all selected canonical zeros.
    fn snapshot_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
    ) -> staged_compute::Result<NativeSnapshot> {
        let data = context.host(&self.owner)?.read().map_err(|_| {
            staged_compute::Error::new(Phase::Observation, "compact storage lock was poisoned")
        })?;
        let mut entries = Vec::new();
        if self.storage.is_reflected() {
            entries
                .try_reserve_exact(layout.len())
                .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
            entries.extend(
                layout
                    .positions()
                    .enumerate()
                    .filter(|(_, position)| {
                        data.support.address(*position).is_some()
                            || data.support.reflected_position(*position).is_some()
                    })
                    .map(|(ordinal, position)| (ordinal, data.get(position))),
            );
            return Ok(NativeSnapshot::new_indexed(entries, layout.len()));
        }
        entries
            .try_reserve_exact(data.values.len().min(layout.len()))
            .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
        if layout.len() == 1 {
            if let Some(address) = data.support.address(layout.position(0)) {
                entries.push((0, data.values[address]));
            }
        } else {
            entries.extend(data.support.positions().zip(&data.values).filter_map(
                |(position, value)| layout.ordinal(position).map(|ordinal| (ordinal, *value)),
            ));
            entries.sort_unstable_by_key(|entry| entry.0);
        }
        Ok(NativeSnapshot::new_indexed(entries, layout.len()))
    }
    /// Validates the complete write before touching any authoritative numerical entry.
    fn write_values<I: ExactSizeIterator<Item = R>>(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        source: impl Fn() -> I,
        source_at: impl Fn(usize) -> R,
    ) -> staged_compute::Result<()> {
        if source().len() != layout.len() {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "compact write cardinality differs from destination",
            ));
        }
        let mut data = context.host(&self.owner)?.write().map_err(|_| {
            staged_compute::Error::new(Phase::Execution, "compact storage lock was poisoned")
        })?;
        for (position, value) in layout.positions().zip(source()) {
            let canonical = data.support.address(position);
            let reflected = data.support.reflected_position(position);
            if self.storage.is_reflected() && (canonical.is_some() || reflected.is_some()) {
                if self.storage == Storage::Antisymmetric {
                    value.storage_inverse().map_err(|_| {
                        reflection_failure::<R>(
                            position,
                            self.storage,
                            &self.owner_axes,
                            "additive inverse does not fit the fixed representation",
                        )
                    })?;
                }
                let transposed = data.support.transpose_position(position);
                if transposed != position {
                    if let Some(other) = layout.ordinal(transposed) {
                        let other = source_at(other);
                        let expected = if self.storage == Storage::Antisymmetric {
                            other.storage_inverse().map_err(|_| {
                                reflection_failure::<R>(
                                    position,
                                    self.storage,
                                    &self.owner_axes,
                                    "additive inverse does not fit the fixed representation",
                                )
                            })?
                        } else {
                            other
                        };
                        if !value.same_storage_value(expected) {
                            return Err(reflection_failure::<R>(
                                position,
                                self.storage,
                                &self.owner_axes,
                                "write supplies inconsistent reflected entries",
                            ));
                        }
                    } else if !value.same_storage_value(data.get(position)) {
                        return Err(reflection_failure::<R>(
                            position,
                            self.storage,
                            &self.owner_axes,
                            "write would change an unselected reflected entry; select both reflected entries",
                        ));
                    }
                }
            } else if canonical.is_none() {
                check_background(value, position, self.storage, &self.owner_axes)?;
            }
        }
        // Validation above is transactional. Invalidate the constructor proof
        // only at commit, including writes performed through selected aliases.
        data.facts.invalidate();
        data.all_default = false;
        for (position, value) in layout.positions().zip(source()) {
            if let Some(address) = data.support.address(position) {
                data.values[address] = value;
            }
        }
        Ok(())
    }
    /// Copies directly from an independently computed result without a dense snapshot.
    pub(in crate::preparation) fn copy_values(
        &self,
        context: &KernelContext<'_>,
        source: &ReadValues<'_, R>,
    ) -> staged_compute::Result<()> {
        self.write_values(
            context,
            &self.layout,
            || source.iter(),
            |ordinal| source.get(ordinal),
        )
    }
    /// Shared alias descriptor; the original support never changes when axes are selected.
    fn with_layout(&self, layout: Layout) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::new(layout),
            storage: self.storage,
            owner_axes: Arc::clone(&self.owner_axes),
        })
    }
    /// Checks a typed observation before entering transactional selected writes.
    fn write_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        let values = values
            .native_values::<R>()
            .map_err(crate::preparation::general::failure)?;
        self.write_values(
            context,
            layout,
            || values.iter().copied(),
            |ordinal| values[ordinal],
        )
    }
}
impl<R: Representation> Payload for PackedValue<R> {
    fn packed_read(&self) -> Option<(&dyn std::any::Any, &Layout)> {
        Some((&self.owner, &self.layout))
    }
    fn alias(&self) -> Box<dyn Payload> {
        self.with_layout((*self.layout).clone())
    }
    fn len(&self) -> usize {
        self.layout.len()
    }
    fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Box<dyn Payload> {
        self.with_layout(self.layout.selected(axes, selection))
    }
    fn permuted(&self, order: &[usize]) -> Box<dyn Payload> {
        self.with_layout(self.layout.permuted(order))
    }
    fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout, values)
    }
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
