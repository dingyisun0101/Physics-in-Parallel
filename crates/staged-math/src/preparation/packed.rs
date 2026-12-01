//! Compact independent matrix entries retain checked zero support through every alias.
#[cfg(feature = "cpu")]
use super::layout::Layout;
use super::{output::OutputEntries, runtime::ResidentStorage};
use crate::{
    domain::Axis,
    object::{PackedLayout, Storage},
    scalar::Representation,
};
use staged_compute::{KernelContext, Phase};
pub(super) mod canonical;
#[cfg(feature = "cpu")]
pub(super) mod product;
#[cfg(feature = "cpu")]
mod resident;
#[cfg(feature = "cpu")]
pub(super) use resident::PackedValue;

/// Typed contiguous canonical entries and the immutable original-owner support.
pub(super) struct PackedData<R> {
    /// Contiguous canonical entries, including exact signed zeros.
    pub(super) values: Vec<R>,
    /// Immutable mapping between logical positions and canonical addresses.
    pub(super) support: PackedLayout,
}
impl<R: Representation> PackedData<R> {
    /// Reads the original owner's logical ordinal without materializing background zeros.
    pub(super) fn get(&self, position: usize) -> R {
        if let Some(reflected) = self.support.reflected_position(position) {
            let value = self.values[self
                .support
                .address(reflected)
                .expect("reflected canonical support")];
            return if self.support.storage() == Storage::Antisymmetric {
                value
                    .storage_inverse()
                    .expect("validated reflected additive inverse")
            } else {
                value
            };
        }
        self.support
            .address(position)
            .map_or_else(R::storage_default, |address| self.values[address])
    }
}

/// Streaming logical writer; omitted background entries must be exact canonical zeros.
pub(super) struct PackedOutput<'a, R> {
    data: PackedData<R>,
    axes: &'a [Axis],
    storage: Storage,
    next: usize,
}
impl<R: Representation> PackedOutput<'_, R> {
    /// Checks support before any mutation of this uncommitted result.
    fn store(&mut self, position: usize, value: R) -> staged_compute::Result<()> {
        if let Some(address) = self.data.support.address(position) {
            if self.storage == Storage::Antisymmetric {
                value.storage_inverse().map_err(|error| {
                    super::general::failure(super::diagnostic::at_local_entry::<R>(
                        error,
                        "antisymmetric reflection",
                        position,
                        self.axes,
                    ))
                })?;
            }
            if address == self.data.values.len() {
                self.data.values.push(value);
            } else {
                self.data.values[address] = value;
            }
            Ok(())
        } else if self.data.support.reflected_position(position).is_some() {
            if self.data.get(position).same_storage_value(value) {
                Ok(())
            } else {
                Err(reflection_failure::<R>(
                    position,
                    self.storage,
                    self.axes,
                    "reflected input disagrees with its canonical entry",
                ))
            }
        } else {
            check_background(value, position, self.storage, self.axes)
        }
    }
}
/// Structural diagnostics retain the original mathematical coordinate and fixed format.
pub(super) fn reflection_failure<R: Representation>(
    position: usize,
    storage: Storage,
    axes: &[Axis],
    message: &str,
) -> staged_compute::Error {
    super::general::failure(super::diagnostic::at_local_entry::<R>(
        crate::Error::new(
            crate::ErrorKind::Domain,
            format!("{} storage: {message}", storage.name()),
        ),
        "reflected matrix validation",
        position,
        axes,
    ))
}
/// Rejects information loss, including a signed zero outside the fixed support.
pub(super) fn check_background<R: Representation>(
    value: R,
    position: usize,
    storage: Storage,
    axes: &[Axis],
) -> staged_compute::Result<()> {
    if value.is_storage_default() {
        return Ok(());
    }
    Err(super::general::failure(
        super::diagnostic::at_local_entry::<R>(
            crate::Error::new(
                crate::ErrorKind::Domain,
                format!(
                    "value {value:?} lies outside fixed {} support; explicitly convert storage before changing the structure",
                    storage.name()
                ),
            ),
            "compact matrix support validation",
            position,
            axes,
        ),
    ))
}
impl<R: Representation> OutputEntries<R> for PackedOutput<'_, R> {
    fn push_checked(&mut self, value: R) -> staged_compute::Result<()> {
        if self.next >= self.data.support.logical_len() {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "compact fill exceeds declared cardinality",
            ));
        }
        self.store(self.next, value)?;
        self.next += 1;
        Ok(())
    }
    fn resize_checked(&mut self, length: usize, value: R) -> staged_compute::Result<()> {
        if length > self.data.support.logical_len() {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "compact fill exceeds declared cardinality",
            ));
        }
        if value.is_storage_default() {
            // Constant-zero initialization touches only the compact allocation.
            self.data
                .values
                .resize(self.data.support.prefix_len(length), R::storage_default());
            self.next = length;
            return Ok(());
        }
        if length < self.next {
            self.data
                .values
                .truncate(self.data.support.prefix_len(length));
            self.next = length;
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
                "compact replacement precedes initialization",
            ));
        }
        self.store(index, value)
    }
}

/// Admits the exact compact payload before filling; never allocates a dense temporary.
pub(super) fn produce<R: Representation>(
    context: &KernelContext<'_>,
    storage: Storage,
    axes: &[Axis],
    fill: impl FnOnce(&mut PackedOutput<'_, R>) -> staged_compute::Result<()>,
) -> staged_compute::Result<ResidentStorage> {
    let support = PackedLayout::new(storage, axes).map_err(super::general::failure)?;
    #[cfg(feature = "cpu")]
    {
        use std::sync::{Arc, RwLock};
        let bytes = support
            .stored_len()
            .checked_mul(std::mem::size_of::<R>())
            .ok_or_else(|| {
                staged_compute::Error::new(Phase::Resource, "compact payload byte count overflow")
            })?;
        let owner = Arc::new(context.allocate_host(bytes, || {
            let mut values = Vec::new();
            values
                .try_reserve_exact(support.stored_len())
                .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
            let mut output = PackedOutput {
                data: PackedData { values, support },
                axes,
                storage,
                next: 0,
            };
            fill(&mut output)?;
            if output.next != support.logical_len()
                || output.data.values.len() != support.stored_len()
            {
                return Err(staged_compute::Error::new(
                    Phase::Execution,
                    "compact fill has the wrong logical cardinality",
                ));
            }
            Ok(RwLock::new(output.data))
        })?);
        Ok(ResidentStorage::from_payload(PackedValue::new(
            owner,
            Layout::dense(axes),
            storage,
            axes.into(),
        )))
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (context, support, fill);
        Err(staged_compute::Error::new(
            Phase::Backend,
            "compact initialization requires the cpu feature",
        ))
    }
}
