//! Transactional compact output construction, mapping and structural diagnostics.
use super::PackedData;
#[cfg(feature = "cpu")]
use super::PackedValue;
#[cfg(feature = "cpu")]
use crate::preparation::layout::Layout;
use crate::preparation::{output::OutputEntries, runtime::ResidentStorage};
use crate::{
    domain::Axis,
    object::{PackedLayout, Storage},
    scalar::Representation,
};
use staged_compute::{KernelContext, Phase};

/// Streaming logical writer; omitted background entries must be exact canonical zeros.
pub(in crate::preparation) struct PackedOutput<'a, R> {
    pub(super) data: PackedData<R>,
    axes: &'a [Axis],
    storage: Storage,
    pub(super) next: usize,
}
impl<R: Representation> PackedOutput<'_, R> {
    /// Checks support before any mutation of this uncommitted result.
    fn store(&mut self, position: usize, value: R) -> staged_compute::Result<()> {
        if let Some(address) = self.data.support.address(position) {
            if self.storage == Storage::Antisymmetric {
                value.storage_inverse().map_err(|error| {
                    crate::preparation::general::failure(
                        crate::preparation::diagnostic::at_local_entry::<R>(
                            error,
                            "antisymmetric reflection",
                            position,
                            self.axes,
                        ),
                    )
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
pub(in crate::preparation) fn reflection_failure<R: Representation>(
    position: usize,
    storage: Storage,
    axes: &[Axis],
    message: &str,
) -> staged_compute::Error {
    crate::preparation::general::failure(crate::preparation::diagnostic::at_local_entry::<R>(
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
pub(in crate::preparation) fn check_background<R: Representation>(
    value: R,
    position: usize,
    storage: Storage,
    axes: &[Axis],
) -> staged_compute::Result<()> {
    if value.is_storage_default() {
        return Ok(());
    }
    Err(crate::preparation::general::failure(
        crate::preparation::diagnostic::at_local_entry::<R>(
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
pub(in crate::preparation) fn produce<R: Representation>(
    context: &KernelContext<'_>,
    storage: Storage,
    axes: &[Axis],
    fill: impl FnOnce(&mut PackedOutput<'_, R>) -> staged_compute::Result<()>,
) -> staged_compute::Result<ResidentStorage> {
    let support = PackedLayout::new(storage, axes).map_err(crate::preparation::general::failure)?;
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
                data: PackedData {
                    values,
                    support,
                    all_default: false,
                    facts: crate::preparation::native_data::NumericalFacts::new(),
                },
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

/// Zero-preserving operations transform a complete unchanged support directly.
/// Implicit structural zeros have no stored signed-zero payload to transform.
#[cfg(feature = "cpu")]
pub(in crate::preparation) fn map_canonical<S: Representation, T: Representation>(
    context: &KernelContext<'_>,
    storage: Storage,
    axes: &[Axis],
    support: PackedLayout,
    source: &[S],
    mut evaluate: impl FnMut(usize, S) -> staged_compute::Result<T>,
) -> Option<staged_compute::Result<ResidentStorage>> {
    if !storage.is_packed() {
        return None;
    }
    let target = match PackedLayout::new(storage, axes) {
        Ok(target) => target,
        Err(error) => return Some(Err(crate::preparation::general::failure(error))),
    };
    if target != support {
        return None;
    }
    Some(produce(context, storage, axes, |output| {
        for (position, value) in support.positions().zip(source.iter().copied()) {
            output.data.values.push(evaluate(position, value)?);
        }
        output.next = support.logical_len();
        Ok(())
    }))
}

/// A selected/reflected unary result retains forced zeros without projecting any
/// explicitly stored value. Reflected pairs still undergo ordinary validation.
#[cfg(feature = "cpu")]
pub(in crate::preparation) fn map_structural_zeros<R: Representation>(
    context: &KernelContext<'_>,
    storage: Storage,
    axes: &[Axis],
    source: &crate::preparation::runtime::ReadValues<'_, R>,
    mut evaluate: impl FnMut(usize, R) -> staged_compute::Result<R>,
) -> Option<staged_compute::Result<ResidentStorage>> {
    if !storage.is_packed() || !source.is_packed() {
        return None;
    }
    let support = match PackedLayout::new(storage, axes) {
        Ok(support) => support,
        Err(error) => return Some(Err(crate::preparation::general::failure(error))),
    };
    Some(produce(context, storage, axes, |output| {
        for (entry, value) in source.iter().enumerate() {
            let forced_background =
                support.address(entry).is_none() && support.reflected_position(entry).is_none();
            if forced_background && source.packed_background(entry) == Some(true) {
                output.push_checked(R::storage_default())?;
            } else {
                output.push_checked(evaluate(entry, value)?)?;
            }
        }
        Ok(())
    }))
}

/// Canonical positive-zero initialization can use lazy OS zero pages while
/// retaining a concrete contiguous native owner and its full resource charge.
#[cfg(feature = "cpu")]
pub(in crate::preparation) fn produce_zeroed<R: Representation>(
    context: &KernelContext<'_>,
    storage: Storage,
    axes: &[Axis],
) -> staged_compute::Result<ResidentStorage> {
    use std::sync::{Arc, RwLock};
    let support = PackedLayout::new(storage, axes).map_err(crate::preparation::general::failure)?;
    let bytes = support
        .stored_len()
        .checked_mul(std::mem::size_of::<R>())
        .ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "compact zero payload size overflow")
        })?;
    let owner = Arc::new(context.allocate_host(bytes, || {
        Ok(RwLock::new(PackedData {
            values: crate::preparation::zeroed::values::<R>(support.stored_len())?,
            support,
            all_default: true,
            facts: crate::preparation::native_data::NumericalFacts::new(),
        }))
    })?);
    Ok(ResidentStorage::from_payload(PackedValue::new(
        owner,
        Layout::dense(axes),
        storage,
        axes.into(),
    )))
}
