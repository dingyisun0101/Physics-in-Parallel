use super::value::ResidentValue;
#[cfg(feature = "cpu")]
use super::{
    diagnostic::at_entry,
    element::Element,
    value::{NativeSnapshot, ObjectMetadata},
};
use crate::{Error, ErrorKind, scalar::Representation};
#[cfg(feature = "cpu")]
use crate::{Result, scalar::ComplexValue};

/// Borrowed numerical source; no allocation or dtype selection occurs at construction.
pub(crate) struct WriteNative<'a, R: Representation> {
    values: &'a [R],
    #[cfg(feature = "tensor")]
    selection: Option<&'a crate::domain::ResolvedSelection>,
}
impl<'a, R: Representation> WriteNative<'a, R> {
    /// Describes one full logical overwrite in the existing representation.
    pub(crate) fn full(values: &'a [R]) -> Self {
        Self {
            values,
            #[cfg(feature = "tensor")]
            selection: None,
        }
    }
    /// Describes a selected overwrite; the exclusive frontend capability owns access.
    #[cfg(feature = "tensor")]
    pub(crate) fn selected(
        values: &'a [R],
        selection: &'a crate::domain::ResolvedSelection,
    ) -> Self {
        Self {
            values,
            selection: Some(selection),
        }
    }
}

impl<R: Representation> staged_compute::Edit<ResidentValue> for WriteNative<'_, R> {
    type Output = ();
    fn edit(
        self,
        context: &staged_compute::KernelContext<'_>,
        value: &mut ResidentValue,
    ) -> staged_compute::Result<()> {
        let failure =
            |error| staged_compute::Error::caused_by(staged_compute::Phase::Execution, error);
        if value.metadata.representation != std::any::type_name::<R>() {
            return Err(failure(Error::new(
                ErrorKind::Representation,
                "write representation differs from the fixed destination; request an explicit conversion",
            )));
        }
        #[cfg(feature = "tensor")]
        let axes = self
            .selection
            .map_or(value.metadata.axes.as_ref(), |selection| {
                selection.axes.as_ref()
            });
        #[cfg(not(feature = "tensor"))]
        let axes = value.metadata.axes.as_ref();
        if self.values.len() != crate::domain::validate_axes(axes).map_err(failure)? {
            return Err(failure(Error::new(
                ErrorKind::Indices,
                "write length differs from the destination's logical index sets",
            )));
        }
        #[cfg(feature = "cpu")]
        {
            let temporary = context.allocate_host(std::mem::size_of_val(self.values), || {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(self.values.len())
                    .map_err(|error| {
                        staged_compute::Error::caused_by(staged_compute::Phase::Resource, error)
                    })?;
                values.extend_from_slice(self.values);
                Ok(NativeSnapshot::new(values))
            })?;
            let values = context.host(&temporary)?;
            validate(values, &value.metadata, axes).map_err(failure)?;
            #[cfg(feature = "tensor")]
            if let Some(selection) = self.selection {
                return value.storage.write_selection(
                    context,
                    &value.metadata.axes,
                    selection,
                    values,
                );
            }
            value.storage.write(context, values)
        }
        #[cfg(not(feature = "cpu"))]
        {
            let _ = context;
            Err(failure(Error::new(
                ErrorKind::Unsupported,
                "ready writes require the CPU backend for validation",
            )))
        }
    }
}

/// Selects a typed validation loop once, preserving full-width integer bounds.
#[cfg(feature = "cpu")]
fn validate(
    values: &NativeSnapshot,
    metadata: &ObjectMetadata,
    axes: &[crate::domain::Axis],
) -> Result<()> {
    fn typed<R: Element>(
        values: &NativeSnapshot,
        metadata: &ObjectMetadata,
        axes: &[crate::domain::Axis],
    ) -> Result<()> {
        for (entry, value) in values.native_values::<R>()?.iter().enumerate() {
            value
                .validate()
                .map_err(|error| at_entry::<R>(error, 0, "ready write", entry, axes))?;
            if let Some(bounds) = metadata.integer_bounds
                && !value.satisfies(&bounds)
            {
                return Err(at_entry::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        format!(
                            "write violates the destination's fixed lifetime bounds {bounds:?}"
                        ),
                    ),
                    0,
                    "ready write",
                    entry,
                    axes,
                ));
            }
        }
        Ok(())
    }
    macro_rules! dispatch { ($($kind:ty),*) => {$(if metadata.representation == std::any::type_name::<$kind>() { return typed::<$kind>(values, metadata, axes); })*}; }
    dispatch!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>,
        bool
    );
    Err(Error::new(
        ErrorKind::Representation,
        "unregistered write representation",
    ))
}
