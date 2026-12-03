//! Composite math objects borrow selected, already-bound roots inside one admitted scope.
use super::*;
use crate::{object::Primitive, scalar::Representation};

/// Captures selected roots under one compute observation, preserving their order and native buffers.
/// Slots are validated before admission; unrelated roots are never copied.
#[cfg(feature = "serde")]
pub(crate) fn observe_roots(
    source: &Instance<ResidentObjects>,
    slots: &[usize],
) -> Result<Vec<NativeObservation>> {
    if slots.iter().any(|&slot| slot >= source.metadata().len()) {
        return Err(Error::new(
            ErrorKind::Execution,
            "composite observation names an absent initialized root",
        ));
    }
    source
        .observe_with(SelectedRoots(slots))
        .map_err(execution_error)
}

/// The borrowed selection cannot outlive the synchronous readback operation.
#[cfg(feature = "serde")]
struct SelectedRoots<'a>(&'a [usize]);
#[cfg(feature = "serde")]
impl Observation<ResidentObjects> for SelectedRoots<'_> {
    type Output = Vec<NativeObservation>;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        values: &ResidentObjects,
    ) -> staged_compute::Result<Self::Output> {
        self.0
            .iter()
            .map(|&slot| values.values[slot].observe(context))
            .collect()
    }
}

/// A higher layer cannot extract mutable aliases from the collection's authoritative owner.
pub(crate) fn derive_roots<T: Value>(
    source: &Instance<ResidentObjects>,
    slots: &[usize],
    metadata: T::Metadata,
    operation: impl FnOnce(&KernelContext<'_>, &[&ResidentValue]) -> staged_compute::Result<T>,
) -> Result<Instance<T>> {
    if slots.iter().any(|&slot| slot >= source.metadata().len()) {
        return Err(Error::new(
            ErrorKind::Execution,
            "composite operation names an absent initialized root",
        ));
    }
    source
        .derive(metadata, |context, values| {
            operation(
                context,
                &slots
                    .iter()
                    .map(|&slot| &values.values[slot])
                    .collect::<Vec<_>>(),
            )
        })
        .map_err(execution_error)
}
/// Explicitly converts a composite's selected inputs into independent numerical owners.
pub(crate) fn convert_roots<R: Representation>(
    source: &Instance<ResidentObjects>,
    slots: &[usize],
) -> Result<Instance<ResidentObjects>> {
    let inputs = source.metadata();
    let mut outputs = Vec::with_capacity(slots.len());
    let mut operations = Vec::with_capacity(slots.len());
    for &slot in slots {
        let input = inputs.get(slot).ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "conversion names an absent composite root",
            )
        })?;
        let mut output = input.clone();
        output.representation = std::any::type_name::<R>();
        output.integer_bounds = None;
        operations.push(
            crate::preparation::CastPrimitive::new::<R>(false)
                .prepare(&output, std::slice::from_ref(input))?,
        );
        outputs.push(output);
    }
    derive_roots(source, slots, outputs.clone(), |context, inputs| {
        let values = operations
            .into_iter()
            .zip(outputs)
            .zip(inputs)
            .map(|((operation, metadata), input)| {
                Ok(ResidentValue {
                    metadata,
                    storage: operation(context, &[*input])?,
                })
            })
            .collect::<staged_compute::Result<Vec<_>>>()?;
        Ok(ResidentObjects { values })
    })
}
