//! Full complex transforms gather one argument and write native output directly.
use super::{
    FourierPrimitive, FourierReal, KernelElement, ObjectMetadata, PreparedPrimitive, failure,
};
use crate::{Error, ErrorKind, Result, object::Storage, scalar::ComplexValue};
use std::sync::{Arc, Mutex};

/// One immutable native plan and its managed memory reservation.
type CachedPlan<R> =
    Arc<staged_compute::HostAllocation<Arc<dyn super::super::backend::complex_fft::Plan<R>>>>;

/// Plans and mutable scratch are admitted independently; empty batches need neither.
pub(super) fn kernel<R: FourierReal + KernelElement>(
    operation: &FourierPrimitive,
    output: &ObjectMetadata,
    input: &ObjectMetadata,
) -> Result<PreparedPrimitive>
where
    ComplexValue<R>: KernelElement,
{
    let cardinality = crate::domain::validate_axes(&output.axes)?;
    let (inner, outer) = super::batch_shape(input, operation.axis)?;
    let operation = operation.clone();
    let output = output.clone();
    let cached_plan = Mutex::new(None::<CachedPlan<R>>);
    Ok(Box::new(move |context, inputs| {
        let zero = ComplexValue::new(R::storage_default(), R::storage_default());
        if cardinality == 0 {
            return crate::preparation::produce_values(
                context,
                output.storage,
                &output.axes,
                |_| Ok(zero),
            );
        }
        let plan = {
            let mut cached = cached_plan
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cached.is_none() {
                let bytes = super::planning_memory_bytes::<R>(operation.length).map_err(failure)?;
                *cached = Some(Arc::new(crate::preparation::host_allocation(
                    context,
                    bytes,
                    || {
                        Ok(super::super::native::complex_plan::<R>(
                            operation.length,
                            operation.inverse,
                        ))
                    },
                )?));
            }
            Arc::clone(cached.as_ref().expect("initialized complex Fourier plan"))
        };
        let plan = context.host(&plan)?;
        let scratch_length = plan.scratch_length(operation.inverse);
        let source = inputs[0].storage.read::<ComplexValue<R>>(context)?;
        let contiguous = source.contiguous();
        if output.storage == Storage::Dense
            && inner == 1
            && let Some(contiguous) = contiguous
        {
            // The fresh admitted result is the transform's private signal buffer.
            // Each batch keeps the same native plan, scaling and finite checks;
            // no source values alias the destructive transform or its scratch.
            let scratch_bytes = scratch_length
                .checked_mul(size_of::<ComplexValue<R>>())
                .ok_or_else(|| {
                    failure(Error::new(
                        ErrorKind::Overflow,
                        "complex Fourier workspace admission overflows",
                    ))
                })?;
            let _workspace =
                crate::preparation::host_allocation(context, scratch_bytes, || Ok(()))?;
            let mut scratch = vec![zero; scratch_length];
            return crate::preparation::runtime::ResidentStorage::native_with_matching_layout::<
                ComplexValue<R>,
            >(context, &output.axes, &inputs[0].storage, |values| {
                values.extend_from_slice(contiguous);
                for signal in values.chunks_exact_mut(operation.length) {
                    plan.transform(
                        signal,
                        &mut scratch,
                        operation.normalization,
                        operation.inverse,
                    )
                    .map_err(failure)?;
                }
                Ok(())
            });
        }
        let workspace_bytes = operation
            .length
            .checked_add(scratch_length)
            .and_then(|entries| entries.checked_mul(size_of::<ComplexValue<R>>()))
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "complex Fourier workspace admission overflows",
                ))
            })?;
        let _workspace = crate::preparation::host_allocation(context, workspace_bytes, || Ok(()))?;
        let mut signal = vec![zero; operation.length];
        let mut scratch = vec![zero; scratch_length];
        let mut fill = |values: &mut Vec<ComplexValue<R>>| -> staged_compute::Result<()> {
            values.resize(cardinality, zero);
            for batch in 0..outer {
                for lane in 0..inner {
                    if inner == 1
                        && let Some(contiguous) = contiguous
                    {
                        signal.copy_from_slice(
                            &contiguous[batch * operation.length..(batch + 1) * operation.length],
                        );
                    } else if let Some(contiguous) = contiguous {
                        for (sample, value) in signal.iter_mut().enumerate() {
                            *value = contiguous[(batch * operation.length + sample) * inner + lane];
                        }
                    } else {
                        for (sample, value) in signal.iter_mut().enumerate() {
                            *value = source.get((batch * operation.length + sample) * inner + lane);
                        }
                    }
                    plan.transform(
                        &mut signal,
                        &mut scratch,
                        operation.normalization,
                        operation.inverse,
                    )
                    .map_err(failure)?;
                    if inner == 1 {
                        values[batch * operation.length..(batch + 1) * operation.length]
                            .copy_from_slice(&signal);
                    } else {
                        for (sample, &value) in signal.iter().enumerate() {
                            values[(batch * operation.length + sample) * inner + lane] = value;
                        }
                    }
                }
            }
            Ok(())
        };
        if output.storage == Storage::Dense {
            crate::preparation::runtime::ResidentStorage::native_with_matching_layout::<
                ComplexValue<R>,
            >(context, &output.axes, &inputs[0].storage, fill)
        } else {
            let pending_bytes = cardinality
                .checked_mul(size_of::<ComplexValue<R>>())
                .ok_or_else(|| {
                    failure(Error::new(
                        ErrorKind::Overflow,
                        "complex Fourier output workspace overflows",
                    ))
                })?;
            let _pending = crate::preparation::host_allocation(context, pending_bytes, || Ok(()))?;
            let mut pending = Vec::with_capacity(cardinality);
            fill(&mut pending)?;
            crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
                Ok(pending[ordinal])
            })
        }
    }))
}
