//! Real-to-Hermitian and Hermitian-to-real kernels retain the native real FFT path.
use super::*;

pub(super) fn kernel<R: FourierReal + KernelElement>(
    operation: &FourierPrimitive,
    output: &ObjectMetadata,
    input: &ObjectMetadata,
) -> Result<PreparedPrimitive>
where
    ComplexValue<R>: KernelElement,
{
    let (inner, outer) = batch_shape(input, operation.axis)?;
    let cardinality = crate::domain::validate_axes(&output.axes)?;
    let operation = operation.clone();
    let output = output.clone();
    // A prepared operation shares immutable twiddles, never mutable signals or scratch.
    // The cache is empty during preparation and belongs to that plan's execution context.
    let cached_plan = std::sync::Mutex::new(
        None::<std::sync::Arc<staged_compute::HostAllocation<NativeRealFourierPlan<R>>>>,
    );
    Ok(Box::new(move |context, inputs| {
        if cardinality == 0 {
            if operation.inverse {
                return crate::preparation::produce_values(
                    context,
                    output.storage,
                    &output.axes,
                    |_| R::parse_literal("0").map_err(failure),
                );
            }
            return crate::preparation::produce_values(
                context,
                output.storage,
                &output.axes,
                |_| {
                    Ok(ComplexValue::new(
                        R::parse_literal("0").map_err(failure)?,
                        R::parse_literal("0").map_err(failure)?,
                    ))
                },
            );
        }
        let plan_bytes = planning_memory_bytes::<R>(operation.length).map_err(failure)?;
        let plan = {
            let mut cached = cached_plan
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cached.is_none() {
                *cached = Some(std::sync::Arc::new(crate::preparation::host_allocation(
                    context,
                    plan_bytes,
                    || NativeRealFourierPlan::<R>::new(operation.length).map_err(failure),
                )?));
            }
            std::sync::Arc::clone(cached.as_ref().expect("initialized Fourier plan"))
        };
        let plan = context.host(&plan)?;
        let scratch = if operation.inverse {
            plan.inverse_scratch_length()
        } else {
            plan.forward_scratch_length()
        };
        let work_bytes = operation
            .length
            .checked_mul(size_of::<R>())
            .and_then(|bytes| {
                plan.spectrum_length()
                    .checked_add(scratch)
                    .and_then(|entries| entries.checked_mul(size_of::<ComplexValue<R>>()))
                    .and_then(|work| bytes.checked_add(work))
            })
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "Fourier workspace admission overflows",
                ))
            })?;
        let _scratch = crate::preparation::host_allocation(context, work_bytes, || Ok(()))?;
        let mut real = plan.zeroed_signal();
        let mut spectrum = plan.zeroed_spectrum();
        let mut scratch = vec![
            ComplexValue::new(
                R::parse_literal("0").map_err(failure)?,
                R::parse_literal("0").map_err(failure)?
            );
            scratch
        ];
        if operation.inverse {
            let input = inputs[0].storage.read::<ComplexValue<R>>(context)?;
            let cardinality = crate::domain::validate_axes(&output.axes).map_err(failure)?;
            let pending_bytes = cardinality.checked_mul(size_of::<R>()).ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "Fourier output workspace overflows",
                ))
            })?;
            let _pending = crate::preparation::host_allocation(context, pending_bytes, || Ok(()))?;
            let mut pending = vec![R::parse_literal("0").map_err(failure)?; cardinality];
            for batch in 0..outer {
                for lane in 0..inner {
                    if inner == 1
                        && let Some(input) = input.contiguous()
                    {
                        spectrum.copy_from_slice(
                            &input[batch * plan.spectrum_length()
                                ..(batch + 1) * plan.spectrum_length()],
                        );
                    } else {
                        for (frequency, value) in spectrum.iter_mut().enumerate() {
                            *value = input
                                .get((batch * plan.spectrum_length() + frequency) * inner + lane);
                        }
                    }
                    plan.complex_to_real_workspace(&mut spectrum, &mut real, &mut scratch)
                        .inverse_discrete_fourier_transform(operation.normalization)
                        .map_err(failure)?;
                    for (sample, &value) in real.iter().enumerate() {
                        pending[(batch * operation.length + sample) * inner + lane] = value;
                    }
                }
            }
            publish(context, &output, &pending)
        } else {
            let input = inputs[0].storage.read::<R>(context)?;
            let cardinality = crate::domain::validate_axes(&output.axes).map_err(failure)?;
            let pending_bytes = cardinality
                .checked_mul(size_of::<ComplexValue<R>>())
                .ok_or_else(|| {
                    failure(Error::new(
                        ErrorKind::Overflow,
                        "Fourier output workspace overflows",
                    ))
                })?;
            let _pending = crate::preparation::host_allocation(context, pending_bytes, || Ok(()))?;
            let mut pending = vec![
                ComplexValue::new(
                    R::parse_literal("0").map_err(failure)?,
                    R::parse_literal("0").map_err(failure)?
                );
                cardinality
            ];
            for batch in 0..outer {
                for lane in 0..inner {
                    if inner == 1
                        && let Some(input) = input.contiguous()
                    {
                        real.copy_from_slice(
                            &input[batch * operation.length..(batch + 1) * operation.length],
                        );
                    } else {
                        for (sample, value) in real.iter_mut().enumerate() {
                            *value = input.get((batch * operation.length + sample) * inner + lane);
                        }
                    }
                    plan.real_to_complex_workspace(&mut real, &mut spectrum, &mut scratch)
                        .discrete_fourier_transform(operation.normalization)
                        .map_err(failure)?;
                    for (frequency, &value) in spectrum.iter().enumerate() {
                        pending[(batch * output.axes[operation.axis].len() + frequency) * inner
                            + lane] = value;
                    }
                    if output.axes[operation.axis].len() == operation.length {
                        for (frequency, &value) in spectrum.iter().enumerate().skip(1) {
                            if frequency * 2 != operation.length {
                                pending[(batch * operation.length + operation.length
                                    - frequency)
                                    * inner
                                    + lane] = value.conjugation().map_err(failure)?;
                            }
                        }
                    }
                }
            }
            publish(context, &output, &pending)
        }
    }))
}
