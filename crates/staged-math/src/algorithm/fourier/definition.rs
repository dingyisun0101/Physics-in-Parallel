//! Axis-aware deferred and ready transform grammar shares one checked CPU primitive.
use super::{FourierNormalization, FourierReal, NativeRealFourierPlan};
use crate::{
    CodomainDestination, Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, Complex, Domain, Real},
    object::{BindingRelation, ObjectDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelElement, kernel_failure as failure, value::ObjectMetadata,
    },
    scalar::ComplexValue,
    tensor::{Tensor, TensorState, TensorUpdate},
};

#[derive(Clone, Debug)]
struct FourierPrimitive {
    axis: usize,
    length: usize,
    inverse: bool,
    normalization: FourierNormalization,
}
fn axes(
    source: &[Axis],
    name: impl Into<crate::domain::AxisSelector>,
    result: Axis,
    inverse: bool,
) -> Result<(Vec<Axis>, FourierPrimitive)> {
    let axis = name.into().resolve(source)?;
    let length = if inverse {
        result.len()
    } else {
        source[axis].len()
    };
    if length == 0
        || if inverse {
            source[axis].len() != length / 2 + 1
        } else {
            result.len() != length / 2 + 1
        }
    {
        return Err(Error::new(
            ErrorKind::Indices,
            "real Fourier transform requires positive signal length N and half-spectrum length floor(N/2)+1",
        ));
    }
    let mut output = source.to_vec();
    output[axis] = result;
    crate::domain::validate_axes(&output)?;
    Ok((
        output,
        FourierPrimitive {
            axis,
            length,
            inverse,
            normalization: FourierNormalization::Unnormalized,
        },
    ))
}
fn definition<D: Domain, E: Domain>(
    source: &Tensor<D>,
    axis: impl Into<crate::domain::AxisSelector>,
    result: Axis,
    inverse: bool,
    normalization: FourierNormalization,
) -> Result<Tensor<E>> {
    let (axes, mut operation) = axes(source.axes(), axis, result, inverse)?;
    operation.normalization = normalization;
    Ok(Tensor::from_definition(ObjectDefinition::primitive(
        axes.into(),
        vec![CapturedObject::new(source.definition.clone())],
        operation,
    )?))
}
fn ready<D: Domain, E: Domain>(
    source: &TensorState<D>,
    axis: impl Into<crate::domain::AxisSelector>,
    result: Axis,
    inverse: bool,
    normalization: FourierNormalization,
) -> Result<TensorState<E>> {
    let (axes, mut operation) = axes(source.axes(), axis, result, inverse)?;
    operation.normalization = normalization;
    let representation = match (source.representation_name(), inverse) {
        ("f32", false) => std::any::type_name::<ComplexValue<f32>>(),
        ("f64", false) => std::any::type_name::<ComplexValue<f64>>(),
        (name, true) if name == std::any::type_name::<ComplexValue<f32>>() => "f32",
        (name, true) if name == std::any::type_name::<ComplexValue<f64>>() => "f64",
        _ => {
            return Err(Error::new(
                ErrorKind::Representation,
                "Fourier operation requires Real input or Complex half-spectrum with a registered component precision",
            ));
        }
    };
    source.derived(axes, representation, operation)
}
impl ResultWriter<&Tensor<Real>, CodomainDestination<NewObject, Complex>> {
    /// Defines a real half-spectrum along one named axis; sample order follows its declared indices.
    /// The replacement frequency axis has floor(N/2)+1 entries. No type is chosen or data filled.
    pub fn discrete_fourier_transform(
        self,
        axis: impl Into<crate::domain::AxisSelector>,
        frequency_axis: Axis,
        normalization: FourierNormalization,
    ) -> Result<Tensor<Complex>> {
        definition(self.source, axis, frequency_axis, false, normalization)
    }
}
impl ResultWriter<&Tensor<Complex>, CodomainDestination<NewObject, Real>> {
    /// Defines a real inverse; the explicit sample axis resolves odd/even signal-length ambiguity.
    /// Zero-frequency and even-N Nyquist entries must have exactly zero imaginary components.
    pub fn inverse_discrete_fourier_transform(
        self,
        axis: impl Into<crate::domain::AxisSelector>,
        sample_axis: Axis,
        normalization: FourierNormalization,
    ) -> Result<Tensor<Real>> {
        definition(self.source, axis, sample_axis, true, normalization)
    }
}
impl ResultWriter<&TensorState<Real>, CodomainDestination<NewObject, Complex>> {
    /// Computes a native-precision real half-spectrum while preserving the borrowed source.
    pub fn discrete_fourier_transform(
        self,
        axis: impl Into<crate::domain::AxisSelector>,
        frequency_axis: Axis,
        normalization: FourierNormalization,
    ) -> Result<TensorState<Complex>> {
        ready(self.source, axis, frequency_axis, false, normalization)
    }
}
impl ResultWriter<&TensorState<Complex>, CodomainDestination<NewObject, Real>> {
    /// Computes a checked real inverse into an independent owner in the existing component precision.
    pub fn inverse_discrete_fourier_transform(
        self,
        axis: impl Into<crate::domain::AxisSelector>,
        sample_axis: Axis,
        normalization: FourierNormalization,
    ) -> Result<TensorState<Real>> {
        ready(self.source, axis, sample_axis, true, normalization)
    }
}
macro_rules! destination {
    ($source:ident,$target:ident,$method:ident,$inverse:expr) => {
        impl ResultWriter<&Tensor<$source>, &mut Tensor<$target>> {
            /// Defines a transactional retained Fourier assignment into the supplied mathematical domain.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<TensorUpdate<$target>> {
                TensorUpdate::from_assignment(
                    self.destination,
                    definition(self.source, axis, result_axis, $inverse, normalization)?,
                )
            }
        }
        impl ResultWriter<&TensorState<$source>, &mut TensorState<$target>> {
            /// Computes and checks the complete Fourier result before publishing to the supplied binding.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<()> {
                let result = ready(self.source, axis, result_axis, $inverse, normalization)?;
                self.destination.assign_result(&result)
            }
        }
    };
}
destination!(Real, Complex, discrete_fourier_transform, false);
destination!(Complex, Real, inverse_discrete_fourier_transform, true);
impl Primitive for FourierPrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        if self.inverse {
            crate::domain::DomainKind::Real
        } else {
            crate::domain::DomainKind::Complex
        }
        .admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        if self.inverse {
            crate::domain::DomainKind::Complex
        } else {
            crate::domain::DomainKind::Real
        }
        .admissible()
    }
    fn name(&self) -> &'static str {
        if self.inverse {
            "inverse discrete real Fourier transform"
        } else {
            "discrete real Fourier transform"
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::ComponentWidths
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 1 {
            return Err(Error::new(
                ErrorKind::Indices,
                "Fourier transform requires one source",
            ));
        }
        let input = &inputs[0];
        let double = input.representation == "f64"
            || input.representation == std::any::type_name::<ComplexValue<f64>>();
        let expected = match (double, self.inverse) {
            (false, false) => std::any::type_name::<ComplexValue<f32>>(),
            (true, false) => std::any::type_name::<ComplexValue<f64>>(),
            (false, true) => "f32",
            (true, true) => "f64",
        };
        if expected != output.representation {
            return Err(Error::new(
                ErrorKind::Representation,
                "Fourier source and result component precisions differ; convert explicitly",
            ));
        }
        if double {
            kernel::<f64>(self, output, input)
        } else {
            kernel::<f32>(self, output, input)
        }
    }
}
fn kernel<R: FourierReal + KernelElement>(
    operation: &FourierPrimitive,
    output: &ObjectMetadata,
    input: &ObjectMetadata,
) -> Result<PreparedPrimitive>
where
    ComplexValue<R>: KernelElement,
{
    let inner = input.axes[operation.axis + 1..]
        .iter()
        .try_fold(1usize, |total, axis| total.checked_mul(axis.len()))
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "Fourier batch stride overflows"))?;
    let outer = input.axes[..operation.axis]
        .iter()
        .try_fold(1usize, |total, axis| total.checked_mul(axis.len()))
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "Fourier outer cardinality overflows"))?;
    let operation = operation.clone();
    let output = output.clone();
    // A prepared operation shares immutable twiddles, never mutable signals or scratch.
    // The cache is empty during preparation and belongs to that plan's execution context.
    let cached_plan = std::sync::Mutex::new(
        None::<std::sync::Arc<staged_compute::HostAllocation<NativeRealFourierPlan<R>>>>,
    );
    Ok(Box::new(move |context, inputs| {
        // Conservative retained-plan allowance also covers planner temporaries and twiddle caches.
        let plan_bytes = operation
            .length
            .checked_mul(size_of::<ComplexValue<R>>())
            .and_then(|bytes| bytes.checked_mul(128))
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "Fourier plan admission overflows",
                ))
            })?;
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
                    for (frequency, value) in spectrum.iter_mut().enumerate() {
                        *value =
                            input.get((batch * plan.spectrum_length() + frequency) * inner + lane);
                    }
                    plan.complex_to_real_workspace(&mut spectrum, &mut real, &mut scratch)
                        .inverse_discrete_fourier_transform(operation.normalization)
                        .map_err(failure)?;
                    for (sample, &value) in real.iter().enumerate() {
                        pending[(batch * operation.length + sample) * inner + lane] = value;
                    }
                }
            }
            crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
                Ok(pending[ordinal])
            })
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
                    for (sample, value) in real.iter_mut().enumerate() {
                        *value = input.get((batch * operation.length + sample) * inner + lane);
                    }
                    plan.real_to_complex_workspace(&mut real, &mut spectrum, &mut scratch)
                        .discrete_fourier_transform(operation.normalization)
                        .map_err(failure)?;
                    for (frequency, &value) in spectrum.iter().enumerate() {
                        pending[(batch * plan.spectrum_length() + frequency) * inner + lane] =
                            value;
                    }
                }
            }
            crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
                Ok(pending[ordinal])
            })
        }
    }))
}

// A real/complex domain change cannot update the receiver's fixed domain in place.
macro_rules! consuming {
    ($kind:ident,$source:ident,$target:ident,$method:ident,$function:ident,$inverse:expr) => {
        impl ResultWriter<$kind<$source>, CodomainDestination<NewObject, $target>> {
            /// Consumes on success; invalid axes, precision or numerical values return the original owner.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> std::result::Result<$kind<$target>, Box<crate::OperationFailure<$kind<$source>>>>
            {
                $function(&self.source, axis, result_axis, $inverse, normalization)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
consuming!(
    Tensor,
    Real,
    Complex,
    discrete_fourier_transform,
    definition,
    false
);
consuming!(
    Tensor,
    Complex,
    Real,
    inverse_discrete_fourier_transform,
    definition,
    true
);
consuming!(
    TensorState,
    Real,
    Complex,
    discrete_fourier_transform,
    ready,
    false
);
consuming!(
    TensorState,
    Complex,
    Real,
    inverse_discrete_fourier_transform,
    ready,
    true
);
