//! Tensor Fourier grammar and checked mathematical descriptors.
use super::*;

/// Transform meaning and finite-domain shape constraints, fixed before numerical filling.
#[derive(Clone, Debug)]
pub(super) struct FourierPrimitive {
    /// Selected mathematical argument.
    pub(super) axis: usize,
    /// Positive full-signal cardinality in either direction.
    pub(super) length: usize,
    /// Positive-exponent transform when true.
    pub(super) inverse: bool,
    /// Explicit native-precision scaling convention.
    pub(super) normalization: FourierNormalization,
    /// Shape and explicit effect requests determine the admissible input fields.
    pub(super) source_domains: DomainSet,
    /// A supplied inverse destination may still be polymorphic before preparation.
    pub(super) result_domains: DomainSet,
}
fn axes(
    source: &[Axis],
    name: impl Into<crate::domain::AxisSelector>,
    result: Axis,
    inverse: bool,
    requested_domain: DomainSet,
    complex_source_only: bool,
) -> Result<(Vec<Axis>, FourierPrimitive)> {
    let axis = name.into().resolve(source)?;
    let length = if inverse {
        result.len()
    } else {
        source[axis].len()
    };
    if length == 0 {
        return Err(Error::new(
            ErrorKind::Indices,
            "Fourier signal length must be positive",
        ));
    }
    let (source_domains, result_domains) = if inverse {
        let full = source[axis].len() == length;
        let half = source[axis].len() == length / 2 + 1;
        let shaped = match (full, half) {
            (true, true) => DomainSet::FIELD,
            (true, false) => DomainKind::Complex.admissible(),
            (false, true) => DomainKind::Real.admissible(),
            (false, false) => {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "inverse Fourier input requires N full complex frequencies or floor(N/2)+1 real-signal frequencies",
                ));
            }
        };
        let domains = requested_domain.intersection(shaped).map_err(|_| Error::new(ErrorKind::Indices,
            "inverse Fourier axis lengths are incompatible with the requested Real or Complex result"))?;
        (DomainKind::Complex.admissible(), domains)
    } else {
        let full = result.len() == length;
        let half = result.len() == length / 2 + 1;
        if (!full && !half) || (complex_source_only && !full) {
            return Err(Error::new(
                ErrorKind::Indices,
                "Fourier output requires N full frequencies; Real input also supports floor(N/2)+1 independent frequencies",
            ));
        }
        let input = if complex_source_only {
            DomainKind::Complex.admissible()
        } else if full {
            DomainSet::FIELD
        } else {
            DomainKind::Real.admissible()
        };
        (input, DomainKind::Complex.admissible())
    };
    let mut output = source.to_vec();
    output[axis] = result;
    crate::domain::validate_axes(&output)?;
    Ok((
        output,
        FourierPrimitive {
            axis,
            length,
            inverse,
            source_domains,
            result_domains,
            normalization: FourierNormalization::Unnormalized,
        },
    ))
}
pub(super) fn definition(
    source: &Tensor,
    axis: impl Into<crate::domain::AxisSelector>,
    result: Axis,
    inverse: bool,
    normalization: FourierNormalization,
    target: DomainSet,
    complex_source_only: bool,
) -> Result<Tensor> {
    let (axes, mut operation) = axes(
        source.axes(),
        axis,
        result,
        inverse,
        target,
        complex_source_only,
    )?;
    operation.normalization = normalization;
    Ok(Tensor::from_definition(InferredDefinition::primitive(
        axes.into(),
        vec![CapturedObject::new(source.definition.clone())],
        operation,
    )?))
}
pub(super) fn ready(
    source: &TensorState,
    axis: impl Into<crate::domain::AxisSelector>,
    result: Axis,
    inverse: bool,
    normalization: FourierNormalization,
    target: DomainSet,
    complex_source_only: bool,
) -> Result<TensorState> {
    let (axes, mut operation) = axes(
        source.axes(),
        axis,
        result,
        inverse,
        target,
        complex_source_only,
    )?;
    operation.normalization = normalization;
    let domain = operation.result_domains.singleton().ok_or_else(|| {
        Error::new(
            ErrorKind::Domain,
            "a ready Fourier result requires an explicit Real or Complex destination",
        )
    })?;
    let source_domain = crate::preparation::representation_domain(source.representation_name())?;
    if !operation.source_domains.contains(source_domain) {
        return Err(Error::new(
            ErrorKind::Domain,
            "Fourier input has an incompatible mathematical domain",
        ));
    }
    let double = source.representation_name() == "f64"
        || source.representation_name() == std::any::type_name::<ComplexValue<f64>>();
    let representation = component_representation(domain, double)?;
    source.derived(axes, representation, operation)
}
/// Mathematical field constraints attached to one explicit result effect.
#[derive(Clone, Copy)]
pub(super) struct FourierDomains {
    /// Permitted result fields before destination facts are intersected.
    pub(super) allowed_results: DomainSet,
    /// An unchanged-domain request requires an already Complex source.
    pub(super) complex_source_only: bool,
}
/// Destination invariants are checked before allocating a transform or planning scratch.
pub(super) fn ready_for_destination(
    source: &TensorState,
    destination: &TensorState,
    axis: impl Into<crate::domain::AxisSelector>,
    result_axis: Axis,
    inverse: bool,
    normalization: FourierNormalization,
    domains: FourierDomains,
) -> Result<TensorState> {
    let target = crate::preparation::representation_domain(destination.representation_name())?;
    domains.allowed_results.intersection(target.admissible())?;
    let double = source.representation_name() == "f64"
        || source.representation_name() == std::any::type_name::<ComplexValue<f64>>();
    if component_representation(target, double)? != destination.representation_name() {
        return Err(Error::new(
            ErrorKind::Representation,
            "Fourier source and destination component precisions differ; convert explicitly",
        ));
    }
    let axis = axis.into();
    let (result_axes, _) = axes(
        source.axes(),
        axis.clone(),
        result_axis.clone(),
        inverse,
        target.admissible(),
        domains.complex_source_only,
    )?;
    crate::domain::compatible_axes(destination.axes(), &result_axes)?;
    ready(
        source,
        axis,
        result_axis,
        inverse,
        normalization,
        target.admissible(),
        domains.complex_source_only,
    )
}
fn component_representation(domain: DomainKind, double: bool) -> Result<&'static str> {
    match (domain, double) {
        (DomainKind::Real, false) => Ok("f32"),
        (DomainKind::Real, true) => Ok("f64"),
        (DomainKind::Complex, false) => Ok(std::any::type_name::<ComplexValue<f32>>()),
        (DomainKind::Complex, true) => Ok(std::any::type_name::<ComplexValue<f64>>()),
        _ => Err(Error::new(
            ErrorKind::Domain,
            "Fourier results require Real or Complex",
        )),
    }
}

/// All borrowed and consuming destinations share the same mathematical descriptor.
macro_rules! transform {
    ($destination:ty, $target:expr, $complex_only:expr, $method:ident, $inverse:expr, $description:literal) => {
        impl ResultWriter<&Tensor, $destination> {
            #[doc=$description]
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<Tensor> {
                definition(
                    self.source,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $target,
                    $complex_only,
                )
            }
        }
        impl ResultWriter<&TensorState, $destination> {
            #[doc=$description]
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<TensorState> {
                ready(
                    self.source,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $target,
                    $complex_only,
                )
            }
        }
        impl ResultWriter<Tensor, $destination> {
            /// Consumes on success; descriptor failures return the unchanged source definition.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> std::result::Result<Tensor, Box<crate::OperationFailure<Tensor>>> {
                definition(
                    &self.source,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $target,
                    $complex_only,
                )
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<TensorState, $destination> {
            /// Consumes on success; numerical and metadata failures return the unchanged owner.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> std::result::Result<TensorState, Box<crate::OperationFailure<TensorState>>> {
                ready(
                    &self.source,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $target,
                    $complex_only,
                )
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
transform!(CodomainDestination<NewObject, Complex>, DomainKind::Complex.admissible(), false,
    discrete_fourier_transform, false,
    "Computes a complex spectrum with explicit normalization: N full frequencies, or floor(N/2)+1 for Real input.");
transform!(CodomainDestination<NewObject, Real>, DomainKind::Real.admissible(), true,
    inverse_discrete_fourier_transform, true,
    "Computes a Real inverse from a Hermitian half-spectrum; the sample axis specifies the full length.");
transform!(CodomainDestination<NewObject, Complex>, DomainKind::Complex.admissible(), true,
    inverse_discrete_fourier_transform, true,
    "Computes a full Complex inverse with explicit normalization and equal source/result cardinality.");
transform!(
    NewObject,
    DomainKind::Complex.admissible(),
    true,
    discrete_fourier_transform,
    false,
    "Computes a full unchanged-domain Complex Fourier transform into an independent owner."
);
transform!(
    NewObject,
    DomainKind::Complex.admissible(),
    true,
    inverse_discrete_fourier_transform,
    true,
    "Computes a full unchanged-domain Complex inverse into an independent owner."
);

/// Existing destinations fix the result domain; all writes remain transactional.
macro_rules! supplied {
    ($method:ident,$inverse:expr,$domains:expr) => {
        impl ResultWriter<&Tensor, &mut Tensor> {
            /// Defines a Fourier assignment into the supplied object's fixed indices and domain.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<TensorUpdate> {
                TensorUpdate::from_assignment(
                    self.destination,
                    definition(
                        self.source,
                        axis,
                        result_axis,
                        $inverse,
                        normalization,
                        $domains,
                        false,
                    )?,
                )
            }
        }
        impl ResultWriter<&TensorState, &mut TensorState> {
            /// Computes before publishing to the fixed destination; failures preserve its values.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<()> {
                let result = ready_for_destination(
                    self.source,
                    self.destination,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    FourierDomains {
                        allowed_results: $domains,
                        complex_source_only: false,
                    },
                )?;
                self.destination.assign_result(&result)
            }
        }
        impl ResultWriter<&mut Tensor, ThisObject> {
            /// Defines an unchanged-domain Complex transform when the fixed index signature fits.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<TensorUpdate> {
                let result = definition(
                    self.source,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    DomainKind::Complex.admissible(),
                    true,
                )?;
                TensorUpdate::from_assignment(self.source, result)
            }
        }
        impl ResultWriter<&mut TensorState, ThisObject> {
            /// Computes a full Complex transform before modifying this fixed-binding owner.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<()> {
                let result = ready_for_destination(
                    self.source,
                    self.source,
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    FourierDomains {
                        allowed_results: DomainKind::Complex.admissible(),
                        complex_source_only: true,
                    },
                )?;
                self.source.assign_result(&result)
            }
        }
    };
}
supplied!(
    discrete_fourier_transform,
    false,
    DomainKind::Complex.admissible()
);
supplied!(inverse_discrete_fourier_transform, true, DomainSet::FIELD);

impl Primitive for FourierPrimitive {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::super::cuda::prepare(
            output,
            inputs,
            self.axis,
            self.length,
            self.inverse,
            self.normalization,
        )
    }

    fn result_domains(&self) -> DomainSet {
        self.result_domains
    }
    fn operand_domains(&self, _: usize) -> DomainSet {
        self.source_domains
    }
    fn name(&self) -> &'static str {
        if self.inverse {
            "inverse discrete Fourier transform"
        } else {
            "discrete Fourier transform"
        }
    }
    fn binding(&self) -> BindingRelation {
        if self.inverse && self.result_domains == DomainSet::FIELD {
            BindingRelation::ComponentWidthsPreferResult(DomainKind::Complex)
        } else {
            BindingRelation::ComponentWidths
        }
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
        let source_domain = crate::preparation::representation_domain(input.representation)?;
        let result_domain = crate::preparation::representation_domain(output.representation)?;
        let double = input.representation == "f64"
            || input.representation == std::any::type_name::<ComplexValue<f64>>();
        if component_representation(result_domain, double)? != output.representation {
            return Err(Error::new(
                ErrorKind::Representation,
                "Fourier source and result component precisions differ; convert explicitly",
            ));
        }
        if source_domain == DomainKind::Complex && result_domain == DomainKind::Complex {
            if double {
                complex::kernel::<f64>(self, output, input)
            } else {
                complex::kernel::<f32>(self, output, input)
            }
        } else if double {
            kernel::<f64>(self, output, input)
        } else {
            kernel::<f32>(self, output, input)
        }
    }
}
