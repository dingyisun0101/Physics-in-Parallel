//! Component-preserving real and complex magnitudes with scaled norm accumulation.
use super::arithmetic::Arithmetic;
use super::{element::Element, general::failure, value::ObjectMetadata};
#[cfg(feature = "tensor")]
use crate::scalar::Representation;
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::ComplexValue,
};
/// Real arithmetic needed by a stable scaled Euclidean norm.
pub(super) trait Component: Element + PartialOrd {
    fn zero() -> Self;
    fn one() -> Self;
    fn sqrt(self) -> Self;
    fn unchecked_ratio(self, right: Self) -> Self;
    /// Scaled operands are bounded by one and the sum by logical cardinality.
    fn bounded_product(self, right: Self) -> Self;
    fn is_normal(self) -> bool;
}
macro_rules! components{($($r:ty),*)=>{$(impl Component for $r{
    fn zero()->Self{0.0}fn one()->Self{1.0}fn sqrt(self)->Self{self.sqrt()}fn unchecked_ratio(self,right:Self)->Self{self/right}fn bounded_product(self,right:Self)->Self{self*right}fn is_normal(self)->bool{self.is_normal()}
})*};}
components!(f32, f64);
/// The codomain is the source's real component, never an intermediate f64.
pub(super) trait Metric: Element {
    type Real: Component;
    fn magnitude(self) -> Result<Self::Real>;
    /// Positive terms cannot hide overflow. A normal final sum qualifies the
    /// ordinary ordered norm; exceptional scales retain the scaled algorithm.
    fn squared_candidate(self) -> Self::Real;
    fn safe_square_source(self) -> bool;
}
macro_rules! metrics{($($r:ty),*)=>{$(
    impl Metric for $r{type Real=$r;fn magnitude(self)->Result<$r>{Ok(self.abs())}fn squared_candidate(self)->$r{self*self}fn safe_square_source(self)->bool{let bits=self.abs().to_bits();(bits==0) | (bits>=<$r>::MIN_POSITIVE.sqrt().to_bits())}}
    impl Metric for ComplexValue<$r>{type Real=$r;fn magnitude(self)->Result<$r>{crate::scalar::validated_magnitude(self)}fn squared_candidate(self)->$r{self.re*self.re+self.im*self.im}fn safe_square_source(self)->bool{let lower=<$r>::MIN_POSITIVE.sqrt().to_bits();let re=self.re.abs().to_bits();let im=self.im.abs().to_bits();((re==0)|(re>=lower)) & ((im==0)|(im>=lower))}}
)*};}
metrics!(f32, f64);
/// Visits actual entries for reductions where implicit positive zeros are
/// neutral, retaining their original order and reflected-entry multiplicity.
fn visit_metric_entries<R: Element>(
    source: &super::runtime::ReadValues<'_, R>,
    mut visit: impl FnMut(R) -> staged_compute::Result<()>,
) -> staged_compute::Result<()> {
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    if let Some((_, entries)) = source.canonical_full() {
        for value in entries {
            visit(*value)?;
        }
        return Ok(());
    }
    #[cfg(feature = "sparse")]
    if let Some(entries) = source.sparse_full() {
        for (_, value) in entries {
            visit(*value)?;
        }
        return Ok(());
    }
    if let Some(entries) = source.contiguous() {
        for value in entries {
            visit(*value)?;
        }
    } else {
        for value in source.iter() {
            visit(value)?;
        }
    }
    Ok(())
}

/// Balanced positive accumulation uses blocks of at most 256 entries and eight
/// independent lanes per block. A logarithmic merge bounds rounding growth for
/// long f32 vectors; ordered summation and inner products are unchanged.
#[inline(never)]
pub(super) fn squared_slice<R: Metric>(entries: &[R]) -> R::Real {
    if entries.len() > 256 {
        let middle = (entries.len() / 2 / 8) * 8;
        return squared_slice(&entries[..middle])
            .native_addition(squared_slice(&entries[middle..]));
    }
    let mut sums = [R::Real::zero(); 8];
    let mut chunks = entries.chunks_exact(8);
    for chunk in &mut chunks {
        for lane in 0..8 {
            sums[lane] = sums[lane].native_addition(chunk[lane].squared_candidate());
        }
    }
    let a = sums[0]
        .native_addition(sums[1])
        .native_addition(sums[2].native_addition(sums[3]));
    let b = sums[4]
        .native_addition(sums[5])
        .native_addition(sums[6].native_addition(sums[7]));
    chunks
        .remainder()
        .iter()
        .fold(a.native_addition(b), |sum, value| {
            sum.native_addition(value.squared_candidate())
        })
}
/// Ordinary scales use a balanced same-precision sum. Nonfinite/subnormal/zero
/// sums or individually underflowing squares defer to robust scaling.
fn direct_squared_norm<R: Metric>(
    source: &super::runtime::ReadValues<'_, R>,
) -> staged_compute::Result<Option<R::Real>> {
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    if let Some((_, entries)) = source.canonical_full() {
        let squared = squared_slice(entries);
        return Ok((squared.is_normal()
            && entries
                .iter()
                .fold(true, |safe, value| safe & value.safe_square_source()))
        .then_some(squared));
    }
    if let Some(entries) = source.contiguous() {
        let squared = squared_slice(entries);
        return Ok((squared.is_normal()
            && entries
                .iter()
                .fold(true, |safe, value| safe & value.safe_square_source()))
        .then_some(squared));
    }
    let mut squared = R::Real::zero();
    let mut safe = true;
    visit_metric_entries(source, |value| {
        squared = squared.native_addition(value.squared_candidate());
        safe &= value.safe_square_source();
        Ok(())
    })?;
    Ok((safe && squared.is_normal()).then_some(squared))
}

/// Entrywise magnitude or a full real-valued metric reduction.
#[derive(Debug)]
pub(crate) struct MetricPrimitive {
    pub(crate) reduction: bool,
    pub(crate) squared: bool,
    pub(crate) maximum: bool,
}
impl Primitive for MetricPrimitive {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<super::PreparedCudaPrimitive>> {
        super::cuda::metric::metric(output, inputs, self.reduction, self.squared, self.maximum)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Real.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn storage(&self) -> crate::object::StorageRule {
        if self.reduction {
            crate::object::StorageRule::Fixed(crate::object::Storage::Dense)
        } else {
            crate::object::StorageRule::Input(0)
        }
    }
    fn name(&self) -> &'static str {
        "real-valued magnitude"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::FieldOperandComponentWidth(0)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if self.maximum && crate::domain::validate_axes(&inputs[0].axes)? == 0 {
            return Err(Error::new(
                ErrorKind::Domain,
                "maximum absolute magnitude is undefined for an empty object",
            ));
        }
        macro_rules! select{($($r:ty),*)=>{$(if inputs[0].representation==std::any::type_name::<$r>(){return metric::<$r>(output,self);})*};}
        select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
        let operation = MetricPrimitive {
            reduction: self.reduction,
            squared: self.squared,
            maximum: self.maximum,
        };
        converted_integer_metric(output, &inputs[0], move |temporary| {
            if temporary.representation == "f64" {
                metric::<f64>(output, &operation)
            } else {
                metric::<f32>(output, &operation)
            }
        })
    }
}
fn metric<R: Metric>(
    output: &ObjectMetadata,
    operation: &MetricPrimitive,
) -> Result<PreparedPrimitive> {
    if output.representation != std::any::type_name::<R::Real>() {
        return Err(Error::new(
            ErrorKind::Representation,
            "magnitude must preserve the source component width",
        ));
    }
    let axes = output.axes.clone();
    let storage = output.storage;
    let reduction = operation.reduction;
    let squared = operation.squared;
    let maximum = operation.maximum;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        let direct = if reduction && !maximum {
            direct_squared_norm(&source)?
        } else {
            None
        };
        produce_native!(R::Real, context, storage, &axes, |values| {
            if let Some(sum) = direct {
                values.push_checked(if squared { sum } else { sum.sqrt() })?;
                return Ok(());
            }
            if !reduction {
                for value in source.iter() {
                    let magnitude = value.magnitude().map_err(failure)?;
                    values.push_checked(if squared {
                        magnitude.multiplication(magnitude).map_err(failure)?
                    } else {
                        magnitude
                    })?;
                }
            } else {
                let mut scale = R::Real::zero();
                let mut accumulator = super::scaled_norm::ScaledNorm::new();
                visit_metric_entries(&source, |value| {
                    let magnitude = value.magnitude().map_err(failure)?;
                    if maximum {
                        if magnitude > scale {
                            scale = magnitude;
                        }
                    } else {
                        accumulator.push(magnitude).map_err(failure)?;
                    }
                    Ok(())
                })?;
                let result = if maximum {
                    scale
                } else {
                    let norm = accumulator.finish().map_err(failure)?;
                    if squared {
                        norm.multiplication(norm).map_err(failure)?
                    } else {
                        norm
                    }
                };
                values.push_checked(result)?;
            }
            Ok(())
        })
    }))
}

/// Composes the existing explicit Integer inclusion and typed metric controllers.
/// Conversion is selected once, with one homogeneous temporary under compute admission.
fn converted_integer_metric(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
    lower_metric: impl FnOnce(&ObjectMetadata) -> Result<PreparedPrimitive>,
) -> Result<PreparedPrimitive> {
    if super::resolve::representation_domain(input.representation)?
        != crate::domain::DomainKind::Integer
    {
        return Err(Error::new(
            ErrorKind::Domain,
            "real-valued metrics require a numeric source",
        ));
    }
    let mut temporary = input.clone();
    temporary.representation = output.representation;
    temporary.integer_bounds = None;
    let conversion = match output.representation {
        "f32" => super::operations::cast::<f32>(&temporary, input, false)?,
        "f64" => super::operations::cast::<f64>(&temporary, input, false)?,
        _ => {
            return Err(Error::new(
                ErrorKind::Domain,
                "a real-valued metric requires a Real destination",
            ));
        }
    };
    let metric = lower_metric(&temporary)?;
    Ok(Box::new(move |context, inputs| {
        let converted = super::value::ResidentValue {
            metadata: temporary.clone(),
            storage: conversion(context, inputs)?,
        };
        metric(context, &[&converted])
    }))
}

/// One selected component axis partitions a tensor into independent vectors.
#[cfg(feature = "tensor")]
#[derive(Debug)]
pub(crate) struct AxisMetric {
    pub(crate) axis: usize,
    pub(crate) squared: bool,
}
#[cfg(feature = "tensor")]
impl Primitive for AxisMetric {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<super::PreparedCudaPrimitive>> {
        super::cuda::metric::axis_metric(output, inputs, self.axis, self.squared)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Real.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "per-axis Euclidean norms"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::FieldOperandComponentWidth(0)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        macro_rules! select{($($r:ty),*)=>{$(if inputs[0].representation==std::any::type_name::<$r>(){return axis_metric::<$r>(output,&inputs[0],self.axis,self.squared);})*};}
        select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
        converted_integer_metric(output, &inputs[0], |temporary| {
            if temporary.representation == "f64" {
                axis_metric::<f64>(output, temporary, self.axis, self.squared)
            } else {
                axis_metric::<f32>(output, temporary, self.axis, self.squared)
            }
        })
    }
}
#[cfg(feature = "tensor")]
fn axis_metric<R: Metric>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
    axis: usize,
    squared: bool,
) -> Result<PreparedPrimitive> {
    if output.representation != std::any::type_name::<R::Real>() {
        return Err(Error::new(
            ErrorKind::Representation,
            "axis norms must preserve component precision",
        ));
    }
    let axes = output.axes.clone();
    let storage = output.storage;
    let vectors = crate::domain::validate_axes(&axes)?;
    let components = input.axes[axis].len();
    let stride = if vectors == 0 {
        0
    } else {
        crate::domain::validate_axes(&input.axes[axis + 1..])?
    };
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        #[cfg(feature = "cpu")]
        if stride == 1
            && storage == crate::object::Storage::Dense
            && let Some(values) = source.contiguous()
        {
            let qualified = source.normal_squares_qualified(R::safe_square_source);
            return super::dense_metric::norms(
                context, &axes, values, components, squared, qualified,
            );
        }
        produce_native!(R::Real, context, storage, &axes, |values| {
            for vector in 0..vectors {
                let base = vector / stride * (components * stride) + vector % stride;
                let mut accumulator = super::scaled_norm::ScaledNorm::new();
                for component in 0..components {
                    accumulator
                        .push(
                            source
                                .get(base + component * stride)
                                .magnitude()
                                .map_err(failure)?,
                        )
                        .map_err(failure)?;
                }
                let norm = accumulator.finish().map_err(failure)?;
                values.push_checked(if squared {
                    norm.multiplication(norm).map_err(failure)?
                } else {
                    norm
                })?;
            }
            Ok(())
        })
    }))
}
/// Same-domain normalization uses scaled components without requiring a representable full norm.
#[cfg(feature = "tensor")]
#[derive(Debug)]
pub(crate) struct Normalization(pub(crate) Option<usize>);
#[cfg(feature = "tensor")]
impl Primitive for Normalization {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<super::PreparedCudaPrimitive>> {
        super::cuda::metric::normalization(output, inputs, self.0)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "Euclidean normalization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        macro_rules! select{($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return normalize::<$r>(output,self.0);})*};}
        select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
        Err(Error::new(
            ErrorKind::Domain,
            "normalization requires a field domain",
        ))
    }
}
#[cfg(feature = "tensor")]
pub(super) trait Normalizable: Metric {
    fn component_scale(self) -> Self::Real;
    fn divide_real(self, scale: Self::Real) -> Result<Self>;
    /// The full-vector normalization proves positive finite scales and bounded
    /// components before this infallible loop; callers validate the norm once.
    fn divide_bounded(self, scale: Self::Real) -> Self;
    fn multiply_bounded(self, scale: Self::Real) -> Self;
    /// A real native divisor permits the same SIMD division as pointwise real
    /// arithmetic. Complex component division retains the portable typed loop.
    fn native_real_divisor(_: Self::Real) -> Option<Self> {
        None
    }
}
#[cfg(feature = "tensor")]
macro_rules! normalizable{($($r:ty),*)=>{$(
    impl Normalizable for $r{fn native_real_divisor(value:$r)->Option<Self>{Some(value)}fn component_scale(self)->$r{self.abs()}fn divide_real(self,scale:$r)->Result<Self>{crate::scalar::validated_division(self,scale)}fn divide_bounded(self,scale:$r)->Self{self/scale}fn multiply_bounded(self,scale:$r)->Self{self*scale}}
    impl Normalizable for ComplexValue<$r>{fn component_scale(self)->$r{self.re.abs().max(self.im.abs())}fn divide_real(self,scale:$r)->Result<Self>{let result=Self::new(self.re/scale,self.im/scale);result.validate()?;Ok(result)}fn divide_bounded(self,scale:$r)->Self{Self::new(self.re/scale,self.im/scale)}fn multiply_bounded(self,scale:$r)->Self{Self::new(self.re*scale,self.im*scale)}}
)*};}
#[cfg(feature = "tensor")]
normalizable!(f32, f64);
#[cfg(feature = "tensor")]
fn normalize<R: Normalizable>(
    output: &ObjectMetadata,
    axis: Option<usize>,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let length = crate::domain::validate_axes(&axes)?;
    let components = axis.map_or(length, |axis| axes[axis].len());
    let vectors = if let Some(selected) = axis {
        let free_axes = axes
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != selected)
            .map(|(_, axis)| axis.clone())
            .collect::<Vec<_>>();
        crate::domain::validate_axes(&free_axes)?
    } else {
        1
    };
    let stride = if vectors == 0 {
        0
    } else if let Some(selected) = axis {
        crate::domain::validate_axes(&axes[selected + 1..])?
    } else {
        1
    };
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        #[cfg(feature = "cpu")]
        if axis.is_some()
            && stride == 1
            && storage == crate::object::Storage::Dense
            && let Some(source) = source.contiguous()
        {
            return super::dense_metric::normalize(context, &axes, source, components, vectors);
        }

        if axis.is_none() {
            if let Some(sum) = direct_squared_norm(&source)? {
                let norm = sum.sqrt();
                let exact_reciprocal = norm.exact_real_reciprocal();
                // Power-of-two reciprocal multiplication is exactly native
                // division. Other norms retain correctly rounded division.
                let normalize = |value: R| {
                    if let Some(reciprocal) = exact_reciprocal {
                        value.multiply_bounded(reciprocal)
                    } else {
                        value.divide_bounded(norm)
                    }
                };
                if storage == crate::object::Storage::Dense
                    && let Some(source) = source.contiguous()
                {
                    return super::runtime::ResidentStorage::native::<R>(
                        context,
                        &axes,
                        |values| {
                            if let Some(divisor) = R::native_real_divisor(norm) {
                                use crate::object::BinaryArithmetic as B;
                                let batch =
                                    if let Some(reciprocal) = divisor.exact_real_reciprocal() {
                                        R::real_binary_batch::<{ B::Multiplication as u8 }>(
                                            source,
                                            &[],
                                            Some(reciprocal),
                                            values,
                                            false,
                                        )
                                    } else {
                                        R::real_binary_batch::<{ B::Division as u8 }>(
                                            source,
                                            &[],
                                            Some(divisor),
                                            values,
                                            false,
                                        )
                                    };
                                if batch.is_some() {
                                    return Ok(());
                                }
                            }
                            if let Some(reciprocal) = exact_reciprocal {
                                values.extend(
                                    source
                                        .iter()
                                        .map(|value| value.multiply_bounded(reciprocal)),
                                );
                            } else {
                                values
                                    .extend(source.iter().map(|value| value.divide_bounded(norm)));
                            }
                            Ok(())
                        },
                    );
                }
                #[cfg(feature = "cpu")]
                if let Some((support, entries)) = source.canonical_full()
                    && let Some(result) = super::packed::map_canonical(
                        context,
                        storage,
                        &axes,
                        support,
                        entries,
                        |_, value| Ok(normalize(value)),
                    )
                {
                    return result;
                }
                #[cfg(feature = "sparse")]
                if storage == crate::object::Storage::Sparse
                    && let Some(entries) = source.sparse_full()
                {
                    return super::sparse::produce::<R>(context, &axes, |values| {
                        use super::output::OutputEntries as _;
                        for (entry, value) in entries {
                            values.resize_checked(*entry, R::storage_default())?;
                            values.push_checked(normalize(*value))?;
                        }
                        values.resize_checked(length, R::storage_default())
                    });
                }
                return produce_native!(R, context, storage, &axes, |values| {
                    if let Some(source) = source.contiguous() {
                        values.extend_checked(source.iter().copied().map(normalize))?;
                    } else {
                        values.extend_checked(source.iter().map(normalize))?;
                    }
                    Ok(())
                });
            }
            let mut scale = R::Real::zero();
            visit_metric_entries(&source, |value| {
                let candidate = value.component_scale();
                if candidate > scale {
                    scale = candidate;
                }
                Ok(())
            })?;
            if scale == R::Real::zero() {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "cannot normalize zero vector at logical vector ordinal 1",
                )));
            }
            let mut accumulator = super::scaled_norm::ScaledNorm::new();
            visit_metric_entries(&source, |value| {
                accumulator
                    .push(value.divide_bounded(scale).magnitude().map_err(failure)?)
                    .map_err(failure)
            })?;
            let norm = accumulator.finish().map_err(failure)?;
            let normalize = |value: R| value.divide_bounded(scale).divide_bounded(norm);
            #[cfg(feature = "cpu")]
            if let Some((support, entries)) = source.canonical_full()
                && let Some(result) = super::packed::map_canonical(
                    context,
                    storage,
                    &axes,
                    support,
                    entries,
                    |_, value| Ok(normalize(value)),
                )
            {
                return result;
            }
            #[cfg(feature = "sparse")]
            if storage == crate::object::Storage::Sparse
                && let Some(entries) = source.sparse_full()
            {
                return super::sparse::produce::<R>(context, &axes, |values| {
                    use super::output::OutputEntries as _;
                    for (entry, value) in entries {
                        values.resize_checked(*entry, R::storage_default())?;
                        values.push_checked(normalize(*value))?;
                    }
                    values.resize_checked(length, R::storage_default())
                });
            }
            return produce_native!(R, context, storage, &axes, |values| {
                if let Some(source) = source.contiguous() {
                    values.extend_checked(source.iter().copied().map(normalize))?;
                } else {
                    values.extend_checked(source.iter().map(normalize))?;
                }
                Ok(())
            });
        }
        produce_native!(R, context, storage, &axes, |values| {
            values.resize_checked(length, R::parse_literal("0").map_err(failure)?)?;
            for vector in 0..vectors {
                let base = vector / stride * (components * stride) + vector % stride;
                let mut scale = R::Real::zero();
                for component in 0..components {
                    let candidate = source.get(base + component * stride).component_scale();
                    if candidate > scale {
                        scale = candidate;
                    }
                }
                if scale == R::Real::zero() {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        format!(
                            "cannot normalize zero vector at logical vector ordinal {}",
                            vector + 1
                        ),
                    )));
                }
                let mut accumulator = super::scaled_norm::ScaledNorm::new();
                for component in 0..components {
                    let magnitude = source
                        .get(base + component * stride)
                        .divide_real(scale)
                        .and_then(Metric::magnitude)
                        .map_err(failure)?;
                    accumulator.push(magnitude).map_err(failure)?;
                }
                let norm = accumulator.finish().map_err(failure)?;
                for component in 0..components {
                    values.set_checked(
                        base + component * stride,
                        source
                            .get(base + component * stride)
                            .divide_real(scale)
                            .and_then(|v| v.divide_real(norm))
                            .map_err(failure)?,
                    )?;
                }
            }
            Ok(())
        })
    }))
}
