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
trait Component: Element + PartialOrd {
    fn zero() -> Self;
    fn one() -> Self;
    fn sqrt(self) -> Self;
    fn unchecked_ratio(self, right: Self) -> Self;
}
macro_rules! components{($($r:ty),*)=>{$(impl Component for $r{
    fn zero()->Self{0.0}fn one()->Self{1.0}fn sqrt(self)->Self{self.sqrt()}fn unchecked_ratio(self,right:Self)->Self{self/right}
})*};}
components!(f32, f64);
/// The codomain is the source's real component, never an intermediate f64.
trait Metric: Element {
    type Real: Component;
    fn magnitude(self) -> Result<Self::Real>;
}
macro_rules! metrics{($($r:ty),*)=>{$(
    impl Metric for $r{type Real=$r;fn magnitude(self)->Result<$r>{crate::scalar::validated_magnitude(self)}}
    impl Metric for ComplexValue<$r>{type Real=$r;fn magnitude(self)->Result<$r>{crate::scalar::validated_magnitude(self)}}
)*};}
metrics!(f32, f64);
/// Entrywise magnitude or a full real-valued metric reduction.
#[derive(Debug)]
pub(crate) struct MetricPrimitive {
    pub(crate) reduction: bool,
    pub(crate) squared: bool,
    pub(crate) maximum: bool,
}
impl Primitive for MetricPrimitive {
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
        produce_native!(R::Real, context, storage, &axes, |values| {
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
                let mut sum = R::Real::one();
                for value in source.iter() {
                    let magnitude = value.magnitude().map_err(failure)?;
                    if maximum {
                        if magnitude > scale {
                            scale = magnitude;
                        }
                        continue;
                    }
                    if magnitude != R::Real::zero() {
                        if scale < magnitude {
                            let ratio = scale.unchecked_ratio(magnitude);
                            sum = R::Real::one()
                                .checked_addition(
                                    sum.multiplication(ratio)
                                        .and_then(|v| v.multiplication(ratio))
                                        .map_err(failure)?,
                                )
                                .map_err(failure)?;
                            scale = magnitude;
                        } else {
                            let ratio = magnitude.unchecked_ratio(scale);
                            sum = sum
                                .checked_addition(ratio.multiplication(ratio).map_err(failure)?)
                                .map_err(failure)?;
                        }
                    }
                }
                let result = if maximum {
                    scale
                } else {
                    let norm = scale.multiplication(sum.sqrt()).map_err(failure)?;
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
        produce_native!(R::Real, context, storage, &axes, |values| {
            for vector in 0..vectors {
                let base = vector / stride * (components * stride) + vector % stride;
                let mut scale = R::Real::zero();
                let mut sum = R::Real::one();
                for component in 0..components {
                    let magnitude = source
                        .get(base + component * stride)
                        .magnitude()
                        .map_err(failure)?;
                    if magnitude != R::Real::zero() {
                        if scale < magnitude {
                            let ratio = scale.unchecked_ratio(magnitude);
                            sum = R::Real::one()
                                .checked_addition(
                                    sum.multiplication(ratio)
                                        .and_then(|v| v.multiplication(ratio))
                                        .map_err(failure)?,
                                )
                                .map_err(failure)?;
                            scale = magnitude;
                        } else {
                            let ratio = magnitude.unchecked_ratio(scale);
                            sum = sum
                                .checked_addition(ratio.multiplication(ratio).map_err(failure)?)
                                .map_err(failure)?;
                        }
                    }
                }
                let norm = scale.multiplication(sum.sqrt()).map_err(failure)?;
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
trait Normalizable: Metric {
    fn component_scale(self) -> Self::Real;
    fn divide_real(self, scale: Self::Real) -> Result<Self>;
}
#[cfg(feature = "tensor")]
macro_rules! normalizable{($($r:ty),*)=>{$(
    impl Normalizable for $r{fn component_scale(self)->$r{self.abs()}fn divide_real(self,scale:$r)->Result<Self>{crate::scalar::validated_division(self,scale)}}
    impl Normalizable for ComplexValue<$r>{fn component_scale(self)->$r{self.re.abs().max(self.im.abs())}fn divide_real(self,scale:$r)->Result<Self>{let result=Self::new(self.re/scale,self.im/scale);result.validate()?;Ok(result)}}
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
                let mut sum = R::Real::zero();
                for component in 0..components {
                    let value = source
                        .get(base + component * stride)
                        .divide_real(scale)
                        .map_err(failure)?;
                    let magnitude = value.magnitude().map_err(failure)?;
                    sum = sum
                        .checked_addition(magnitude.multiplication(magnitude).map_err(failure)?)
                        .map_err(failure)?;
                }
                let norm = sum.sqrt();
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
