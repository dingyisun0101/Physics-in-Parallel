use super::{runtime::ResidentStorage, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::ComplexValue,
};

/// Mathematical i has no selected component precision until its object's first binding.
#[derive(Debug)]
pub(crate) struct ImaginaryUnit;
impl Primitive for ImaginaryUnit {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Complex.admissible()
    }

    fn name(&self) -> &'static str {
        "imaginary unit initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        if !output.axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "imaginary unit requires a scalar index signature",
            ));
        }
        macro_rules! select {($($component:ty),*)=>{$(if output.representation==std::any::type_name::<ComplexValue<$component>>() {
            return Ok(Box::new(|context,_|ResidentStorage::native::<ComplexValue<$component>>(context,&[],|values|{values.push(ComplexValue::new(0.0,1.0));Ok(())})));
        })*};}
        select!(f32, f64);
        Err(Error::new(
            ErrorKind::Representation,
            "imaginary unit requires a registered Complex component representation",
        ))
    }
}

/// Cartesian construction copies components directly, preserving signed branch-cut zeros.
#[derive(Debug)]
pub(crate) struct CartesianComponents;
impl Primitive for CartesianComponents {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Complex.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Real.admissible()
    }

    fn name(&self) -> &'static str {
        "Cartesian complex construction"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::ComponentWidths
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2
            || !output.axes.is_empty()
            || inputs.iter().any(|input| !input.axes.is_empty())
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "Cartesian complex construction requires two real scalar components",
            ));
        }
        macro_rules! select {($($component:ty),*)=>{$(if output.representation==std::any::type_name::<ComplexValue<$component>>() {
            if inputs.iter().any(|input|input.representation!=std::any::type_name::<$component>()) {return Err(Error::new(ErrorKind::Representation,"Cartesian components must agree with the result's fixed component precision"));}
            return Ok(Box::new(|context,inputs|{
                let real=inputs[0].storage.read::<$component>(context)?;
                let imaginary=inputs[1].storage.read::<$component>(context)?;
                ResidentStorage::native::<ComplexValue<$component>>(context,&[],|values|{values.push(ComplexValue::new(real.get(0),imaginary.get(0)));Ok(())})
            }));
        })*};}
        select!(f32, f64);
        Err(Error::new(
            ErrorKind::Representation,
            "Cartesian construction requires a registered Complex representation",
        ))
    }
}
