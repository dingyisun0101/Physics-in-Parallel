//! A Hermitian quadratic form has a Real codomain; angle uses an explicit Real convention.
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    preparation::{kernel_failure, value::ObjectMetadata},
    scalar::{ComplexValue, Scalar, ScalarState},
};

/// Projects a certified Hermitian quadratic form into its Real codomain, checking numerical residue.
#[derive(Debug)]
pub(super) struct SquaredNorm {
    pub(super) dimension: usize,
}
impl Primitive for SquaredNorm {
    fn name(&self) -> &'static str {
        "metric squared norm"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::ComponentWidths
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Real.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 1 || !output.axes.is_empty() || !inputs[0].axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "metric squared norm requires a scalar Hermitian quadratic form",
            ));
        }
        let dimension = self.dimension;
        macro_rules! select {($($r:ty),*)=>{$(
            if output.representation==std::any::type_name::<$r>() {
                let complex=inputs[0].representation==std::any::type_name::<ComplexValue<$r>>();
                if !complex && inputs[0].representation!=output.representation {return Err(Error::new(ErrorKind::Representation,"metric squared norm preserves component precision"));}
                return Ok(Box::new(move|context,inputs| {
                    let (real,imaginary)=if complex {let source=inputs[0].storage.read::<ComplexValue<$r>>(context)?;let v=source.get(0);(v.re,v.im)} else {(inputs[0].storage.read::<$r>(context)?.get(0),0.0)};
                    let tolerance=<$r>::EPSILON*(dimension.max(1) as $r)*16.0*real.abs();
                    if !real.is_finite() || !imaginary.is_finite() || imaginary.abs()>tolerance || real<0.0 {
                        return Err(kernel_failure(Error::new(ErrorKind::Inexact,"Hermitian quadratic form did not produce a finite nonnegative Real squared norm at this precision")));
                    }
                    crate::preparation::runtime::ResidentStorage::native::<$r>(context,&[],|values|{values.push(real);Ok(())})
                }));
            }
        )*};}
        select!(f32, f64);
        Err(Error::new(
            ErrorKind::Representation,
            "metric squared norm requires a Real result in the input's component precision",
        ))
    }
}
/// Defines a Real result explicitly; this is a mathematical codomain, not a native cast.
pub(super) fn squared_norm(form: Scalar, dimension: usize) -> Result<Scalar> {
    Ok(Scalar::from_definition(
        crate::object::InferredDefinition::primitive(
            std::sync::Arc::from([]),
            vec![crate::preparation::CapturedObject::new(form.definition)],
            SquaredNorm { dimension },
        )?,
    ))
}
/// Immediate owners use the same codomain check inside their existing compute environment.
pub(super) fn ready_squared_norm(form: ScalarState, dimension: usize) -> Result<ScalarState> {
    let instance = form.instance()?;
    let input = instance.metadata();
    let mut output = input.clone();
    output.representation = match input.representation {
        "f32" => "f32",
        "f64" => "f64",
        name if name == std::any::type_name::<ComplexValue<f32>>() => "f32",
        name if name == std::any::type_name::<ComplexValue<f64>>() => "f64",
        _ => {
            return Err(Error::new(
                ErrorKind::Representation,
                "metric squared norm has no registered Real component representation for this input",
            ));
        }
    };
    Ok(ScalarState::from_instance(crate::preparation::ready_unary(
        instance,
        &input,
        output,
        SquaredNorm { dimension },
    )?))
}

/// Angle is defined here only for a Real positive-definite inner product, in radians.
#[derive(Debug)]
pub(super) struct Angle;
impl Primitive for Angle {
    fn name(&self) -> &'static str {
        "Real metric angle in radians"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Real.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Real.admissible()
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 3 || inputs.iter().any(|x| !x.axes.is_empty()) || !output.axes.is_empty()
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "metric angle requires a Real pairing and two scalar norms",
            ));
        }
        macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {
            return Ok(Box::new(|context,inputs| {
                let pairing=inputs[0].storage.read::<$r>(context)?.get(0);let left=inputs[1].storage.read::<$r>(context)?.get(0);let right=inputs[2].storage.read::<$r>(context)?.get(0);
                if left<=0.0 || right<=0.0 {return Err(kernel_failure(Error::new(ErrorKind::Domain,"angle is undefined for a zero vector")));}
                let cosine=(pairing/left)/right;
                if !cosine.is_finite() || !(-1.0..=1.0).contains(&cosine) {return Err(kernel_failure(Error::new(ErrorKind::Inexact,"computed angle cosine lies outside [-1, 1]; this precision cannot resolve the angle")));}
                let angle=cosine.acos();
                crate::preparation::runtime::ResidentStorage::native::<$r>(context,&[],|values|{values.push(angle);Ok(())})
            }));
        })*};}
        select!(f32, f64);
        Err(Error::new(
            ErrorKind::Domain,
            "ordinary angle requires a Real metric; a Complex angle needs an explicit mathematical convention",
        ))
    }
}
