use super::{operations::cast, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    domain::{Complex, EmbedsInto, Integer, NumericDomain, Real},
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::ComplexValue,
};
use std::{any::TypeId, marker::PhantomData};

/// The permitted mathematical inclusion is static; width is resolved only at preparation.
pub(crate) struct DomainEmbedding<D, E>(PhantomData<(D, E)>);
impl<D, E> DomainEmbedding<D, E> {
    pub(crate) fn new() -> Self {
        Self(PhantomData)
    }
}
impl<D: NumericDomain, E: NumericDomain> std::fmt::Debug for DomainEmbedding<D, E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DomainEmbedding")
            .field("source", &D::NAME)
            .field("target", &E::NAME)
            .finish()
    }
}
impl<D: EmbedsInto<E>, E: NumericDomain> Primitive for DomainEmbedding<D, E> {
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "explicit mathematical domain embedding"
    }
    fn binding(&self) -> BindingRelation {
        if TypeId::of::<D>() == TypeId::of::<E>() {
            BindingRelation::SameRepresentation
        } else if TypeId::of::<D>() == TypeId::of::<Real>() {
            BindingRelation::ComponentWidth(0)
        } else {
            BindingRelation::Independent
        }
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        if TypeId::of::<E>() == TypeId::of::<Integer>() {
            inputs[0]
        } else {
            None
        }
    }
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if embedding_requirement::<D, E>(inputs[0].representation)
            .is_some_and(|required| required != output.representation)
        {
            return Err(Error::new(
                ErrorKind::Representation,
                "mathematical embedding must preserve an already bound representation or real component width; use an explicit representation conversion",
            ));
        }
        // Casting lowers only after the closed domain inclusion and binding
        // relationship have been checked. The loop has concrete source/target types.
        macro_rules! select {($($kind:ty),*)=>{$(if output.representation==std::any::type_name::<$kind>() {
            return cast::<$kind>(output,&inputs[0],false);
        })*};}
        select!(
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
            ComplexValue<f64>
        );
        Err(Error::new(
            ErrorKind::Representation,
            "domain embedding has an unregistered numerical representation",
        ))
    }
}

/// A ready field operand fixes component precision; integer inclusion introduces
/// a newly represented field object and imposes no field-width requirement.
pub(crate) fn embedding_requirement<D, E: NumericDomain>(
    source: &'static str,
) -> Option<&'static str>
where
    D: EmbedsInto<E>,
{
    if TypeId::of::<D>() == TypeId::of::<E>() {
        Some(source)
    } else if TypeId::of::<D>() == TypeId::of::<Real>() {
        Some(if source == std::any::type_name::<f64>() {
            std::any::type_name::<ComplexValue<f64>>()
        } else {
            std::any::type_name::<ComplexValue<f32>>()
        })
    } else {
        None
    }
}

/// Checks both bound operands before allocating any embedding; never widens a field silently.
pub(crate) fn embedding_representation<D: EmbedsInto<E>, R: EmbedsInto<E>, E: NumericDomain>(
    left: &'static str,
    right: &'static str,
) -> Result<&'static str> {
    let left = embedding_requirement::<D, E>(left);
    let right = embedding_requirement::<R, E>(right);
    match (left, right) {
        (Some(left), Some(right)) if left != right => Err(Error::new(
            ErrorKind::Representation,
            "explicit codomain does not authorize changing an existing representation; explicitly convert incompatible operands",
        )),
        (Some(required), _) | (_, Some(required)) => Ok(required),
        (None, None) => Ok(default_embedding_representation::<E>()),
    }
}

/// The documented f32 default applies only to a newly introduced field object.
pub(crate) fn default_embedding_representation<E: NumericDomain>() -> &'static str {
    if TypeId::of::<E>() == TypeId::of::<Complex>() {
        std::any::type_name::<ComplexValue<f32>>()
    } else {
        std::any::type_name::<f32>()
    }
}
