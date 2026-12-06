//! Constant assignment and batched scalar actions do not instantiate broadcast operands.
use super::{element::Element, general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive, StorageRule},
    scalar::{ComplexValue, IntegerBounds},
};

/// The receiver supplies its immutable binding; one scalar supplies every new entry.
#[derive(Debug)]
pub(crate) struct ConstantAssignment;
/// One scalar for each tuple of indices outside the selected component axis.
#[derive(Debug)]
pub(crate) struct AxisScalarMultiplication(pub(crate) usize);

/// One closed dispatch chooses the complete typed fill, never a scalar inside its loop.
macro_rules! select_types {($output:ident,$kind:ident,$expression:expr;$($native:ty),*)=>{{
    $(if $output.representation==std::any::type_name::<$native>(){type $kind=$native;return $expression;})*
    Err(Error::new(ErrorKind::Representation,"unregistered assignment representation"))
}};}
macro_rules! select {($output:ident,$kind:ident,$expression:expr)=>{select_types!($output,$kind,$expression;i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64,ComplexValue<f32>,ComplexValue<f64>,bool)};}
impl Primitive for ConstantAssignment {
    fn name(&self) -> &'static str {
        "constant assignment"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[1]
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2 || !inputs[1].axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "constant assignment requires one scalar value",
            ));
        }
        crate::domain::compatible_axes(&inputs[0].axes, &output.axes)?;
        select!(output, R, constant::<R>(output))
    }
}
/// Specializes one admitted constant fill for the already selected native type and storage.
fn constant<R: Element>(output: &ObjectMetadata) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let length = crate::domain::validate_axes(&axes)?;
    Ok(Box::new(move |context, inputs| {
        let scalar = inputs[1].storage.read::<R>(context)?;
        let value = scalar.get(0);
        produce_native!(R, context, storage, &axes, |values| {
            values.resize_checked(length, value)?;
            Ok(())
        })
    }))
}
impl Primitive for AxisScalarMultiplication {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn name(&self) -> &'static str {
        "axis scalar multiplication"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]?.binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2 || self.0 >= output.axes.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "axis scalar multiplication requires a valid component axis and scaling tensor",
            ));
        }
        crate::domain::compatible_axes(&inputs[0].axes, &output.axes)?;
        let expected = output
            .axes
            .iter()
            .enumerate()
            .filter(|(axis, _)| *axis != self.0)
            .map(|(_, axis)| axis.clone())
            .collect::<Vec<_>>();
        crate::domain::compatible_axes(&expected, &inputs[1].axes)?;
        select!(output, R, scaling::<R>(output, self.0))
    }
}
/// Precomputes component addressing once; each native entry reads one existing scale.
fn scaling<R: Element>(output: &ObjectMetadata, component: usize) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let length = crate::domain::validate_axes(&axes)?;
    let components = axes[component].len();
    let trailing = crate::domain::validate_axes(&axes[component + 1..])?;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        let scales = inputs[1].storage.read::<R>(context)?;
        produce_native!(R, context, storage, &axes, |values| {
            for ordinal in 0..length {
                let scale = (ordinal / (components * trailing)) * trailing + ordinal % trailing;
                let value = source
                    .get(ordinal)
                    .multiplication(scales.get(scale))
                    .map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "axis scalar multiplication",
                            ordinal,
                            &axes,
                        ))
                    })?;
                values.push_checked(value)?;
            }
            Ok(())
        })
    }))
}
