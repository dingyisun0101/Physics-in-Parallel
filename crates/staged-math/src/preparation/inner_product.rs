//! Fused complete pairings use constant numerical scratch and logical-order folds.
use super::{element::Element, general::failure, runtime::ReadValues, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::{ComplexValue, IntegerBounds},
};

/// All corresponding argument positions are contracted, optionally conjugating the left.
#[derive(Debug)]
pub(crate) struct InnerProduct {
    /// Selects a separate monomorphized recurrence before execution.
    pub(crate) conjugate_left: bool,
    /// Complete logical cardinality, including an order-zero tensor's single value.
    pub(crate) length: usize,
}
impl Primitive for InnerProduct {
    fn name(&self) -> &'static str {
        if self.conjugate_left {
            "Hermitian inner product"
        } else {
            "bilinear inner product"
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]?
            .binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)?
            .summation(self.length)
    }
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2 || !output.axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "inner product requires two tensors and a scalar result",
            ));
        }
        crate::domain::compatible_axes(&inputs[0].axes, &inputs[1].axes)?;
        if crate::domain::validate_axes(&inputs[0].axes)? != self.length {
            return Err(Error::new(
                ErrorKind::Indices,
                "inner product cardinality differs from its declared argument sets",
            ));
        }
        macro_rules! select {($kernel:ident;$($native:ty),*)=>{$(
            if output.representation==std::any::type_name::<$native>() {
                return if self.conjugate_left { $kernel::<$native,true>(output,&inputs[0]) }
                       else { $kernel::<$native,false>(output,&inputs[0]) };
            }
        )*};}
        select!(kernel;i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize);
        select!(field_kernel;f32,f64,ComplexValue<f32>,ComplexValue<f64>);
        Err(Error::new(
            ErrorKind::Domain,
            "inner product requires a numeric domain",
        ))
    }
}

/// Native representation, conjugation and contiguous addressing are selected outside the fold.
fn kernel<R: Element, const CONJUGATE: bool>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    let storage = output.storage;
    let axes = input.axes.clone();
    let operation = if CONJUGATE {
        "Hermitian inner product"
    } else {
        "bilinear inner product"
    };
    Ok(Box::new(move |context, inputs| {
        let left = inputs[0].storage.read::<R>(context)?;
        let right = inputs[1].storage.read::<R>(context)?;
        produce_native!(R, context, storage, &[], |values| {
            values.push_checked(checked_fold::<R, CONJUGATE>(
                &left, &right, &axes, operation,
            )?)?;
            Ok(())
        })
    }))
}

/// Integer execution and diagnostic replay both check the first invalid native operation.
fn checked_fold<R: Element, const CONJUGATE: bool>(
    left: &ReadValues<'_, R>,
    right: &ReadValues<'_, R>,
    axes: &[crate::domain::Axis],
    operation: &str,
) -> staged_compute::Result<R> {
    let mut sum = R::parse_literal("0").map_err(failure)?;
    let mut accumulate = |ordinal, left: R, right: R| -> staged_compute::Result<()> {
        let result = (|| {
            let left = if CONJUGATE { left.conjugation()? } else { left };
            sum = sum.checked_addition(left.multiplication(right)?)?;
            Ok(())
        })();
        result.map_err(|error| {
            failure(super::diagnostic::at_local_entry::<R>(
                error, operation, ordinal, axes,
            ))
        })
    };
    if let (Some(left), Some(right)) = (left.contiguous(), right.contiguous()) {
        for (ordinal, (&left, &right)) in left.iter().zip(right).enumerate() {
            accumulate(ordinal, left, right)?;
        }
    } else {
        for (ordinal, (left, right)) in left.iter().zip(right.iter()).enumerate() {
            accumulate(ordinal, left, right)?;
        }
    }
    Ok(sum)
}

/// Only real/complex fields admit deferred finite checks: a nonfinite component
/// cannot return to finite through subsequent componentwise additions.
trait FieldFold: Element {
    /// Uses exactly the shared scalar multiplication formula, without reassociation.
    fn product<const CONJUGATE: bool>(self, right: Self) -> Self;
}
macro_rules! fields {($($component:ty),*)=>{$(
    impl FieldFold for $component {
        #[inline] fn product<const CONJUGATE:bool>(self,right:Self)->Self {self*right}
    }
    impl FieldFold for ComplexValue<$component> {
        #[inline] fn product<const CONJUGATE:bool>(self,right:Self)->Self {
            let left=if CONJUGATE {self.conj()} else {self};left*right
        }
    }
)*};}
fields!(f32, f64);

/// Preserves the exact fold while moving finite validation out of successful
/// field loops. Immutable input guards make diagnostic replay deterministic.
fn field_kernel<R: FieldFold, const CONJUGATE: bool>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    let storage = output.storage;
    let axes = input.axes.clone();
    let operation = if CONJUGATE {
        "Hermitian inner product"
    } else {
        "bilinear inner product"
    };
    Ok(Box::new(move |context, inputs| {
        let left = inputs[0].storage.read::<R>(context)?;
        let right = inputs[1].storage.read::<R>(context)?;
        produce_native!(R, context, storage, &[], |values| {
            let mut sum = R::parse_literal("0").map_err(failure)?;
            if let (Some(left), Some(right)) = (left.contiguous(), right.contiguous()) {
                for (&left, &right) in left.iter().zip(right) {
                    sum = sum.native_addition(left.product::<CONJUGATE>(right));
                }
            } else {
                for (left, right) in left.iter().zip(right.iter()) {
                    sum = sum.native_addition(left.product::<CONJUGATE>(right));
                }
            }
            if sum.validate().is_err() {
                // Overflow/NaN cannot be hidden by a later finite partial sum.
                // Replay checks to report the earliest original label, before
                // any destination is modified or ready result is published.
                return match checked_fold::<R, CONJUGATE>(&left, &right, &axes, operation) {
                    Err(error) => Err(error),
                    Ok(_) => Err(failure(Error::new(
                        ErrorKind::Execution,
                        "nonfinite field fold disagrees with checked diagnostic replay",
                    ))),
                };
            }
            values.push_checked(sum)?;
            Ok(())
        })
    }))
}
