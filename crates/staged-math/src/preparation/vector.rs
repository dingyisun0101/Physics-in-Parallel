//! Checked small vector products and matrix trace in each native numerical representation.
use super::{element::Element, general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::{ComplexValue, IntegerBounds},
};
/// Orientation follows the declared component order; no physical handedness is inferred.
#[derive(Clone, Copy, Debug)]
pub(crate) enum VectorProduct {
    Cross,
    Exterior,
}
impl Primitive for VectorProduct {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        match self {
            Self::Cross => "cross product",
            Self::Exterior => "exterior product",
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        let product =
            inputs[0]?.binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)?;
        product.binary(product, crate::object::BinaryArithmetic::Subtraction)
    }
    fn intermediate_integer_bounds(
        &self,
        inputs: &[Option<IntegerBounds>],
    ) -> Option<IntegerBounds> {
        inputs[0]?
            .binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)?
            .enclosing(self.integer_bounds(inputs)?)
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        macro_rules! select{($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return product::<$r>(output,*self);})*};}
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
            ErrorKind::Domain,
            "vector products require a numerical domain",
        ))
    }
}
fn product<R: Element>(
    output: &ObjectMetadata,
    operation: VectorProduct,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        let a = inputs[0].storage.read::<R>(context)?;
        let b = inputs[1].storage.read::<R>(context)?;
        produce_native!(R, context, storage, &axes, |values| {
            if let (Some(a), Some(b)) = (a.contiguous(), b.contiguous()) {
                match operation {
                    VectorProduct::Cross => {
                        for (j, k) in [(1, 2), (2, 0), (0, 1)] {
                            values.push_checked(
                                a[j].multiplication(b[k])
                                    .and_then(|first| {
                                        a[k].multiplication(b[j])
                                            .and_then(|second| first.subtraction(second))
                                    })
                                    .map_err(failure)?,
                            )?;
                        }
                    }
                    VectorProduct::Exterior => {
                        if R::VALIDATE_REAL_BATCH {
                            let mut valid = true;
                            for (&ar, &br) in a.iter().zip(b) {
                                values.extend_checked(a.iter().zip(b).map(|(&ac, &bc)| {
                                    let first = ar.real_binary_candidate::<{
                                        crate::object::BinaryArithmetic::Multiplication as u8
                                    }>(bc);
                                    let second = ac.real_binary_candidate::<{
                                        crate::object::BinaryArithmetic::Multiplication as u8
                                    }>(br);
                                    let value = first.real_binary_candidate::<{
                                        crate::object::BinaryArithmetic::Subtraction as u8
                                    }>(second);
                                    valid &= value.storage_is_finite();
                                    value
                                }))?;
                            }
                            if valid {
                                return Ok(());
                            }
                            // Replay in original row/column order for checked
                            // overflow or domain diagnostics before publication.
                            for (&ar, &br) in a.iter().zip(b) {
                                for (&ac, &bc) in a.iter().zip(b) {
                                    ar.multiplication(bc)
                                        .and_then(|first| {
                                            ac.multiplication(br)
                                                .and_then(|second| first.subtraction(second))
                                        })
                                        .map_err(failure)?;
                                }
                            }
                            unreachable!("invalid exterior candidate requires a checked failure");
                        }
                        for (&ar, &br) in a.iter().zip(b) {
                            for (&ac, &bc) in a.iter().zip(b) {
                                values.push_checked(
                                    ar.multiplication(bc)
                                        .and_then(|first| {
                                            ac.multiplication(br)
                                                .and_then(|second| first.subtraction(second))
                                        })
                                        .map_err(failure)?,
                                )?;
                            }
                        }
                    }
                }
                return Ok(());
            }
            match operation {
                VectorProduct::Cross => {
                    for (j, k) in [(1, 2), (2, 0), (0, 1)] {
                        let first = a.get(j).multiplication(b.get(k)).map_err(failure)?;
                        let second = a.get(k).multiplication(b.get(j)).map_err(failure)?;
                        values.push_checked(first.subtraction(second).map_err(failure)?)?;
                    }
                }
                VectorProduct::Exterior => {
                    for row in 0..a.len() {
                        for column in 0..a.len() {
                            let first =
                                a.get(row).multiplication(b.get(column)).map_err(failure)?;
                            let second =
                                a.get(column).multiplication(b.get(row)).map_err(failure)?;
                            values.push_checked(first.subtraction(second).map_err(failure)?)?;
                        }
                    }
                }
            }
            Ok(())
        })
    }))
}
/// Trace accumulates the diagonal in the operator's declared index order.
#[derive(Debug)]
pub(crate) struct TracePrimitive(pub(crate) usize);
impl Primitive for TracePrimitive {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::algebra::trace(output, inputs, self.0)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn name(&self) -> &'static str {
        "matrix trace"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]?.summation(self.0)
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        macro_rules! select{($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return trace::<$r>(output,self.0);})*};}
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
            ErrorKind::Domain,
            "trace requires a numerical domain",
        ))
    }
}
fn trace<R: Element>(output: &ObjectMetadata, n: usize) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        let mut sum = R::parse_literal("0").map_err(failure)?;
        for component in 0..n {
            sum = sum
                .checked_addition(source.get(component * n + component))
                .map_err(failure)?;
        }
        produce_native!(R, context, storage, &axes, |values| {
            values.push_checked(sum)?;
            Ok(())
        })
    }))
}
