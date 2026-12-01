//! Complete tensor pairings return scalars without flattening or product temporaries.
use super::{Tensor, TensorState};
use crate::{
    NewObject, Result, ResultWriter,
    domain::NumericDomain,
    object::ObjectDefinition,
    preparation::{CapturedObject, InnerProduct},
    scalar::{Scalar, ScalarState},
};

impl<D: NumericDomain> ResultWriter<&Tensor<D>, NewObject> {
    /// Sums corresponding entry products without conjugation, in left logical index order.
    /// Ordered index sets must match by argument position; local axis names may differ.
    pub fn bilinear_inner_product(self, right: &Tensor<D>) -> Result<Scalar<D>> {
        definition(self.source, right, false)
    }
    /// Sums conjugated left entries times corresponding right entries in logical order.
    /// No broadcasting, implicit cast or numerical product array is introduced.
    pub fn hermitian_inner_product(self, right: &Tensor<D>) -> Result<Scalar<D>> {
        definition(self.source, right, true)
    }
}

/// Constructs one fused primitive while retaining all original mathematical labels for errors.
fn definition<D: NumericDomain>(
    left: &Tensor<D>,
    right: &Tensor<D>,
    conjugate_left: bool,
) -> Result<Scalar<D>> {
    crate::domain::compatible_axes(left.axes(), right.axes())?;
    Ok(Scalar::from_definition(ObjectDefinition::primitive(
        Vec::new().into(),
        vec![
            CapturedObject::new(left.definition.clone()),
            CapturedObject::new(right.definition.clone()),
        ],
        InnerProduct {
            conjugate_left,
            length: crate::domain::validate_axes(left.axes())?,
        },
    )?))
}

impl<D: NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Folds resident entry products with constant numerical scratch and fixed source precision.
    pub fn bilinear_inner_product(self, right: &TensorState<D>) -> Result<ScalarState<D>> {
        initialized(self.source, right, false)
    }
    /// Conjugates the left argument and folds every product without a numerical intermediate array.
    pub fn hermitian_inner_product(self, right: &TensorState<D>) -> Result<ScalarState<D>> {
        initialized(self.source, right, true)
    }
}

/// Both ready pairings share the same prepared kernel and ownership transfer into Scalar.
pub(in crate::tensor) fn initialized<D: NumericDomain>(
    left: &TensorState<D>,
    right: &TensorState<D>,
    conjugate_left: bool,
) -> Result<ScalarState<D>> {
    crate::domain::compatible_axes(left.axes(), right.axes())?;
    left.derived_with(
        right,
        Vec::new(),
        InnerProduct {
            conjugate_left,
            length: crate::domain::validate_axes(left.axes())?,
        },
    )?
    .into_scalar()
}
