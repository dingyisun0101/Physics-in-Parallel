//! Complete tensor pairings return scalars without flattening or product temporaries.
use super::{Tensor, TensorState};
use crate::{
    NewObject, Result, ResultWriter,
    object::InferredDefinition,
    preparation::{CapturedObject, InnerProduct},
    scalar::{Scalar, ScalarState},
};

impl ResultWriter<&Tensor, NewObject> {
    /// Sums corresponding entry products without conjugation, in left logical index order.
    /// Ordered index sets must match by argument position; local axis names may differ.
    pub fn bilinear_inner_product(self, right: &Tensor) -> Result<Scalar> {
        definition(self.source, right, false)
    }
    /// Sums conjugated left entries times corresponding right entries in logical order.
    /// No broadcasting, implicit cast or numerical product array is introduced.
    pub fn hermitian_inner_product(self, right: &Tensor) -> Result<Scalar> {
        definition(self.source, right, true)
    }
}

/// Constructs one fused primitive while retaining all original mathematical labels for errors.
fn definition(left: &Tensor, right: &Tensor, conjugate_left: bool) -> Result<Scalar> {
    crate::domain::compatible_axes(left.axes(), right.axes())?;
    Ok(Scalar::from_definition(InferredDefinition::primitive(
        Vec::new().into(),
        vec![
            CapturedObject::new(left.definition.clone()),
            CapturedObject::new(right.definition.clone()),
        ],
        InnerProduct::new(conjugate_left, left.axes())?,
    )?))
}

impl ResultWriter<&TensorState, NewObject> {
    /// Folds resident entry products with constant numerical scratch and fixed source precision.
    pub fn bilinear_inner_product(self, right: &TensorState) -> Result<ScalarState> {
        initialized(self.source, right, false)
    }
    /// Conjugates the left argument and folds every product without a numerical intermediate array.
    pub fn hermitian_inner_product(self, right: &TensorState) -> Result<ScalarState> {
        initialized(self.source, right, true)
    }
}

/// Both ready pairings share the same prepared kernel and ownership transfer into Scalar.
pub(in crate::tensor) fn initialized(
    left: &TensorState,
    right: &TensorState,
    conjugate_left: bool,
) -> Result<ScalarState> {
    crate::domain::compatible_axes(left.axes(), right.axes())?;
    left.derived_with(
        right,
        Vec::new(),
        InnerProduct::new(conjugate_left, left.axes())?,
    )?
    .into_scalar()
}
