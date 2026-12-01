//! Tensor-specific adaptation of the general custom host initializer contract.
use crate::{
    Result,
    domain::Axis,
    initialization::GeneratedNative,
    scalar::{Representation, ScalarValue},
};
impl<R: Representation, F>
    crate::initialization::InitializerRecipe<crate::tensor::Tensor<R::Domain>>
    for GeneratedNative<R, F>
where
    F: Fn(&[crate::domain::Index]) -> Result<ScalarValue<R>> + Send + Sync + 'static,
{
    fn define(self, axes: &[Axis]) -> Result<crate::tensor::Tensor<R::Domain>> {
        Ok(crate::tensor::Tensor::from_definition(
            self.definition(axes)?,
        ))
    }
}
