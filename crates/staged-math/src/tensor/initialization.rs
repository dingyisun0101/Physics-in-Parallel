//! Tensor owns the upper-layer adapter for shared mathematical initializer recipes.
use super::Tensor;
use crate::{
    Result,
    domain::Axis,
    initialization::{ArithmeticProgression, InitializerRecipe},
};

impl InitializerRecipe<Tensor> for ArithmeticProgression {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        Ok(Tensor::from_definition(self.definition(axes)?))
    }
}

impl<Recipe: InitializerRecipe<Tensor>> InitializerRecipe<Tensor>
    for crate::initialization::CanonicalEntries<Recipe>
{
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        Ok(Tensor::from_definition(
            self.definition(axes, |recipe, entries| {
                Ok(Tensor::from_initializer(entries.to_vec(), recipe)?.definition)
            })?,
        ))
    }
}
