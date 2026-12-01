//! Tensor owns the upper-layer adapter for shared mathematical initializer recipes.
use super::Tensor;
use crate::{
    Result,
    domain::{Axis, NumericDomain},
    initialization::{ArithmeticProgression, InitializerRecipe},
};

impl<D: NumericDomain> InitializerRecipe<Tensor<D>> for ArithmeticProgression<D> {
    fn define(self, axes: &[Axis]) -> Result<Tensor<D>> {
        Ok(Tensor::from_definition(self.definition(axes)?))
    }
}

impl<D: crate::domain::Domain, Recipe: InitializerRecipe<Tensor<D>>> InitializerRecipe<Tensor<D>>
    for crate::initialization::CanonicalEntries<Recipe>
{
    fn define(self, axes: &[Axis]) -> Result<Tensor<D>> {
        Ok(Tensor::from_definition(
            self.definition(axes, |recipe, entries| {
                Ok(Tensor::from_initializer(entries.to_vec(), recipe)?.definition)
            })?,
        ))
    }
}
