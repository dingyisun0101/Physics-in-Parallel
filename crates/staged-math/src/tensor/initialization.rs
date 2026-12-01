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
