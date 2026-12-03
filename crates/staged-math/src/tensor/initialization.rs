//! Tensor owns the upper-layer adapter for shared mathematical initializer recipes.
use super::{Matrix, Tensor, Vector};
use crate::{
    Result,
    domain::Axis,
    initialization::{ArithmeticProgression, InitializerRecipe},
};

impl InitializerRecipe<Tensor> for Tensor {
    /// An expression initializer describes independent values, distinct from an explicit view alias.
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        crate::domain::compatible_axes(axes, self.axes())?;
        Ok(Tensor::from_definition(
            crate::object::InferredDefinition::primitive(
                axes.to_vec().into(),
                vec![crate::preparation::CapturedObject::new(self.definition)],
                crate::preparation::CopyPrimitive,
            )?,
        ))
    }
}
impl InitializerRecipe<Tensor> for &Tensor {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        self.clone().define(axes)
    }
}
macro_rules! ranked_expression {
    ($($object:ty),*) => {$ (
        impl InitializerRecipe<Tensor> for $object {
            fn define(self,axes:&[Axis])->Result<Tensor>{self.as_tensor().define(axes)}
        }
        impl InitializerRecipe<Tensor> for &$object {
            fn define(self,axes:&[Axis])->Result<Tensor>{self.as_tensor().define(axes)}
        }
    )*};
}
ranked_expression!(Vector, Matrix);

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
