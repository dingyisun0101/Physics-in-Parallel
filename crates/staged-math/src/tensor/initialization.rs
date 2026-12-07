//! Tensor owns the upper-layer adapter for shared mathematical initializer recipes.
use super::{Matrix, Tensor, Vector};
use crate::{
    Result,
    domain::Axis,
    initialization::{ArithmeticProgression, InitializerRecipe},
};

impl InitializerRecipe<Tensor> for &crate::initialization::Initializer {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        self.clone().define(axes)
    }
}

impl InitializerRecipe<Tensor> for Tensor {
    fn define_operand(self, axes: &[Axis]) -> Result<Tensor> {
        crate::domain::compatible_axes(axes, self.axes())?;
        Ok(self)
    }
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
    fn define_operand(self, axes: &[Axis]) -> Result<Tensor> {
        self.clone().define_operand(axes)
    }
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        self.clone().define(axes)
    }
}
macro_rules! ranked_expression {
    ($($object:ty),*) => {$ (
        impl InitializerRecipe<Tensor> for $object {
            fn define(self,axes:&[Axis])->Result<Tensor>{self.as_tensor().define(axes)}
            fn define_operand(self,axes:&[Axis])->Result<Tensor>{self.as_tensor().define_operand(axes)}
        }
        impl InitializerRecipe<Tensor> for &$object {
            fn define(self,axes:&[Axis])->Result<Tensor>{self.as_tensor().define(axes)}
            fn define_operand(self,axes:&[Axis])->Result<Tensor>{self.as_tensor().define_operand(axes)}
        }
    )*};
}
ranked_expression!(Vector, Matrix);

macro_rules! canonical_expression {
    ($($object:ty),*) => {$ (
        impl From<$object> for crate::initialization::Initializer {
            fn from(source: $object) -> Self {
                Self::composed(move |axes| {
                    Ok(<$object as InitializerRecipe<Tensor>>::define(source.clone(), axes)?.definition)
                })
            }
        }
        impl From<&$object> for crate::initialization::Initializer {
            fn from(source: &$object) -> Self { source.clone().into() }
        }
    )*};
}
canonical_expression!(Tensor, Vector, Matrix);

impl<R: crate::input::EncodedRepresentation> InitializerRecipe<Tensor>
    for crate::input::EncodedInput<R>
{
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        InitializerRecipe::define(crate::initialization::Initializer::from(self), axes)
    }
}

impl<Recipe> From<crate::initialization::CanonicalEntries<Recipe>>
    for crate::initialization::Initializer
where
    Recipe: InitializerRecipe<Tensor> + Clone + Send + Sync + 'static,
{
    fn from(recipe: crate::initialization::CanonicalEntries<Recipe>) -> Self {
        Self::composed(move |axes| {
            Ok(InitializerRecipe::<Tensor>::define(recipe.clone(), axes)?.definition)
        })
    }
}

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

impl<R: crate::scalar::Representation> InitializerRecipe<Tensor> for Vec<R> {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        InitializerRecipe::define(crate::initialization::Initializer::from(self), axes)
    }
}

#[cfg(feature = "sparse")]
impl<R: crate::scalar::Representation> InitializerRecipe<Tensor>
    for Vec<(Vec<crate::domain::Index>, R)>
{
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        crate::input::NativeEntries { entries: self }.define(axes)
    }
}
#[cfg(feature = "sparse")]
impl<R: crate::scalar::Representation> From<Vec<(Vec<crate::domain::Index>, R)>>
    for crate::initialization::Initializer
{
    fn from(entries: Vec<(Vec<crate::domain::Index>, R)>) -> Self {
        Self::composed(move |axes| {
            Ok(
                <crate::input::NativeEntries<R> as InitializerRecipe<Tensor>>::define(
                    crate::input::NativeEntries {
                        entries: entries.clone(),
                    },
                    axes,
                )?
                .definition,
            )
        })
    }
}
