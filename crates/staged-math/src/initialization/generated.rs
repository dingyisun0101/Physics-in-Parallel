use crate::{Result, domain::Axis, scalar::Representation};
use std::{marker::PhantomData, sync::Arc};

/// Custom native host initialization deferred until each independent launch.
///
/// The callback ABI is validated against the independently selected object representation.
/// Compose mathematical definitions through InitializerRecipe when precision must stay
/// unresolved. No numerical work occurs while constructing or preparing this recipe.
pub struct GeneratedNative<R: Representation, F> {
    function: Arc<F>,
    representation: PhantomData<R>,
}
/// Describes a host function of mathematical labels; zero-sized objects make no calls.
/// The function is called again for each launch, in declared logical index order.
pub fn generated_native<R: Representation, F>(function: F) -> GeneratedNative<R, F>
where
    F: Fn(&[crate::domain::Index]) -> Result<R> + Send + Sync + 'static,
{
    GeneratedNative {
        function: Arc::new(function),
        representation: PhantomData,
    }
}
impl<R: Representation, F> GeneratedNative<R, F>
where
    F: Fn(&[crate::domain::Index]) -> Result<R> + Send + Sync + 'static,
{
    pub(crate) fn definition(self, axes: &[Axis]) -> Result<crate::object::InferredDefinition> {
        crate::object::InferredDefinition::primitive(
            axes.to_vec().into(),
            Vec::new(),
            crate::preparation::GeneratedNative {
                function: self.function,
                representation: PhantomData::<R>,
            },
        )
    }
}

impl<R: Representation, F> From<GeneratedNative<R, F>> for super::Initializer
where
    F: Fn(&[crate::domain::Index]) -> Result<R> + Send + Sync + 'static,
{
    fn from(recipe: GeneratedNative<R, F>) -> Self {
        Self::composed(move |axes| {
            GeneratedNative::<R, F> {
                function: Arc::clone(&recipe.function),
                representation: PhantomData,
            }
            .definition(axes)
        })
    }
}
impl<R: Representation, F> super::InitializerRecipe<crate::scalar::Scalar> for GeneratedNative<R, F>
where
    F: Fn(&[crate::domain::Index]) -> Result<R> + Send + Sync + 'static,
{
    fn define(self, axes: &[Axis]) -> Result<crate::scalar::Scalar> {
        if !axes.is_empty() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "scalar initialization requires an order-zero signature",
            ));
        }
        Ok(crate::scalar::Scalar::from_definition(
            self.definition(axes)?,
        ))
    }
}
