//! Model source association is resolved once, before numerical preparation.
use crate::{
    Result,
    execution::{Initializers, MathematicalModel},
};
use std::marker::PhantomData;

/// Complete inputs for one model launch, without numerical allocation or type conversion.
///
/// Ordinary Rust input structures and package-owned canonical sources convert
/// through `From`. Callers normally pass either directly to the model's startup
/// method; no source wrapper or adapter method is needed in ordinary code.
/// Model authors implement `MathematicalModel::initializers_from` and custom
/// initializer authors implement `InitializerRecipe`.
///
/// Model input association is not an inherited operation on every Rust value:
///
/// ```compile_fail
/// use staged_math::execution::{MathematicalModel, ModelInputSource};
/// fn associate<Model: MathematicalModel<Inputs = u32>>(inputs: u32, model: &Model) {
///     let _ = inputs.initializers_for(model);
/// }
/// ```
pub struct ModelInputSource<'source, Inputs> {
    /// The source owns its inputs; canonical readers may borrow until preparation.
    source: Source<'source, Inputs>,
}

/// Source alternatives stay private; no blanket method is added to input types.
enum Source<'source, Inputs> {
    /// The lifetime marker is zero-sized, including builds without Serde.
    InMemory(Inputs, PhantomData<&'source ()>),
    /// Canonical sources preserve their schema and explicit per-input conversions.
    #[cfg(feature = "serde")]
    Canonical(crate::execution::PreparedModelInputSource<'source, Inputs>),
}

impl<Inputs> From<Inputs> for ModelInputSource<'_, Inputs> {
    fn from(inputs: Inputs) -> Self {
        Self {
            source: Source::InMemory(inputs, PhantomData),
        }
    }
}

#[cfg(feature = "serde")]
impl<'source, Inputs> From<crate::execution::PreparedModelInputSource<'source, Inputs>>
    for ModelInputSource<'source, Inputs>
{
    fn from(source: crate::execution::PreparedModelInputSource<'source, Inputs>) -> Self {
        Self {
            source: Source::Canonical(source),
        }
    }
}

impl<Inputs> ModelInputSource<'_, Inputs> {
    /// Resolves the source through the model's existing complete-source checks.
    /// No source alternative or dynamic dispatch enters numerical element loops.
    pub(in crate::execution) fn initializers_for<
        Model: MathematicalModel<Inputs = Inputs> + ?Sized,
    >(
        self,
        model: &Model,
    ) -> Result<Initializers> {
        match self.source {
            Source::InMemory(inputs, _) => model.initializers_from(inputs),
            #[cfg(feature = "serde")]
            Source::Canonical(source) => source.initializers_for(model),
        }
    }
}
