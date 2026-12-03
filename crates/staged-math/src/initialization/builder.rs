//! Shared declaration/recipe grammar; building a definition does not fill numerical storage.
use super::InitializerRecipe;
use crate::{Error, ErrorKind, Result, domain::Axis};
use std::marker::PhantomData;

/// A closed adapter implemented by mathematical object layers, not initializer authors.
pub(crate) trait Declarable: Sized {
    /// The definition's ordered mathematical arguments.
    fn signature(&self) -> &[Axis];
    /// Creates a first-class input without inventing numerical values.
    fn declare_on_axes(axes: Vec<Axis>) -> Result<Self>;
}

/// An unfinished mathematical signature, completed by a recipe or explicit declaration.
/// No numerical owner or precision is selected by this builder.
#[derive(Debug)]
pub struct ObjectBuilder<Object> {
    axes: Vec<Axis>,
    object: PhantomData<fn() -> Object>,
}

impl<Object> ObjectBuilder<Object> {
    /// Object layers choose their signature grammar and share the completion contract.
    pub(crate) fn new(axes: impl IntoIterator<Item = Axis>) -> Self {
        Self {
            axes: axes.into_iter().collect(),
            object: PhantomData,
        }
    }
}

#[allow(
    private_bounds,
    reason = "object layers own the closed declaration adapter"
)]
impl<Object: Declarable> ObjectBuilder<Object> {
    /// Completes a deferred definition with an early recipe; no numbers are filled.
    pub fn with_initializer(self, recipe: impl InitializerRecipe<Object>) -> Result<Object> {
        crate::domain::validate_axes(&self.axes)?;
        let object = recipe.define(&self.axes)?;
        if object.signature() != self.axes {
            return Err(Error::new(
                ErrorKind::Indices,
                "initializer changed the declared mathematical arguments",
            ));
        }
        Ok(object)
    }

    /// Completes a first-class input; its values can be supplied far later at initialization.
    pub fn declare(self) -> Result<Object> {
        crate::domain::validate_axes(&self.axes)?;
        Object::declare_on_axes(self.axes)
    }
}
