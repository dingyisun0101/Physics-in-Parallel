use crate::{Result, domain::Axis};

/// Defines an object's initial mathematical values without filling a numerical owner.
///
/// Implementations compose deferred operations or retain immutable input. They must
/// not execute a computation during `define`. The returned definition owns every
/// runtime dependency, so a recipe may borrow configuration during construction.
/// Implement this trait for `&YourRecipe` when the recipe should remain reusable.
/// The object selects its representation later during preparation.
pub trait InitializerRecipe<Object>: Sized {
    /// Describes values on exactly the requested logical axes; scalars receive no axes.
    fn define(self, axes: &[Axis]) -> Result<Object>;

    /// Internal operand lowering: recipes define fresh values, while existing
    /// mathematical objects preserve their identity instead of requesting a copy.
    /// Custom recipes normally use the default implementation.
    #[doc(hidden)]
    fn define_operand(self, axes: &[Axis]) -> Result<Object> {
        self.define(axes)
    }
}
