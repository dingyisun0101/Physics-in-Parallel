//! A model's complete input structure is the ordinary unit of late initialization.
use super::{
    ExecutionContext, Initializers, ModelInputSource, PreparedStatefulObjectCollection,
    StatefulObjectCollectionState, UpdatePlan,
};
use crate::Result;

/// A reusable mathematical model with declared inputs and a retained update program.
///
/// The application owns its scientific equations and source structure. This
/// contract supplies joint binding, admitted initialization and independent runs;
/// it adds no timestep, scheduling policy or backend handle. Implement the two
/// describing methods once, then call `model.initialize_from(inputs, context)`.
pub trait MathematicalModel {
    /// Complete per-task input structure; fields can retain arbitrary deferred recipes.
    type Inputs;

    /// Borrows equations and updates built from the model's unfilled declarations.
    fn computation(&self) -> &UpdatePlan;

    /// Associates the complete input structure with this model's declarations.
    /// Compose definitions or retain source data here; do not initialize numerical owners.
    fn initializers_from(&self, inputs: Self::Inputs) -> Result<Initializers>;

    /// Registers stable input identities for canonical batches; ordinary in-memory startup needs no schema.
    #[cfg(feature = "serde")]
    fn input_schema(&self) -> Result<super::ModelInputSchema> {
        Err(crate::Error::new(
            crate::ErrorKind::Unsupported,
            "this model has no canonical input schema; register its input declarations through input_schema",
        ))
    }

    /// Validates all sources, aliases and future updates together without filling numbers.
    fn prepare_from<'source>(
        &self,
        inputs: impl Into<ModelInputSource<'source, Self::Inputs>>,
        context: &ExecutionContext,
    ) -> Result<PreparedStatefulObjectCollection>
    where
        Self: Sized,
    {
        self.computation()
            .prepare_from(inputs.into().initializers_for(self)?, context)
    }

    /// Materializes one independent run only after all required inputs bind successfully.
    /// A failed initialization releases partial numerical owners; external callback
    /// or filesystem effects are outside this numerical-state guarantee.
    fn initialize_from<'source>(
        &self,
        inputs: impl Into<ModelInputSource<'source, Self::Inputs>>,
        context: &ExecutionContext,
    ) -> Result<StatefulObjectCollectionState>
    where
        Self: Sized,
    {
        self.prepare_from(inputs, context)?.initialize()
    }
}
