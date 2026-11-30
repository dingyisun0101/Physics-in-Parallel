use crate::{
    Bindings, Definition, ExecutionContext, KernelContext, PrepareContext, PreparedState,
    Requirements, Result, StatefulInstance, Value,
};
use std::sync::Arc;

/// One explicitly declared retained transition over an initialized logical value.
///
/// The owning mathematical/physical library specifies update order, invariants and
/// any scientific clock. This contract supplies execution, not experiment dispatch.
pub trait Transition<T: Value>: Send + Sync + 'static {
    /// Human-readable transition name used in failures.
    fn name(&self) -> &str;
    /// Declares constraints before initialization and transition lowering.
    fn requirements(&self, _: &mut Requirements) -> Result<()> {
        Ok(())
    }
    /// Binds a transition to the same policies and metadata as initialization.
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        metadata: &T::Metadata,
    ) -> Result<PreparedTransition<T>>;
}

/// Bound host controller for a retained transition; element loops belong in kernels.
pub struct PreparedTransition<T: Value> {
    /// Target compatibility and whole-region estimates, resolved before filling.
    pub(crate) profile: crate::ExecutionProfile,
    /// Invocation over one independently owned live root.
    pub(crate) execute: Arc<Execute<T>>,
}

/// Erased controller invoked once per explicit transition, outside numerical loops.
type Execute<T> = dyn Fn(&KernelContext<'_>, &mut T) -> Result<()> + Send + Sync;

impl<T: Value> PreparedTransition<T> {
    /// Composes this bound transition inside another scoped controller.
    /// Completion is checked by the enclosing instance, not by this invocation.
    pub fn execute(&self, context: &KernelContext<'_>, value: &mut T) -> Result<()> {
        (self.execute)(context, value)
    }

    /// Stores the checked transition controller without running it.
    ///
    /// Successful return must leave the logical value coherent. Failure may leave
    /// partial state; the owning instance will become unusable for normal reads
    /// and execution. New launches remain independent and are not affected.
    pub fn new(
        execute: impl Fn(&KernelContext<'_>, &mut T) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            profile: crate::ExecutionProfile::Cpu,
            execute: Arc::new(execute),
        }
    }

    /// Declares target compatibility and costs for retained execution.
    pub fn with_execution(mut self, profile: crate::ExecutionProfile) -> Self {
        self.profile = profile;
        self
    }
}

/// Reusable initialization definition with one explicit retained transition.
pub struct StatefulDefinition<T: Value> {
    /// Immutable initialization graph.
    definition: Definition<T>,
    /// Transition factory supplied by the scientific owner.
    transition: Arc<dyn Transition<T>>,
}

impl<T: Value> Definition<T> {
    /// Adds a retained transition without running it or changing this definition.
    ///
    /// Stateless instances expose no execute method. This explicit declaration
    /// creates a stateful instance whose execution cannot be confused with initialization.
    pub fn with_transition(&self, transition: impl Transition<T>) -> StatefulDefinition<T> {
        StatefulDefinition {
            definition: self.clone(),
            transition: Arc::new(transition),
        }
    }
}

impl<T: Value> Clone for StatefulDefinition<T> {
    fn clone(&self) -> Self {
        Self {
            definition: self.definition.clone(),
            transition: Arc::clone(&self.transition),
        }
    }
}

impl<T: Value> StatefulDefinition<T> {
    /// Resolves initialization and transition requirements together exactly once.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedState<T>> {
        self.prepare_with(context, Bindings::new())
    }
    /// Prepares a stateful executable with explicit owner-defined policies.
    pub fn prepare_with(
        &self,
        context: &ExecutionContext,
        bindings: Bindings,
    ) -> Result<PreparedState<T>> {
        PreparedState::build(
            &self.definition,
            Arc::clone(&self.transition),
            context,
            bindings,
        )
    }
    /// Prepares and initializes one independent stateful instance.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<StatefulInstance<T>> {
        self.prepare(context)?.initialize()
    }
    /// Initializes with explicit policies selected at this final boundary.
    pub fn initialize_with(
        &self,
        context: &ExecutionContext,
        bindings: Bindings,
    ) -> Result<StatefulInstance<T>> {
        self.prepare_with(context, bindings)?.initialize()
    }
}
