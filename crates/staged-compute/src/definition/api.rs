use crate::definition::Node;
use crate::prepare::NodePlan;
use crate::{Bindings, Error, ExecutionContext, Input, Operation, Phase, Prepared, Result, Value};
use std::{marker::PhantomData, sync::Arc};

/// Immutable, reusable description of one logical result.
///
/// Cloning shares definition identity, not initialized mutable storage. Each
/// initialization materializes its dependencies independently. Composition uses
/// handle identity only; there is no structural deduplication of distinct effects.
pub struct Definition<T: Value> {
    /// Root of an immutable DAG; never exposed as an extension representation.
    pub(crate) node: Arc<Node>,
    /// Logical result identity, without storing or eagerly filling a value.
    marker: PhantomData<fn() -> T>,
}

impl<T: Value> Clone for Definition<T> {
    fn clone(&self) -> Self {
        Self {
            node: Arc::clone(&self.node),
            marker: PhantomData,
        }
    }
}

impl<T: Value> Definition<T> {
    /// Joins two results, preserving shared dependency identity and left-to-right
    /// initialization order. This does not copy or materialize either result.
    pub fn zip<U: Value>(&self, other: &Definition<U>) -> Definition<(Arc<T>, Arc<U>)> {
        Definition::from_node(Node {
            name: "zip".into(),
            inputs: vec![Arc::clone(&self.node), Arc::clone(&other.node)],
            declare: Arc::new(|_| Ok(())),
            lower: Arc::new(|_, inputs| {
                let left = inputs[0]
                    .downcast_ref::<T::Metadata>()
                    .ok_or_else(|| {
                        Error::new(Phase::Preparation, "internal left metadata mismatch")
                    })?
                    .clone();
                let right = inputs[1]
                    .downcast_ref::<U::Metadata>()
                    .ok_or_else(|| {
                        Error::new(Phase::Preparation, "internal right metadata mismatch")
                    })?
                    .clone();
                Ok(NodePlan::new::<(Arc<T>, Arc<U>)>(
                    (left, right),
                    |_, values| {
                        let left = Arc::clone(&values[0]).downcast::<T>().map_err(|_| {
                            Error::new(Phase::Initialization, "internal left value mismatch")
                        })?;
                        let right = Arc::clone(&values[1]).downcast::<U>().map_err(|_| {
                            Error::new(Phase::Initialization, "internal right value mismatch")
                        })?;
                        Ok((left, right))
                    },
                ))
            }),
        })
    }

    /// Creates a source description without invoking its loader.
    pub fn input(input: Input<T>) -> Self {
        let metadata = input.metadata;
        let load = input.load;
        Self::from_node(Node {
            name: "input".into(),
            inputs: Vec::new(),
            declare: Arc::new(|_| Ok(())),
            lower: Arc::new(move |_, _| {
                let load = Arc::clone(&load);
                Ok(
                    NodePlan::new::<T>(metadata.clone(), move |context, _| load(context))
                        .with_execution(input.profile.clone()),
                )
            }),
        })
    }

    /// Composes an operation; this method does no numerical execution.
    pub fn then<O: Operation<T>>(&self, operation: O) -> Definition<O::Output> {
        let operation = Arc::new(operation);
        let declaration = Arc::clone(&operation);
        Definition::from_node(Node {
            name: operation.name().into(),
            inputs: vec![Arc::clone(&self.node)],
            declare: Arc::new(move |requirements| declaration.requirements(requirements)),
            lower: Arc::new(move |context, inputs| {
                let metadata = inputs[0].downcast_ref::<T::Metadata>().ok_or_else(|| {
                    Error::new(Phase::Preparation, "internal input metadata mismatch")
                })?;
                let prepared = operation.prepare(context, metadata)?;
                let profile = prepared.profile.clone();
                Ok(
                    NodePlan::new::<O::Output>(prepared.metadata, move |context, inputs| {
                        let input = inputs[0].downcast_ref::<T>().ok_or_else(|| {
                            Error::new(Phase::Initialization, "internal input value mismatch")
                        })?;
                        (prepared.initialize)(context, input)
                    })
                    .with_execution(profile),
                )
            }),
        })
    }

    /// Binds requirements and prepares an executable without initializing state.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<Prepared<T>> {
        self.prepare_with(context, Bindings::new())
    }

    /// Prepares with explicit owner-defined policies selected at this boundary.
    pub fn prepare_with(
        &self,
        context: &ExecutionContext,
        bindings: Bindings,
    ) -> Result<Prepared<T>> {
        Prepared::build(self, context, bindings)
    }

    /// Convenience route: bind, prepare and initialize one independent instance.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<crate::Instance<T>> {
        self.prepare(context)?.initialize()
    }

    /// Initializes with explicit policies without exposing intermediate machinery.
    pub fn initialize_with(
        &self,
        context: &ExecutionContext,
        bindings: Bindings,
    ) -> Result<crate::Instance<T>> {
        self.prepare_with(context, bindings)?.initialize()
    }

    /// Wraps a newly composed node with its statically checked logical output.
    pub(crate) fn from_node(node: Node) -> Self {
        Self {
            node: Arc::new(node),
            marker: PhantomData,
        }
    }
}

/// Checks a realized value against the descriptor fixed during preparation.
pub(crate) fn validate<T: Value>(metadata: &T::Metadata, value: &T) -> Result<()> {
    if value.metadata() != *metadata {
        return Err(Error::new(
            Phase::Initialization,
            "initialized value violates its prepared binding",
        ));
    }
    Ok(())
}
