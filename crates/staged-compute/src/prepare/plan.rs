use crate::definition::{Erased, Node};
use crate::{
    Bindings, CpuResources, Definition, Error, ExecutionContext, Instance, KernelContext, Phase,
    Requirements, Result, Value,
};
use std::{
    collections::{HashMap, HashSet},
    marker::PhantomData,
    sync::Arc,
};

/// Immutable preparation facts; no value filling or kernel submission is allowed.
pub struct PrepareContext<'a> {
    /// ExecutionContext whose capabilities and resources the definition is bound to.
    context: &'a ExecutionContext,
    /// Policies resolved across every dependency before lowering starts.
    bindings: &'a Bindings,
}

impl PrepareContext<'_> {
    /// Borrows an owner-defined policy fixed for the whole prepared definition.
    pub fn binding<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.bindings.get()
    }
    /// Borrows the accepted resource grant without creating workers or buffers.
    pub fn resources(&self) -> &CpuResources {
        self.context.resources()
    }
    /// Inspects CubeCL capabilities without exposing a launch-capable client.
    #[cfg(feature = "cpu")]
    pub fn cubecl_properties(&self) -> &cubecl::ir::DeviceProperties {
        self.context.inner.cpu.client().properties()
    }
}

/// Private lowered initialization callback over already realized dependencies.
type Initialize = dyn Fn(&KernelContext<'_>, &[Erased]) -> Result<Erased> + Send + Sync;

/// Lowered output metadata and checked initializer for one node.
pub(crate) struct NodePlan {
    /// Logical descriptor available before any numerical initialization.
    pub(crate) metadata: Erased,
    /// Per-launch operation controller; scalar element loops live in kernels.
    initialize: Arc<Initialize>,
}

impl NodePlan {
    /// Erases a typed initializer while retaining descriptor validation.
    pub(crate) fn new<T: Value>(
        metadata: T::Metadata,
        initialize: impl Fn(&KernelContext<'_>, &[Erased]) -> Result<T> + Send + Sync + 'static,
    ) -> Self {
        let expected = metadata.clone();
        Self {
            metadata: Arc::new(metadata),
            initialize: Arc::new(move |context, inputs| {
                let value = initialize(context, inputs)?;
                crate::definition::validate(&expected, &value)?;
                context.retain(value.buffers())?;
                Ok(Arc::new(value))
            }),
        }
    }
}

/// A topologically ordered node with dependencies resolved to compact indices.
struct PlannedNode {
    /// Name used to attribute failures.
    name: String,
    /// Earlier node indices; shared dependencies have exactly one index.
    inputs: Vec<usize>,
    /// Bound metadata and per-launch initializer.
    plan: NodePlan,
}

/// Immutable plan shared safely across independent live instances.
pub(crate) struct Graph {
    /// Backend and resource lifetime owner.
    pub(crate) context: ExecutionContext,
    /// Immutable representation/configuration resolutions.
    bindings: Bindings,
    /// Stable dependency order; graph interpretation is confined to initialization.
    nodes: Vec<PlannedNode>,
}

/// Reusable bound executable; every initialization creates independent state.
pub struct Prepared<T: Value> {
    /// Shared immutable plan, including its backend/resource owner.
    pub(crate) graph: Arc<Graph>,
    /// Root type checked when this plan was constructed.
    marker: PhantomData<fn() -> T>,
}

impl<T: Value> Clone for Prepared<T> {
    fn clone(&self) -> Self {
        Self {
            graph: Arc::clone(&self.graph),
            marker: PhantomData,
        }
    }
}

impl<T: Value> Prepared<T> {
    /// Collects requirements, binds once and lowers in stable dependency order.
    pub(crate) fn build(
        definition: &Definition<T>,
        context: &ExecutionContext,
        explicit: Bindings,
    ) -> Result<Self> {
        Self::build_with(definition, context, explicit, |_| Ok(()))
    }

    /// Adds retained-transition constraints before any lowering or initialization.
    pub(crate) fn build_with(
        definition: &Definition<T>,
        context: &ExecutionContext,
        explicit: Bindings,
        additional: impl FnOnce(&mut Requirements) -> Result<()>,
    ) -> Result<Self> {
        let mut visited = HashSet::new();
        let mut ordered = Vec::new();
        let mut stack = vec![(Arc::clone(&definition.node), false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                ordered.push(node);
                continue;
            }
            if !visited.insert(Node::identity(&node)) {
                continue;
            }
            stack.push((Arc::clone(&node), true));
            stack.extend(
                node.inputs
                    .iter()
                    .rev()
                    .map(|input| (Arc::clone(input), false)),
            );
        }
        let mut requirements = Requirements::default();
        for node in &ordered {
            (node.declare)(&mut requirements).map_err(|error| error.in_operation(&node.name))?;
        }
        additional(&mut requirements)?;
        let bindings = requirements.resolve(&explicit)?;
        let preparation = PrepareContext {
            context,
            bindings: &bindings,
        };
        let mut indices = HashMap::new();
        let mut nodes: Vec<PlannedNode> = Vec::new();
        for node in ordered {
            let inputs = node
                .inputs
                .iter()
                .map(|input| indices[&Node::identity(input)])
                .collect::<Vec<usize>>();
            let metadata = inputs
                .iter()
                .map(|index| Arc::clone(&nodes[*index].plan.metadata))
                .collect::<Vec<_>>();
            let plan = (node.lower)(&preparation, &metadata)
                .map_err(|error| error.in_operation(&node.name))?;
            indices.insert(Node::identity(&node), nodes.len());
            nodes.push(PlannedNode {
                name: node.name.clone(),
                inputs,
                plan,
            });
        }
        Ok(Self {
            graph: Arc::new(Graph {
                context: context.clone(),
                bindings,
                nodes,
            }),
            marker: PhantomData,
        })
    }

    /// Borrows root invariants fixed during preparation.
    pub(crate) fn metadata(&self) -> &T::Metadata {
        self.graph
            .nodes
            .last()
            .expect("prepared graph has a root")
            .plan
            .metadata
            .downcast_ref()
            .expect("typed root descriptor was constructed together")
    }

    /// Supplies the same immutable binding to a retained transition's lowering.
    pub(crate) fn preparation_context(&self) -> PrepareContext<'_> {
        PrepareContext {
            context: &self.graph.context,
            bindings: &self.graph.bindings,
        }
    }

    /// Returns a policy fixed during preparation, without permitting rebinding.
    pub fn binding<P: Send + Sync + 'static>(&self) -> Option<&P> {
        self.graph.bindings.get()
    }

    /// Materializes shared dependencies once and returns an independent live root.
    pub fn initialize(&self) -> Result<Instance<T>> {
        let value = self
            .graph
            .context
            .scope(Phase::Initialization, Vec::new(), |context| {
                let mut values: Vec<Erased> = Vec::with_capacity(self.graph.nodes.len());
                for node in &self.graph.nodes {
                    let inputs = node
                        .inputs
                        .iter()
                        .map(|index| Arc::clone(&values[*index]))
                        .collect::<Vec<_>>();
                    let value = (node.plan.initialize)(context, &inputs)
                        .map_err(|error| error.in_operation(&node.name))?;
                    values.push(value);
                }
                let root = values
                    .pop()
                    .ok_or_else(|| Error::new(Phase::Initialization, "empty definition"))?;
                let root = root.downcast::<T>().map_err(|_| {
                    Error::new(Phase::Initialization, "internal root type mismatch")
                })?;
                drop(values);
                Arc::try_unwrap(root).map_err(|_| {
                    Error::new(
                        Phase::Initialization,
                        "root escaped initialization ownership",
                    )
                })
            })?;
        Ok(Instance::new(value, self.clone()))
    }
}
