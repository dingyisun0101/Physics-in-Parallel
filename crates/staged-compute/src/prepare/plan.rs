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
    /// Inspects the selected GPU through backend-independent capability facts.
    pub fn gpu_capabilities(&self) -> Option<crate::DeviceCapabilities> {
        self.context.gpu_capabilities()
    }
}

/// Private lowered initialization callback over already realized dependencies.
type Initialize = dyn Fn(&KernelContext<'_>, &[Erased]) -> Result<Erased> + Send + Sync;

/// Lowered output metadata and checked initializer for one node.
pub(crate) struct NodePlan {
    /// Placement/cost declaration, collected before selecting a connected target.
    profile: crate::ExecutionProfile,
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
            profile: crate::ExecutionProfile::Control,
            metadata: Arc::new(metadata),
            initialize: Arc::new(move |context, inputs| {
                let value = initialize(context, inputs)?;
                crate::definition::validate(&expected, &value)?;
                context.retain(value.buffers())?;
                Ok(Arc::new(value))
            }),
        }
    }
    /// Attaches the owning operation's target declaration without execution.
    pub(crate) fn with_execution(mut self, profile: crate::ExecutionProfile) -> Self {
        self.profile = profile;
        self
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
    /// Immutable decision for this connected initialization/retained-state group.
    pub(crate) placement: crate::PlacementReport,
    /// Backend and resource lifetime owner.
    pub(crate) context: ExecutionContext,
    /// Immutable representation/configuration resolutions.
    pub(crate) bindings: Bindings,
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
        let placement =
            super::placement::select(context, nodes.iter().map(|node| node.plan.profile.clone()));
        Ok(Self {
            graph: Arc::new(Graph {
                context: context.clone(),
                placement,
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

    /// Explains the fixed target, costs and estimate provenance of this plan.
    pub fn placement_report(&self) -> &crate::PlacementReport {
        &self.graph.placement
    }

    /// Includes a retained transition before any initialization can be exposed.
    pub(crate) fn include_transition(&mut self, profile: &crate::ExecutionProfile) {
        let graph = Arc::get_mut(&mut self.graph).expect("stateful preparation has not escaped");
        graph.placement = super::placement::select(
            &graph.context,
            graph
                .nodes
                .iter()
                .map(|node| node.plan.profile.clone())
                .chain(std::iter::once(profile.clone())),
        );
    }

    /// Materializes shared dependencies once and returns an independent live root.
    pub fn initialize(&self) -> Result<Instance<T>> {
        let value = self.graph.context.scope_on(
            self.graph.placement.target,
            Phase::Initialization,
            Vec::new(),
            |context| {
                let mut values: Vec<Erased> = Vec::with_capacity(self.graph.nodes.len());
                for node in &self.graph.nodes {
                    let inputs = node
                        .inputs
                        .iter()
                        .map(|index| Arc::clone(&values[*index]))
                        .collect::<Vec<_>>();
                    let value = if matches!(node.plan.profile, crate::ExecutionProfile::Control) {
                        context.on_cpu(|context| (node.plan.initialize)(context, &inputs))
                    } else {
                        (node.plan.initialize)(context, &inputs)
                    }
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
            },
        )?;
        Ok(Instance::new(value, self.clone()))
    }
}
