//! Late-bound graph weights share ordinary Tensor initialization and compute admission.
use super::{GraphWeight, NativeNeighborGraph, kernel};
use crate::{
    NewObject, Result, ResultWriter,
    domain::{Axis, Index, NumericDomain},
    initialization::InitializerRecipe,
    object::InferredDefinition,
    preparation::CapturedObject,
    scalar::Representation,
    tensor::{PreparedTensor, Tensor, TensorState},
};
use std::sync::Arc;

/// Simple undirected mathematical topology with precision-unresolved edge weights.
#[derive(Clone, Debug)]
pub struct NeighborGraph {
    pub(super) nodes: Axis,
    pub(super) edges: Arc<[[usize; 2]]>,
    pub(super) weights: Tensor,
}
/// Metadata and first-binding choices; preparing does not fill weights or build numerical caches.
pub struct PreparedNeighborGraph {
    source: PreparedTensor,
    nodes: Axis,
    edges: Arc<[[usize; 2]]>,
}
/// Compute-admitted immutable graph cache in one fixed edge-weight representation.
pub struct NeighborGraphState {
    pub(super) instance: staged_compute::Instance<kernel::GraphValue>,
    pub(super) nodes: Axis,
}
impl NeighborGraph {
    /// Declares mathematical node indices and ordered undirected edges, with optional deferred weights.
    /// None leaves weights unbound; an initializer receives a one-based edge axis.
    pub fn declare<I: Into<Index>>(
        nodes: Axis,
        edges: impl IntoIterator<Item = [I; 2]>,
        initializer: Option<crate::initialization::Initializer>,
    ) -> Result<Self> {
        let builder = Self::on_nodes(nodes).with_edges(edges)?;
        match initializer {
            Some(initializer) => builder.with_initializer(initializer),
            None => builder.declare(),
        }
    }
    /// Attaches edge-weight initialization without replacing graph identity or changing topology.
    pub fn set_initializer(&mut self, recipe: impl InitializerRecipe<Tensor>) -> Result<()> {
        self.weights.set_initializer(recipe)
    }
    /// Begins a graph signature with no edges; weights can attach now or through late initialization.
    pub(crate) fn on_nodes(nodes: Axis) -> super::NeighborGraphBuilder {
        super::NeighborGraphBuilder::new(nodes)
    }
    /// Explicit native interoperability: endpoint numbers are zero-based storage ordinals.
    pub fn from_ordinal_initializer(
        nodes: Axis,
        edges: impl IntoIterator<Item = [usize; 2]>,
        initializer: impl InitializerRecipe<Tensor>,
    ) -> Result<Self> {
        Self::on_nodes(nodes)
            .with_ordinal_edges(edges)?
            .with_initializer(initializer)
    }
    /// Borrows the node index set without selecting numerical representation.
    pub fn node_axis(&self) -> &Axis {
        &self.nodes
    }
    /// Number of undirected edges, independent of numerical representation.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
    /// Adds one first-binding edge-weight requirement; never converts an existing native source.
    pub fn with_representation<R: Representation>(mut self) -> Result<Self> {
        self.weights = self.weights.with_representation::<R>()?;
        Ok(self)
    }
    /// Resolves weights and resource placement without creating a numerical graph.
    pub fn prepare(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<PreparedNeighborGraph> {
        Ok(PreparedNeighborGraph {
            source: self.weights.prepare(context)?,
            nodes: self.nodes.clone(),
            edges: Arc::clone(&self.edges),
        })
    }
    /// Initializes an independently owned immutable graph cache through compute.
    pub fn materialize(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<NeighborGraphState> {
        self.prepare(context)?.materialize()
    }
    /// Binds a late edge-weight recipe without filling it; declared topology and weights' fixed constraints remain.
    pub fn prepare_from(
        &self,
        source: impl InitializerRecipe<Tensor>,
        context: &crate::execution::ExecutionContext,
    ) -> Result<PreparedNeighborGraph> {
        Ok(PreparedNeighborGraph {
            source: self.weights.prepare_from(source, context)?,
            nodes: self.nodes.clone(),
            edges: Arc::clone(&self.edges),
        })
    }

    fn operation(&self, source: &Tensor, operation: kernel::Operation) -> Result<Tensor> {
        crate::domain::compatible_axes(std::slice::from_ref(&self.nodes), source.axes())?;
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            Arc::from([self.nodes.clone()]),
            vec![
                CapturedObject::new(self.weights.definition.clone()),
                CapturedObject::new(source.definition.clone()),
            ],
            kernel::GraphPrimitive::new(self.nodes.clone(), Arc::clone(&self.edges), operation),
        )?))
    }
}
impl PreparedNeighborGraph {
    /// Borrows the weights' actual binding report; graph cache execution is CPU.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.source.binding_report()
    }
    /// Fills weights once, compiles the cache, and drops the temporary source owner.
    pub fn materialize(&self) -> Result<NeighborGraphState> {
        let weights = self.source.materialize()?;
        Ok(NeighborGraphState {
            instance: kernel::compile(&weights, self.nodes.clone(), Arc::clone(&self.edges))?,
            nodes: self.nodes.clone(),
        })
    }
}
impl NeighborGraphState {
    /// Borrows mathematical node labels without observing numerical weights.
    pub fn node_axis(&self) -> &Axis {
        &self.nodes
    }
    /// Reports the fixed precision; no setter can rebind it.
    pub fn representation_name(&self) -> &'static str {
        self.instance.metadata().weights.representation
    }
    /// Number of undirected edges in the retained topology.
    pub fn edge_count(&self) -> usize {
        self.instance.metadata().edges.len()
    }
    /// Creates an independent, explicitly represented native graph for interoperability.
    pub fn try_clone_native<R: GraphWeight + Representation>(
        &self,
    ) -> Result<NativeNeighborGraph<R>> {
        kernel::clone_native(&self.instance)
    }
    fn operation(&self, source: &TensorState, operation: kernel::Operation) -> Result<TensorState> {
        crate::domain::compatible_axes(std::slice::from_ref(&self.nodes), source.axes())?;
        kernel::apply(&self.instance, source, operation)
    }
}
impl ResultWriter<&NeighborGraph, NewObject> {
    /// Sums incident weights for neighbors selected by a Boolean field; isolates yield zero.
    pub fn selected_neighborhood_summation(self, selected: &Tensor) -> Result<Tensor> {
        self.source
            .operation(selected, kernel::Operation::SelectedSum)
    }
    /// Computes ordered weighted neighborhood sums of a matching numerical field.
    pub fn weighted_neighborhood_summation(self, values: &Tensor) -> Result<Tensor> {
        self.source
            .operation(values, kernel::Operation::WeightedSum)
    }
}
impl ResultWriter<&NeighborGraph, NewObject> {
    /// Divides selected-weight sums by total degree, including unselected neighbors.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        selected: &Tensor,
    ) -> Result<Tensor> {
        self.source
            .operation(selected, kernel::Operation::SelectedMean)
    }
}
impl ResultWriter<&NeighborGraphState, NewObject> {
    /// Sums selected weights using the immutable, admitted graph cache.
    pub fn selected_neighborhood_summation(self, selected: &TensorState) -> Result<TensorState> {
        self.source
            .operation(selected, kernel::Operation::SelectedSum)
    }
    /// Reuses the graph cache for weighted field sums, preserving the field's representation.
    pub fn weighted_neighborhood_summation(self, values: &TensorState) -> Result<TensorState> {
        self.source
            .operation(values, kernel::Operation::WeightedSum)
    }
}
impl ResultWriter<&NeighborGraphState, NewObject> {
    /// Computes degree-normalized selected weights; isolated nodes yield zero.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        selected: &TensorState,
    ) -> Result<TensorState> {
        self.source
            .operation(selected, kernel::Operation::SelectedMean)
    }
}
impl ResultWriter<&NeighborGraphState, &mut TensorState> {
    /// Publishes a complete checked selected sum into the destination's existing binding.
    pub fn selected_neighborhood_summation(self, selected: &TensorState) -> Result<()> {
        crate::domain::compatible_axes(
            self.destination.axes(),
            std::slice::from_ref(self.source.node_axis()),
        )?;
        if self.destination.representation_name() != self.source.representation_name() {
            return Err(crate::Error::new(
                crate::ErrorKind::Representation,
                "graph and supplied destination have incompatible fixed precisions",
            ));
        }
        let result = self
            .source
            .operation(selected, kernel::Operation::SelectedSum)?;
        self.destination.assign_result(&result)
    }
    /// Computes and publishes a checked weighted sum into the existing destination binding.
    pub fn weighted_neighborhood_summation(self, values: &TensorState) -> Result<()> {
        let result = self
            .source
            .operation(values, kernel::Operation::WeightedSum)?;
        self.destination.assign_result(&result)
    }
}
impl ResultWriter<&NeighborGraphState, &mut TensorState> {
    /// Publishes degree-normalized weights only after every neighborhood has succeeded.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        selected: &TensorState,
    ) -> Result<()> {
        let result = self
            .source
            .operation(selected, kernel::Operation::SelectedMean)?;
        self.destination.assign_result(&result)
    }
}
macro_rules! supplied {
    ($bound:path,$name:ident,$source:ty,$operation:ident) => {
        impl ResultWriter<&NeighborGraph, &mut Tensor> {
            /// Defines a transactional retained graph assignment through the tensor destination boundary.
            pub fn $name(self, source: &$source) -> Result<crate::tensor::TensorUpdate> {
                crate::tensor::TensorUpdate::from_assignment(
                    self.destination,
                    self.source
                        .operation(source, kernel::Operation::$operation)?,
                )
            }
        }
    };
}
supplied!(
    NumericDomain,
    selected_neighborhood_summation,
    Tensor,
    SelectedSum
);
supplied!(
    NumericDomain,
    weighted_neighborhood_summation,
    Tensor,
    WeightedSum
);
supplied!(
    FieldDomain,
    degree_normalized_selected_neighborhood_summation,
    Tensor,
    SelectedMean
);

impl NeighborGraphState {
    /// Makes an independent Tensor copy of the immutable weights in their fixed representation.
    pub fn weight_values(&self) -> Result<TensorState> {
        kernel::weight_tensor(&self.instance)
    }
    /// Explicitly clones into a new edge-weight representation; topology and indices are retained.
    pub fn try_clone_as<R: Representation>(&self) -> Result<NeighborGraphState>
    where
        R::Domain: NumericDomain,
    {
        let weights = self.weight_values()?.try_clone_as::<R>()?;
        let metadata = self.instance.metadata();
        Ok(NeighborGraphState {
            instance: kernel::compile(&weights, self.nodes.clone(), metadata.edges)?,
            nodes: self.nodes.clone(),
        })
    }
    /// Consumes on success; a failed conversion returns the unchanged graph owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<NeighborGraphState, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: NumericDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
