//! Late-bound graph weights share ordinary Tensor initialization and compute admission.
use super::{GraphWeight, NativeNeighborGraph, kernel};
use crate::{
    NewObject, Result, ResultWriter,
    domain::{Axis, Boolean, FieldDomain, Index, NumericDomain},
    initialization::InitializerRecipe,
    object::ObjectDefinition,
    preparation::CapturedObject,
    scalar::Representation,
    tensor::{PreparedTensor, Tensor, TensorState},
};
use std::{marker::PhantomData, sync::Arc};

/// Simple undirected mathematical topology with precision-unresolved edge weights.
#[derive(Clone, Debug)]
pub struct NeighborGraph<D: NumericDomain = crate::domain::Real> {
    pub(super) nodes: Axis,
    pub(super) edges: Arc<[[usize; 2]]>,
    pub(super) weights: Tensor<D>,
}
/// Metadata and first-binding choices; preparing does not fill weights or build numerical caches.
pub struct PreparedNeighborGraph<D: NumericDomain> {
    source: PreparedTensor<D>,
    nodes: Axis,
    edges: Arc<[[usize; 2]]>,
}
/// Compute-admitted immutable graph cache in one fixed edge-weight representation.
pub struct NeighborGraphState<D: NumericDomain> {
    pub(super) instance: staged_compute::Instance<kernel::GraphValue>,
    pub(super) nodes: Axis,
    pub(super) domain: PhantomData<D>,
}
impl<D: NumericDomain> NeighborGraph<D> {
    /// Declares edges using the node axis's mathematical labels, preserving supplied edge order.
    /// The initializer receives a one-based `edge` axis. No weights are filled here.
    pub fn from_initializer<I: Into<Index>>(
        nodes: Axis,
        edges: impl IntoIterator<Item = [I; 2]>,
        initializer: impl InitializerRecipe<Tensor<D>>,
    ) -> Result<Self> {
        let edges = edges
            .into_iter()
            .map(|[left, right]| {
                Ok([
                    nodes.index_set().position(&left.into())?,
                    nodes.index_set().position(&right.into())?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Self::from_ordinal_initializer(nodes, edges, initializer)
    }
    /// Explicit native interoperability: endpoint numbers are zero-based storage ordinals.
    pub fn from_ordinal_initializer(
        nodes: Axis,
        edges: impl IntoIterator<Item = [usize; 2]>,
        initializer: impl InitializerRecipe<Tensor<D>>,
    ) -> Result<Self> {
        let edges = edges.into_iter().collect::<Vec<_>>();
        kernel::validate_topology(nodes.len(), &edges)?;
        let weights = Tensor::from_initializer(
            [Axis::with_length(edges.len())
                .and_then(|declared_axis| declared_axis.with_name("edge"))?],
            initializer,
        )?;
        Ok(Self {
            nodes,
            edges: edges.into(),
            weights,
        })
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
    pub fn with_representation<R: Representation<Domain = D>>(mut self) -> Result<Self> {
        self.weights = self.weights.with_representation::<R>()?;
        Ok(self)
    }
    /// Resolves weights and resource placement without creating a numerical graph.
    pub fn prepare(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<PreparedNeighborGraph<D>> {
        Ok(PreparedNeighborGraph {
            source: self.weights.prepare(context)?,
            nodes: self.nodes.clone(),
            edges: Arc::clone(&self.edges),
        })
    }
    /// Initializes an independently owned immutable graph cache through compute.
    pub fn initialize(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<NeighborGraphState<D>> {
        self.prepare(context)?.initialize()
    }
    fn operation<S: crate::domain::Domain>(
        &self,
        source: &Tensor<S>,
        operation: kernel::Operation,
    ) -> Result<Tensor<D>> {
        crate::domain::compatible_axes(std::slice::from_ref(&self.nodes), source.axes())?;
        Ok(Tensor::from_definition(ObjectDefinition::primitive(
            Arc::from([self.nodes.clone()]),
            vec![
                CapturedObject::new(self.weights.definition.clone()),
                CapturedObject::new(source.definition.clone()),
            ],
            kernel::GraphPrimitive::new(self.nodes.clone(), Arc::clone(&self.edges), operation),
        )?))
    }
}
impl<D: NumericDomain> PreparedNeighborGraph<D> {
    /// Borrows the weights' actual binding report; graph cache execution is CPU.
    pub fn binding_report(&self) -> &crate::tensor::BindingReport {
        self.source.binding_report()
    }
    /// Fills weights once, compiles the cache, and drops the temporary source owner.
    pub fn initialize(&self) -> Result<NeighborGraphState<D>> {
        let weights = self.source.initialize()?;
        Ok(NeighborGraphState {
            instance: kernel::compile(&weights, self.nodes.clone(), Arc::clone(&self.edges))?,
            nodes: self.nodes.clone(),
            domain: PhantomData,
        })
    }
}
impl<D: NumericDomain> NeighborGraphState<D> {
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
    pub fn try_clone_native<R: GraphWeight + Representation<Domain = D>>(
        &self,
    ) -> Result<NativeNeighborGraph<R>> {
        kernel::clone_native(&self.instance)
    }
    fn operation<S: crate::domain::Domain>(
        &self,
        source: &TensorState<S>,
        operation: kernel::Operation,
    ) -> Result<TensorState<D>> {
        crate::domain::compatible_axes(std::slice::from_ref(&self.nodes), source.axes())?;
        kernel::apply(&self.instance, source, operation)
    }
}
impl<D: NumericDomain> ResultWriter<&NeighborGraph<D>, NewObject> {
    /// Sums incident weights for neighbors selected by a Boolean field; isolates yield zero.
    pub fn selected_neighborhood_summation(self, selected: &Tensor<Boolean>) -> Result<Tensor<D>> {
        self.source
            .operation(selected, kernel::Operation::SelectedSum)
    }
    /// Computes ordered weighted neighborhood sums of a matching numerical field.
    pub fn weighted_neighborhood_summation(self, values: &Tensor<D>) -> Result<Tensor<D>> {
        self.source
            .operation(values, kernel::Operation::WeightedSum)
    }
}
impl<D: FieldDomain> ResultWriter<&NeighborGraph<D>, NewObject> {
    /// Divides selected-weight sums by total degree, including unselected neighbors.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        selected: &Tensor<Boolean>,
    ) -> Result<Tensor<D>> {
        self.source
            .operation(selected, kernel::Operation::SelectedMean)
    }
}
impl<D: NumericDomain> ResultWriter<&NeighborGraphState<D>, NewObject> {
    /// Sums selected weights using the immutable, admitted graph cache.
    pub fn selected_neighborhood_summation(
        self,
        selected: &TensorState<Boolean>,
    ) -> Result<TensorState<D>> {
        self.source
            .operation(selected, kernel::Operation::SelectedSum)
    }
    /// Reuses the graph cache for weighted field sums, preserving the field's representation.
    pub fn weighted_neighborhood_summation(
        self,
        values: &TensorState<D>,
    ) -> Result<TensorState<D>> {
        self.source
            .operation(values, kernel::Operation::WeightedSum)
    }
}
impl<D: FieldDomain> ResultWriter<&NeighborGraphState<D>, NewObject> {
    /// Computes degree-normalized selected weights; isolated nodes yield zero.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        selected: &TensorState<Boolean>,
    ) -> Result<TensorState<D>> {
        self.source
            .operation(selected, kernel::Operation::SelectedMean)
    }
}
impl<D: NumericDomain> ResultWriter<&NeighborGraphState<D>, &mut TensorState<D>> {
    /// Publishes a complete checked selected sum into the destination's existing binding.
    pub fn selected_neighborhood_summation(self, selected: &TensorState<Boolean>) -> Result<()> {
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
    pub fn weighted_neighborhood_summation(self, values: &TensorState<D>) -> Result<()> {
        let result = self
            .source
            .operation(values, kernel::Operation::WeightedSum)?;
        self.destination.assign_result(&result)
    }
}
impl<D: FieldDomain> ResultWriter<&NeighborGraphState<D>, &mut TensorState<D>> {
    /// Publishes degree-normalized weights only after every neighborhood has succeeded.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        selected: &TensorState<Boolean>,
    ) -> Result<()> {
        let result = self
            .source
            .operation(selected, kernel::Operation::SelectedMean)?;
        self.destination.assign_result(&result)
    }
}
macro_rules! supplied {
    ($bound:path,$name:ident,$source:ty,$operation:ident) => {
        impl<D: $bound> ResultWriter<&NeighborGraph<D>, &mut Tensor<D>> {
            /// Defines a transactional retained graph assignment through the tensor destination boundary.
            pub fn $name(self, source: &$source) -> Result<crate::tensor::TensorUpdate<D>> {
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
    Tensor<Boolean>,
    SelectedSum
);
supplied!(
    NumericDomain,
    weighted_neighborhood_summation,
    Tensor<D>,
    WeightedSum
);
supplied!(
    FieldDomain,
    degree_normalized_selected_neighborhood_summation,
    Tensor<Boolean>,
    SelectedMean
);

impl<D: NumericDomain> NeighborGraphState<D> {
    /// Makes an independent Tensor copy of the immutable weights in their fixed representation.
    pub fn weight_values(&self) -> Result<TensorState<D>> {
        kernel::weight_tensor(&self.instance)
    }
    /// Explicitly clones into a new edge-weight representation; topology and indices are retained.
    pub fn try_clone_as<R: Representation>(&self) -> Result<NeighborGraphState<R::Domain>>
    where
        R::Domain: NumericDomain,
    {
        let weights = self.weight_values()?.try_clone_as::<R>()?;
        let metadata = self.instance.metadata();
        Ok(NeighborGraphState {
            instance: kernel::compile(&weights, self.nodes.clone(), metadata.edges)?,
            nodes: self.nodes.clone(),
            domain: PhantomData,
        })
    }
    /// Consumes on success; a failed conversion returns the unchanged graph owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<NeighborGraphState<R::Domain>, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: NumericDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
