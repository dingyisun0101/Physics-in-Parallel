//! CPU graph caches are opaque compute values; no backend handle reaches the public facade.
use super::{GraphWeight, NativeNeighborGraph};
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    preparation::{
        KernelElement as Element, execution_error, kernel_failure as failure,
        runtime::ResidentStorage,
        value::{ObjectMetadata, ResidentValue},
    },
    scalar::{ComplexValue, IntegerBounds},
    tensor::TensorState,
};
use staged_compute::{HostAllocation, Instance, KernelContext, Value};
use std::{any::Any, collections::HashSet, sync::Arc};

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub(super) enum Operation {
    SelectedSum,
    SelectedMean,
    WeightedSum,
}
impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::SelectedSum => "selected neighborhood summation",
            Self::SelectedMean => "degree-normalized selected neighborhood summation",
            Self::WeightedSum => "weighted neighborhood summation",
        }
    }
}
pub(super) fn validate_topology(nodes: usize, edges: &[[usize; 2]]) -> Result<()> {
    let mut seen = HashSet::with_capacity(edges.len());
    for (entry, &[left, right]) in edges.iter().enumerate() {
        if left == right || left >= nodes || right >= nodes {
            return Err(Error::new(
                ErrorKind::Indices,
                format!(
                    "edge {} has invalid native endpoints [{left}, {right}] for {nodes} nodes",
                    entry + 1
                ),
            ));
        }
        if !seen.insert([left.min(right), left.max(right)]) {
            return Err(Error::new(
                ErrorKind::Indices,
                format!("duplicate undirected edge [{left}, {right}]"),
            ));
        }
    }
    Ok(())
}
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GraphMetadata {
    pub(super) weights: ObjectMetadata,
    pub(super) nodes: Axis,
    pub(super) edges: Arc<[[usize; 2]]>,
}
pub(super) struct GraphValue {
    metadata: GraphMetadata,
    payload: Box<dyn GraphPayload>,
}

/// Observes edge weights from the compiled cache without rebuilding its topology.
pub(super) fn observe_weights(
    instance: &Instance<GraphValue>,
) -> Result<crate::preparation::value::NativeObservation> {
    instance
        .observe_with(WeightsObservation)
        .map_err(execution_error)
}
struct WeightsObservation;
impl staged_compute::Observation<GraphValue> for WeightsObservation {
    type Output = crate::preparation::value::NativeObservation;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        graph: &GraphValue,
    ) -> staged_compute::Result<Self::Output> {
        let metadata = graph.metadata.weights.clone();
        let weights = graph.payload.weights(context, &metadata)?;
        Ok(crate::preparation::value::NativeObservation {
            metadata,
            values: weights.snapshot(context)?,
        })
    }
}
impl Value for GraphValue {
    type Metadata = GraphMetadata;
    type Snapshot = ();
    fn metadata(&self) -> GraphMetadata {
        self.metadata.clone()
    }
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
    fn observe(&self, _: &KernelContext<'_>) -> staged_compute::Result<()> {
        Ok(())
    }
}
trait GraphPayload: Send + Sync {
    fn apply(
        &self,
        context: &KernelContext<'_>,
        source: &ResidentValue,
        output: &ObjectMetadata,
        operation: Operation,
    ) -> staged_compute::Result<ResidentStorage>;
    fn native<'a>(&'a self, context: &KernelContext<'_>) -> staged_compute::Result<&'a dyn Any>;
    fn weights(
        &self,
        context: &KernelContext<'_>,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<ResidentStorage>;
}
struct Native<R: GraphWeight> {
    owner: Arc<HostAllocation<NativeNeighborGraph<R>>>,
    #[cfg(feature = "cuda")]
    device_weights: Option<ResidentValue>,
    #[cfg(feature = "cuda")]
    device_metadata: Option<GraphMetadata>,
    #[cfg(feature = "cuda")]
    device_kernels: std::sync::Mutex<std::collections::HashMap<Operation, Arc<PreparedPrimitive>>>,
}
fn sizes<R>(nodes: usize, edges: usize) -> Result<(usize, usize)> {
    let integer = size_of::<usize>();
    let weight = size_of::<R>();
    let edge_bytes = size_of::<([usize; 2], R)>() + 2 * integer + 2 * weight;
    let cache = edges
        .checked_mul(edge_bytes)
        .and_then(|bytes| {
            nodes
                .checked_mul(integer + weight)
                .and_then(|nodes| bytes.checked_add(nodes))
        })
        .and_then(|bytes| bytes.checked_add(integer))
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "graph cache payload overflows metadata",
            )
        })?;
    let scratch = edges
        .checked_mul(6 * integer)
        .and_then(|bytes| {
            nodes
                .checked_mul(3 * integer)
                .and_then(|nodes| bytes.checked_add(nodes))
        })
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "graph construction workspace overflows metadata",
            )
        })?;
    // Worst-case admitted equal-weight prefix cache: distinct degree rows occupy
    // at most 2E+N entries, plus the longest sum row and Vec metadata per degree.
    let extra = edges
        .checked_mul(2)
        .and_then(|entries| entries.checked_add(nodes.checked_mul(2)?))
        .and_then(|entries| entries.checked_add(1))
        .and_then(|entries| entries.checked_mul(weight))
        .and_then(|bytes| {
            nodes
                .checked_add(1)
                .and_then(|rows| rows.checked_mul(size_of::<Vec<R>>()))
                .and_then(|rows| bytes.checked_add(rows))
        })
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "graph prefix cache payload overflows metadata",
            )
        })?;
    let cache = cache.checked_add(extra).ok_or_else(|| {
        Error::new(
            ErrorKind::Overflow,
            "graph cache and prefix allowance overflows metadata",
        )
    })?;
    Ok((cache, scratch))
}
fn build<R: Element + GraphWeight>(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &GraphMetadata,
) -> staged_compute::Result<GraphValue> {
    let values = source.storage.read::<R>(context)?;
    let (bytes, workspace) =
        sizes::<R>(metadata.nodes.len(), metadata.edges.len()).map_err(failure)?;
    let owner = crate::preparation::host_allocation(context, bytes, || {
        let _scratch = crate::preparation::host_allocation(context, workspace, || Ok(()))?;
        NativeNeighborGraph::new(
            metadata.nodes.len(),
            metadata
                .edges
                .iter()
                .enumerate()
                .map(|(entry, &nodes)| (nodes, values.get(entry))),
        )
        .map_err(failure)
    })?;
    #[cfg(feature = "cuda")]
    let device_weights = if context.gpu_capabilities().is_some()
        && source.metadata.storage == crate::object::Storage::Dense
        && [
            "f32",
            "f64",
            std::any::type_name::<ComplexValue<f32>>(),
            std::any::type_name::<ComplexValue<f64>>(),
        ]
        .contains(&source.metadata.representation)
    {
        let copy = crate::preparation::CopyPrimitive
            .prepare(&source.metadata, std::slice::from_ref(&source.metadata))
            .map_err(failure)?;
        Some(ResidentValue {
            metadata: source.metadata.clone(),
            storage: copy(context, &[source])?,
        })
    } else {
        None
    };
    Ok(GraphValue {
        metadata: metadata.clone(),
        payload: Box::new(Native::<R> {
            owner: Arc::new(owner),
            #[cfg(feature = "cuda")]
            device_weights,
            #[cfg(feature = "cuda")]
            device_metadata: context.gpu_capabilities().map(|_| metadata.clone()),
            #[cfg(feature = "cuda")]
            device_kernels: std::sync::Mutex::new(std::collections::HashMap::new()),
        }),
    })
}
pub(super) fn compile(
    source: &TensorState,
    nodes: Axis,
    edges: Arc<[[usize; 2]]>,
) -> Result<Instance<GraphValue>> {
    let metadata = GraphMetadata {
        weights: source.bound_metadata().clone(),
        nodes,
        edges,
    };

    macro_rules! select {($($native:ty),*)=>{$(if metadata.weights.representation==std::any::type_name::<$native>() {
        return source.instance()?.derive(metadata.clone(),move|context,value|build::<$native>(context,value,&metadata)).map_err(execution_error);
    })*};}
    select!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>
    );
    Err(Error::new(
        ErrorKind::Domain,
        "unregistered numeric graph weight",
    ))
}
impl<R: Element + GraphWeight> GraphPayload for Native<R> {
    fn native<'a>(&'a self, context: &KernelContext<'_>) -> staged_compute::Result<&'a dyn Any> {
        Ok(context.host(&self.owner)?)
    }
    fn weights(
        &self,
        context: &KernelContext<'_>,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<ResidentStorage> {
        let graph = context.host(&self.owner)?;
        crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
            Ok(graph.edges()[ordinal].1)
        })
    }
    fn apply(
        &self,
        context: &KernelContext<'_>,
        source: &ResidentValue,
        output: &ObjectMetadata,
        operation: Operation,
    ) -> staged_compute::Result<ResidentStorage> {
        #[cfg(feature = "cuda")]
        if let (Some(weights), Some(metadata)) = (&self.device_weights, &self.device_metadata) {
            let kernel = {
                let mut kernels = self
                    .device_kernels
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let std::collections::hash_map::Entry::Vacant(e) = kernels.entry(operation) {
                    let inputs = [weights.metadata.clone(), source.metadata.clone()];
                    if let Some(gpu) = super::cuda::prepare(
                        output,
                        &inputs,
                        metadata.nodes.len(),
                        Arc::clone(&metadata.edges),
                        operation,
                    )
                    .map_err(failure)?
                    {
                        let owner = Arc::clone(&self.owner);
                        let expected = output.clone();
                        let cpu: PreparedPrimitive = Box::new(move |context, inputs| {
                            apply_native(&owner, context, inputs[1], &expected, operation)
                        });
                        e.insert(Arc::new(crate::preparation::device::select(
                            output, gpu, cpu,
                        )));
                    }
                }
                kernels.get(&operation).cloned()
            };
            if let Some(kernel) = kernel {
                return kernel(context, &[weights, source]);
            }
        }
        apply_native(&self.owner, context, source, output, operation)
    }
}
/// The original CPU cache path is shared by pure CPU and mixed fallback.
fn apply_native<R: Element + GraphWeight>(
    owner: &HostAllocation<NativeNeighborGraph<R>>,
    context: &KernelContext<'_>,
    source: &ResidentValue,
    output: &ObjectMetadata,
    operation: Operation,
) -> staged_compute::Result<ResidentStorage> {
    if output.storage != crate::tensor::Storage::Dense {
        let mut dense = output.clone();
        dense.storage = crate::tensor::Storage::Dense;
        let temporary = apply_native(owner, context, source, &dense, operation)?;
        let values = temporary.read::<R>(context)?;
        return crate::preparation::produce_values(
            context,
            output.storage,
            &output.axes,
            |ordinal| Ok(values.get(ordinal)),
        );
    }
    let graph = context.host(owner)?;
    if matches!(operation, Operation::WeightedSum) {
        let source = source.storage.read::<R>(context)?;
        let bytes = graph
            .node_count()
            .checked_mul(size_of::<R>())
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "graph workspace overflows metadata",
                ))
            })?;
        let bytes = bytes.checked_mul(2).ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "graph workspace overflows metadata",
            ))
        })?;
        let _scratch = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
        let packed;
        let values = if let Some(values) = source.contiguous() {
            values
        } else {
            packed = source.iter().collect::<Vec<_>>();
            &packed
        };
        return ResidentStorage::native::<R>(context, &output.axes, |output| {
            output.resize(graph.node_count(), R::zero());
            graph.weighted_sum_into(values, output).map_err(failure)
        });
    }
    let source = source.storage.read::<bool>(context)?;
    let bytes = graph
        .node_count()
        .checked_mul(size_of::<R>() + size_of::<bool>())
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "selected graph workspace overflows metadata",
            ))
        })?;
    let _scratch = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
    let packed;
    let values = if let Some(values) = source.contiguous() {
        values
    } else {
        packed = source.iter().collect::<Vec<_>>();
        &packed
    };
    ResidentStorage::native::<R>(context, &output.axes, |output| {
        output.resize(graph.node_count(), R::zero());
        graph
            .reduce_selected(
                values,
                output,
                |value| *value,
                matches!(operation, Operation::SelectedMean),
            )
            .map_err(failure)
    })
}
pub(super) fn apply(
    graph: &Instance<GraphValue>,
    source: &TensorState,
    operation: Operation,
) -> Result<TensorState> {
    let metadata = graph.metadata();
    if matches!(operation, Operation::WeightedSum)
        && metadata.weights.representation != source.representation_name()
    {
        return Err(Error::new(
            ErrorKind::Representation,
            "graph and field have different fixed representations; convert explicitly",
        ));
    }
    let mut output = metadata.weights.clone();
    output.axes = Arc::from([metadata.nodes]);
    output.storage = crate::tensor::Storage::Dense;
    output.integer_bounds = None;
    let expected = output.clone();
    let source = source.instance()?;
    graph
        .derive_with(&source, output, move |context, graph, source| {
            Ok(ResidentValue {
                metadata: expected.clone(),
                storage: graph.payload.apply(context, source, &expected, operation)?,
            })
        })
        .map(TensorState::from_instance)
        .map_err(execution_error)
}
struct CloneNative<R: GraphWeight>(std::marker::PhantomData<R>);
impl<R: GraphWeight> staged_compute::Observation<GraphValue> for CloneNative<R> {
    type Output = NativeNeighborGraph<R>;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        value: &GraphValue,
    ) -> staged_compute::Result<Self::Output> {
        let graph = value
            .payload
            .native(context)?
            .downcast_ref::<NativeNeighborGraph<R>>()
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Representation,
                    "native graph observation requires its exact bound representation",
                ))
            })?;
        let (bytes, scratch) =
            sizes::<R>(graph.node_count(), graph.edge_count()).map_err(failure)?;
        let total = bytes.checked_add(scratch).ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "native graph observation size overflows",
            ))
        })?;
        let _reservation = crate::preparation::host_allocation(context, total, || Ok(()))?;
        NativeNeighborGraph::new(graph.node_count(), graph.edges().iter().copied()).map_err(failure)
    }
}
pub(super) fn clone_native<R: GraphWeight>(
    graph: &Instance<GraphValue>,
) -> Result<NativeNeighborGraph<R>> {
    graph
        .observe_with(CloneNative::<R>(std::marker::PhantomData))
        .map_err(execution_error)
}
#[derive(Debug)]
pub(super) struct GraphPrimitive {
    nodes: Axis,
    edges: Arc<[[usize; 2]]>,
    operation: Operation,
    maximum_degree: usize,
}
impl GraphPrimitive {
    pub(super) fn new(nodes: Axis, edges: Arc<[[usize; 2]]>, operation: Operation) -> Self {
        let mut degrees = std::collections::HashMap::<usize, usize>::new();
        for &[left, right] in edges.iter() {
            *degrees.entry(left).or_default() += 1;
            *degrees.entry(right).or_default() += 1;
        }
        Self {
            nodes,
            edges,
            operation,
            maximum_degree: degrees.into_values().max().unwrap_or(0),
        }
    }
}
impl Primitive for GraphPrimitive {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::prepare(
            output,
            inputs,
            self.nodes.len(),
            Arc::clone(&self.edges),
            self.operation,
        )
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        if matches!(self.operation, Operation::SelectedMean) {
            crate::domain::DomainSet::FIELD
        } else {
            crate::domain::DomainSet::NUMERIC
        }
    }
    fn operand_domains(&self, operand: usize) -> crate::domain::DomainSet {
        if operand == 1 && !matches!(self.operation, Operation::WeightedSum) {
            crate::domain::DomainKind::Boolean.admissible()
        } else {
            self.result_domains()
        }
    }
    fn name(&self) -> &'static str {
        self.operation.name()
    }
    fn binding(&self) -> BindingRelation {
        if matches!(self.operation, Operation::WeightedSum) {
            BindingRelation::SameRepresentation
        } else {
            BindingRelation::InputRepresentation(0)
        }
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        let bounds = if matches!(self.operation, Operation::WeightedSum) {
            inputs[0]?.binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)?
        } else {
            inputs[0]?
        };
        bounds.summation(self.maximum_degree)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2
            || output.representation != inputs[0].representation
            || inputs[0].axes.len() != 1
            || inputs[0].axes[0].len() != self.edges.len()
        {
            return Err(Error::new(
                ErrorKind::Representation,
                "graph operation requires its fixed edge-weight representation and cardinality",
            ));
        }
        crate::domain::compatible_axes(std::slice::from_ref(&self.nodes), &inputs[1].axes)?;
        if !matches!(self.operation, Operation::WeightedSum) && inputs[1].representation != "bool" {
            return Err(Error::new(
                ErrorKind::Domain,
                "selected graph operations require a Boolean field",
            ));
        }
        let metadata = GraphMetadata {
            nodes: self.nodes.clone(),
            edges: Arc::clone(&self.edges),
            weights: inputs[0].clone(),
        };
        let output = output.clone();
        let operation = self.operation;
        macro_rules! select {($($native:ty),*)=>{$(if output.representation==std::any::type_name::<$native>() {return Ok(Box::new(move|context,inputs| {
            let graph=build::<$native>(context,inputs[0],&metadata)?;
            graph.payload.apply(context,inputs[1],&output,operation)
        }));})*};}
        select!(
            i8,
            i16,
            i32,
            i64,
            i128,
            isize,
            u8,
            u16,
            u32,
            u64,
            u128,
            usize,
            f32,
            f64,
            ComplexValue<f32>,
            ComplexValue<f64>
        );
        Err(Error::new(
            ErrorKind::Domain,
            "unregistered graph reduction representation",
        ))
    }
}

/// A graph's immutable weights can be copied or converted without exposing its cache.
pub(super) fn weight_tensor(graph: &Instance<GraphValue>) -> Result<TensorState> {
    let metadata = graph.metadata().weights;
    let expected = metadata.clone();
    graph
        .derive(metadata, move |context, graph| {
            Ok(ResidentValue {
                metadata: expected.clone(),
                storage: graph.payload.weights(context, &expected)?,
            })
        })
        .map(TensorState::from_instance)
        .map_err(execution_error)
}

#[cfg(all(test, feature = "cuda"))]
#[path = "cuda/tests.rs"]
mod cuda_tests;
