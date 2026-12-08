//! Canonical topology and weights exclude adjacency caches, pointers and executable definitions.
use super::{NeighborGraph, NeighborGraphState, kernel};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, DomainSet},
    input::EncodedObject,
    scalar::Representation,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
    tensor::Tensor,
};

/// Endpoints are fixed-width internal ordinals; public mathematical labels reside in the node axis.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    nodes: Axis,
    edges: Vec<[u64; 2]>,
}

impl crate::execution::InputSchemaObject for NeighborGraph {
    fn input_descriptor(&self) -> Result<crate::execution::InputDescriptor> {
        let edges = self
            .edges
            .iter()
            .map(|&[left, right]| {
                Ok([
                    u64::try_from(left).map_err(|_| endpoint_capacity())?,
                    u64::try_from(right).map_err(|_| endpoint_capacity())?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(crate::execution::InputDescriptor {
            role: "neighbor_graph".into(),
            metadata: serde_json::to_value(Descriptor {
                // Display names do not identify a model input or change its graph.
                nodes: self.nodes.without_name(),
                edges,
            })
            .map_err(|error| {
                Error::new(
                    ErrorKind::Domain,
                    format!("describe model graph topology: {error}"),
                )
            })?,
        })
    }
    fn encode_input(observation: crate::tensor::TensorObservation) -> Result<EncodedObject> {
        observation.encoded_object()
    }
}

/// Checks the complete structural role before constructing a deferred numerical source.
fn restore(record: Record, convert: fn(&EncodedObject) -> Result<Tensor>) -> Result<NeighborGraph> {
    let (descriptor, mut objects): (Descriptor, _) = record.into_described("neighbor_graph", 1)?;
    let edges = descriptor
        .edges
        .into_iter()
        .map(|[left, right]| {
            Ok([
                usize::try_from(left).map_err(|_| endpoint_capacity())?,
                usize::try_from(right).map_err(|_| endpoint_capacity())?,
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    kernel::validate_topology(descriptor.nodes.len(), &edges)?;
    let weights = convert(&objects.pop().expect("checked graph weight payload"))?;
    if weights.axes().len() != 1 || weights.axes()[0].len() != edges.len() {
        return Err(Error::new(
            ErrorKind::Indices,
            "canonical graph requires one weight axis with exactly one entry per edge",
        ));
    }
    // Canonical loading must preserve the constructor's one-based edge-index invariant.
    crate::domain::compatible_axes(&[Axis::with_length(edges.len())?], weights.axes())?;
    Ok(NeighborGraph {
        nodes: descriptor.nodes,
        edges: edges.into(),
        weights: Tensor::from_definition(weights.definition.with_domains(DomainSet::NUMERIC)?),
    })
}

/// Portable files cannot silently truncate an endpoint on a narrower host.
fn endpoint_capacity() -> Error {
    Error::new(
        ErrorKind::Overflow,
        "graph endpoint exceeds the canonical format or this platform's capacity",
    )
}

impl NeighborGraph {
    /// Prepares current weights and declared topology from this materialized identity.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            let observed = crate::execution::observe_object(self)?;
            snapshot(
                &self.nodes,
                &self.edges,
                crate::input::encode_object(&observed.values, &observed.metadata)?,
            )
        })
    }
    /// Prepares a canonical topology/weight read; weights and adjacency instantiate through compute later.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(record, EncodedObject::tensor_definition)
        })
    }
}
impl NeighborGraphState {
    /// Prepares saving exact weights and ordered topology; cached adjacency is rebuilt on loading.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            let metadata = self.instance.metadata();
            snapshot(
                &metadata.nodes,
                &metadata.edges,
                self.weight_values()?.encoded_object()?,
            )
        })
    }
}

/// One topology encoder preserves identical canonical bytes for both ownership paths.
fn snapshot(nodes: &Axis, edges: &[[usize; 2]], weights: EncodedObject) -> Result<Record> {
    let edges = edges
        .iter()
        .map(|&[left, right]| {
            Ok([
                u64::try_from(left).map_err(|_| endpoint_capacity())?,
                u64::try_from(right).map_err(|_| endpoint_capacity())?,
            ])
        })
        .collect::<Result<_>>()?;
    Record::described(
        "neighbor_graph",
        &Descriptor {
            nodes: nodes.clone(),
            edges,
        },
        vec![weights],
    )
}
impl PreparedDeserialization<'_, NeighborGraph> {
    /// Chooses one explicit new-weight conversion while preserving topology, index order and storage.
    pub fn with_conversion_to<R: Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(record, EncodedObject::converted_tensor_definition::<R>)
        })
    }
    /// Requires exact weight round trips before building an independently admitted graph cache.
    pub fn with_exact_conversion_to<R: Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                EncodedObject::exactly_converted_tensor_definition::<R>,
            )
        })
    }
}
