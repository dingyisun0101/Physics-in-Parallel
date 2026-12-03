//! Ownership adapters preserve immutable graph topology and reuse checked operation boundaries.
use super::{NeighborGraph, NeighborGraphState};
use crate::{
    NewObject, Result, ResultWriter, WriteResultTo,
    domain::{Boolean, FieldDomain, NumericDomain},
    tensor::{Tensor, TensorState},
};
impl<D: NumericDomain> ResultWriter<&NeighborGraph<D>, NewObject> {
    /// Copies edge-weight initialization into an independent definition with identical topology.
    pub fn independent_copy(self) -> Result<NeighborGraph<D>> {
        Ok(NeighborGraph {
            nodes: self.source.nodes.clone(),
            edges: self.source.edges.clone(),
            weights: (&self.source.weights)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&NeighborGraphState<D>, NewObject> {
    /// Copies fixed native weights and independently rebuilds the immutable graph cache.
    pub fn independent_copy(self) -> Result<NeighborGraphState<D>> {
        let weights = self.source.weight_values()?;
        let metadata = self.source.instance.metadata();
        Ok(NeighborGraphState {
            nodes: self.source.nodes.clone(),
            domain: std::marker::PhantomData,
            instance: super::kernel::compile(&weights, self.source.nodes.clone(), metadata.edges)?,
        })
    }
}

impl<D: NumericDomain, Destination> WriteResultTo<Destination> for NeighborGraph<D> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl<D: NumericDomain> ResultWriter<NeighborGraph<D>, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn selected_neighborhood_summation(
        self,
        values: &Tensor<Boolean>,
    ) -> std::result::Result<Tensor<D>, Box<crate::OperationFailure<NeighborGraph<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: NumericDomain> ResultWriter<NeighborGraph<D>, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn weighted_neighborhood_summation(
        self,
        values: &Tensor<D>,
    ) -> std::result::Result<Tensor<D>, Box<crate::OperationFailure<NeighborGraph<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .weighted_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: FieldDomain> ResultWriter<NeighborGraph<D>, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        values: &Tensor<Boolean>,
    ) -> std::result::Result<Tensor<D>, Box<crate::OperationFailure<NeighborGraph<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .degree_normalized_selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: NumericDomain, Destination> WriteResultTo<Destination> for NeighborGraphState<D> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl<D: NumericDomain> ResultWriter<NeighborGraphState<D>, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn selected_neighborhood_summation(
        self,
        values: &TensorState<Boolean>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<NeighborGraphState<D>>>>
    {
        (&self.source)
            .write_result_to(NewObject)
            .selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: NumericDomain> ResultWriter<NeighborGraphState<D>, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn weighted_neighborhood_summation(
        self,
        values: &TensorState<D>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<NeighborGraphState<D>>>>
    {
        (&self.source)
            .write_result_to(NewObject)
            .weighted_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: FieldDomain> ResultWriter<NeighborGraphState<D>, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        values: &TensorState<Boolean>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<NeighborGraphState<D>>>>
    {
        (&self.source)
            .write_result_to(NewObject)
            .degree_normalized_selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
