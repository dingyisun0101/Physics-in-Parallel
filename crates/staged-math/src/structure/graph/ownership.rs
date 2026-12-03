//! Ownership adapters preserve immutable graph topology and reuse checked operation boundaries.
use super::{NeighborGraph, NeighborGraphState};
use crate::{
    NewObject, Result, ResultWriter, WriteResultTo,
    tensor::{Tensor, TensorState},
};
impl ResultWriter<&NeighborGraph, NewObject> {
    /// Copies edge-weight initialization into an independent definition with identical topology.
    pub fn independent_copy(self) -> Result<NeighborGraph> {
        Ok(NeighborGraph {
            nodes: self.source.nodes.clone(),
            edges: self.source.edges.clone(),
            weights: (&self.source.weights)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
impl ResultWriter<&NeighborGraphState, NewObject> {
    /// Copies fixed native weights and independently rebuilds the immutable graph cache.
    pub fn independent_copy(self) -> Result<NeighborGraphState> {
        let weights = self.source.weight_values()?;
        let metadata = self.source.instance.metadata();
        Ok(NeighborGraphState {
            nodes: self.source.nodes.clone(),
            instance: super::kernel::compile(&weights, self.source.nodes.clone(), metadata.edges)?,
        })
    }
}

impl<Destination> WriteResultTo<Destination> for NeighborGraph {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl ResultWriter<NeighborGraph, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn selected_neighborhood_summation(
        self,
        values: &Tensor,
    ) -> std::result::Result<Tensor, Box<crate::OperationFailure<NeighborGraph>>> {
        (&self.source)
            .write_result_to(NewObject)
            .selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<NeighborGraph, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn weighted_neighborhood_summation(
        self,
        values: &Tensor,
    ) -> std::result::Result<Tensor, Box<crate::OperationFailure<NeighborGraph>>> {
        (&self.source)
            .write_result_to(NewObject)
            .weighted_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<NeighborGraph, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        values: &Tensor,
    ) -> std::result::Result<Tensor, Box<crate::OperationFailure<NeighborGraph>>> {
        (&self.source)
            .write_result_to(NewObject)
            .degree_normalized_selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<Destination> WriteResultTo<Destination> for NeighborGraphState {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl ResultWriter<NeighborGraphState, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn selected_neighborhood_summation(
        self,
        values: &TensorState,
    ) -> std::result::Result<TensorState, Box<crate::OperationFailure<NeighborGraphState>>> {
        (&self.source)
            .write_result_to(NewObject)
            .selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<NeighborGraphState, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn weighted_neighborhood_summation(
        self,
        values: &TensorState,
    ) -> std::result::Result<TensorState, Box<crate::OperationFailure<NeighborGraphState>>> {
        (&self.source)
            .write_result_to(NewObject)
            .weighted_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<NeighborGraphState, NewObject> {
    /// Consumes the graph on success; errors return the unchanged graph owner.
    pub fn degree_normalized_selected_neighborhood_summation(
        self,
        values: &TensorState,
    ) -> std::result::Result<TensorState, Box<crate::OperationFailure<NeighborGraphState>>> {
        (&self.source)
            .write_result_to(NewObject)
            .degree_normalized_selected_neighborhood_summation(values)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
