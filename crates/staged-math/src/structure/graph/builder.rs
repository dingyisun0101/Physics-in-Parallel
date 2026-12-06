//! Mathematical topology is declared independently from its edge-weight recipe.
use super::{NeighborGraph, kernel};
use crate::{
    Result,
    domain::{Axis, DomainSet, Index},
    tensor::Tensor,
};
use std::sync::Arc;

/// Unfilled graph signature with optional node labels and ordered, validated undirected edges.
/// Starting with no edges defines isolated nodes; no numerical representation is selected here.
#[derive(Debug)]
pub(super) struct NeighborGraphBuilder {
    nodes: Axis,
    edges: Arc<[[usize; 2]]>,
}
impl NeighborGraphBuilder {
    pub(super) fn new(nodes: Axis) -> Self {
        Self {
            nodes,
            edges: Arc::from([]),
        }
    }
    /// Replaces the edge set using mathematical node indices; rejects loops, duplicates and unknown endpoints.
    /// Supplied orientation and edge order remain fixed for deterministic numerical reductions.
    pub(super) fn with_edges<I: Into<Index>>(
        self,
        edges: impl IntoIterator<Item = [I; 2]>,
    ) -> Result<Self> {
        let edges = edges
            .into_iter()
            .map(|[left, right]| {
                Ok([
                    self.nodes.index_set().position(&left.into())?,
                    self.nodes.index_set().position(&right.into())?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        self.with_ordinal_edges(edges)
    }
    /// Only the explicitly native constructor bypasses mathematical endpoint lookup.
    pub(super) fn with_ordinal_edges(
        mut self,
        edges: impl IntoIterator<Item = [usize; 2]>,
    ) -> Result<Self> {
        let edges = edges.into_iter().collect::<Vec<_>>();
        kernel::validate_topology(self.nodes.len(), &edges)?;
        self.edges = edges.into();
        Ok(self)
    }
    /// Recipes use one-based edge indices, in the supplied order, independently of node labels.
    fn weight_axis(&self) -> Result<Axis> {
        Axis::with_length(self.edges.len())?.with_name("edge")
    }
    /// Attaches a deferred edge-weight recipe; no numbers are filled and no cache is built.
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn with_initializer(
        self,
        initializer: impl crate::initialization::InitializerRecipe<Tensor>,
    ) -> Result<NeighborGraph> {
        let weights = Tensor::from_initializer([self.weight_axis()?], initializer)?;
        self.finish(weights)
    }
    /// Declares edge weights to supply later through `with_initializer` or `prepare_from`.
    pub(super) fn declare(self) -> Result<NeighborGraph> {
        let weights = Tensor::declare([self.weight_axis()?])?;
        self.finish(weights)
    }
    /// Both completion routes impose the same numeric-domain rule without changing source identity.
    fn finish(self, weights: Tensor) -> Result<NeighborGraph> {
        Ok(NeighborGraph {
            nodes: self.nodes,
            edges: self.edges,
            weights: Tensor::from_definition(weights.definition.with_domains(DomainSet::NUMERIC)?),
        })
    }
}
