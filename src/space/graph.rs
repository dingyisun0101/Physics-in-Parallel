//! Prepared undirected neighborhoods, independent of model and payload storage.
use crate::math::Scalar;
use crate::threading::for_each_chunk_mut;
use std::collections::HashSet;

/// Invalid topology, weight conversion or observation layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    InvalidEdge {
        edge: usize,
        nodes: [usize; 2],
        node_count: usize,
    },
    DuplicateEdge {
        nodes: [usize; 2],
    },
    Layout {
        expected: usize,
        input: usize,
        output: usize,
    },
    DegreeOutOfRange {
        node: usize,
    },
}
impl core::fmt::Display for GraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidEdge {
                edge,
                nodes,
                node_count,
            } => write!(
                f,
                "edge {edge} has invalid endpoints {nodes:?} for {node_count} nodes"
            ),
            Self::DuplicateEdge { nodes } => write!(f, "graph contains duplicate edge {nodes:?}"),
            Self::Layout {
                expected,
                input,
                output,
            } => write!(
                f,
                "graph requires {expected} input and output values; received {input} and {output}"
            ),
            Self::DegreeOutOfRange { node } => write!(
                f,
                "node {node} degree cannot be represented by the normalization scalar"
            ),
        }
    }
}
impl std::error::Error for GraphError {}

/// Fixed simple undirected graph compiled into contiguous neighborhood rows.
///
/// Node IDs stay unchanged. Each row retains the supplied edge order, including
/// floating-point addition order. Construction allocates; reductions reuse output
/// and use the caller's pool. Weights use ordinary `Scalar` arithmetic.
#[derive(Clone, Debug)]
pub struct NeighborGraph<W: Scalar = f64> {
    edges: Vec<([usize; 2], W)>,
    offsets: Vec<usize>,
    neighbors: Vec<usize>,
    weights: Vec<W>,
    divisors: Vec<W>,
    invalid_divisor: Option<usize>,
}
impl<W: Scalar> NeighborGraph<W> {
    /// Creates a converted graph, rebuilding cached normalization once.
    pub fn try_cast<V: Scalar>(self) -> Result<NeighborGraph<V>, crate::math::ScalarCastError> {
        self.try_clone_as()
    }
    /// Clones topology and converted weights, retaining edge addition order.
    pub fn try_clone_as<V: Scalar>(
        &self,
    ) -> Result<NeighborGraph<V>, crate::math::ScalarCastError> {
        let edges = self
            .edges
            .iter()
            .map(|&(nodes, weight)| Ok((nodes, weight.try_cast()?)))
            .collect::<Result<Vec<_>, crate::math::ScalarCastError>>()?;
        Ok(NeighborGraph::new(self.node_count(), edges).expect("existing valid simple topology"))
    }
    /// Compiles `(endpoints, weight)` pairs, rejecting self, duplicate and invalid edges.
    /// Endpoint orientation is immaterial; input order is retained within rows.
    /// Degree conversion is checked once here; only degree-normalized operations
    /// require that every divisor fit W. Summation remains available otherwise.
    pub fn new(
        node_count: usize,
        edges: impl IntoIterator<Item = ([usize; 2], W)>,
    ) -> Result<Self, GraphError> {
        let edges: Vec<_> = edges.into_iter().collect();
        let mut seen = HashSet::with_capacity(edges.len());
        let mut degrees = vec![0_usize; node_count];
        for (edge, &([i, j], _)) in edges.iter().enumerate() {
            if i == j || i >= node_count || j >= node_count {
                return Err(GraphError::InvalidEdge {
                    edge,
                    nodes: [i, j],
                    node_count,
                });
            }
            let nodes = [i.min(j), i.max(j)];
            if !seen.insert(nodes) {
                return Err(GraphError::DuplicateEdge { nodes });
            }
            degrees[i] += 1;
            degrees[j] += 1;
        }
        let mut invalid_divisor = None;
        let divisors = degrees
            .iter()
            .enumerate()
            .map(|(node, &degree)| {
                degree.try_cast().unwrap_or_else(|_| {
                    invalid_divisor.get_or_insert(node);
                    W::zero()
                })
            })
            .collect();
        let mut offsets = Vec::with_capacity(node_count + 1);
        offsets.push(0);
        for degree in &degrees {
            offsets.push(offsets.last().unwrap() + degree);
        }
        let mut cursor = offsets[..node_count].to_vec();
        let mut neighbors = vec![0; edges.len() * 2];
        let mut weights = vec![W::zero(); neighbors.len()];
        for &([i, j], weight) in &edges {
            for (node, neighbor) in [(i, j), (j, i)] {
                let index = cursor[node];
                neighbors[index] = neighbor;
                weights[index] = weight;
                cursor[node] += 1;
            }
        }
        Ok(Self {
            edges,
            offsets,
            neighbors,
            weights,
            divisors,
            invalid_divisor,
        })
    }
    /// Number of nodes, including isolated nodes.
    pub fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Number of undirected edges, counting each pair once.
    pub fn edge_count(&self) -> usize {
        self.neighbors.len() / 2
    }
    /// Number of incident edges, or None for an invalid node ID.
    pub fn degree(&self, node: usize) -> Option<usize> {
        (node < self.node_count()).then(|| self.offsets[node + 1] - self.offsets[node])
    }
    fn check(&self, input: usize, output: usize) -> Result<(), GraphError> {
        if input != self.node_count() || output != self.node_count() {
            return Err(GraphError::Layout {
                expected: self.node_count(),
                input,
                output,
            });
        }
        Ok(())
    }
    /// Sums incident weights for neighbors selected by a model-owned predicate.
    /// Unselected neighbors are skipped; isolates produce zero.
    /// The predicate must be pure; visits may execute in parallel.
    pub fn sum_selected_into<S: Sync>(
        &self,
        states: &[S],
        output: &mut [W],
        selected: impl Fn(&S) -> bool + Sync,
    ) -> Result<(), GraphError> {
        self.reduce_selected(states, output, selected, false)
    }
    /// Sums selected weights then divides by the total number of neighbors.
    /// This is degree normalization, not normalization by selected count or
    /// weight sum. Isolates produce zero; integer W uses integer division.
    pub fn mean_selected_into<S: Sync>(
        &self,
        states: &[S],
        output: &mut [W],
        selected: impl Fn(&S) -> bool + Sync,
    ) -> Result<(), GraphError> {
        self.reduce_selected(states, output, selected, true)
    }
    fn reduce_selected<S: Sync>(
        &self,
        states: &[S],
        output: &mut [W],
        selected: impl Fn(&S) -> bool + Sync,
        normalize: bool,
    ) -> Result<(), GraphError> {
        self.check(states.len(), output.len())?;
        if normalize && let Some(node) = self.invalid_divisor {
            return Err(GraphError::DegreeOutOfRange { node });
        }
        // Preserve the original paired scatter loop for serial execution. Row
        // traversal adds indirection that does not pay off without parallelism.
        if self.node_count() < crate::threading::MIN_PARALLEL_ELEMENTS
            || crate::threading::max_threads()
                .unwrap_or(usize::MAX)
                .min(rayon::current_num_threads())
                == 1
        {
            output.fill(W::zero());
            for &([i, j], weight) in &self.edges {
                if selected(&states[j]) {
                    output[i] = output[i] + weight;
                }
                if selected(&states[i]) {
                    output[j] = output[j] + weight;
                }
            }
            if normalize {
                for (node, value) in output.iter_mut().enumerate() {
                    if self.offsets[node] != self.offsets[node + 1] {
                        *value = *value / self.divisors[node];
                    }
                }
            }
            return Ok(());
        }
        for_each_chunk_mut(output, 1, |start, chunk| {
            for (offset, out) in chunk.iter_mut().enumerate() {
                let node = start + offset;
                let mut sum = W::zero();
                for index in self.offsets[node]..self.offsets[node + 1] {
                    if selected(&states[self.neighbors[index]]) {
                        sum = sum + self.weights[index];
                    }
                }
                *out = if normalize && self.offsets[node] != self.offsets[node + 1] {
                    sum / self.divisors[node]
                } else {
                    sum
                };
            }
        });
        Ok(())
    }
    /// Computes the weighted neighborhood sum of a numerical field.
    pub fn weighted_sum_into(&self, values: &[W], output: &mut [W]) -> Result<(), GraphError> {
        self.check(values.len(), output.len())?;
        for_each_chunk_mut(output, 1, |start, chunk| {
            for (offset, out) in chunk.iter_mut().enumerate() {
                let node = start + offset;
                let mut sum = W::zero();
                for i in self.offsets[node]..self.offsets[node + 1] {
                    sum = sum + self.weights[i] * values[self.neighbors[i]];
                }
                *out = sum;
            }
        });
        Ok(())
    }
}
