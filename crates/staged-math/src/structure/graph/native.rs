//! Native graph interoperability retains edge order and proves safe selected reductions once.
use crate::{
    Error, ErrorKind, Result,
    scalar::{ExplicitConversion, Representation, ScalarArithmetic},
};
use num_traits::{Num, NumCast};
use std::collections::HashSet;

/// Supported fixed native edge weight. Integer sums and field means have separate contracts.
/// Graph definitions using tensors may defer this representation until initialization.
pub trait GraphWeight: Representation + ScalarArithmetic + Num + NumCast + sealed::Weight {}
mod sealed {
    use super::*;
    pub trait Weight: Sized {
        const REAL_DIVISION_SAFE: bool;
        fn normalized(value: Self, degree: Self) -> Result<Self>;
        fn bounded(values: &[Self]) -> bool;
    }
    fn bounded<R: crate::preparation::KernelElement>(values: &[R]) -> bool {
        let Ok(zero) = R::parse_literal("0") else {
            return false;
        };
        let mut sum = R::singleton(zero);
        for &value in values {
            let mut interval = R::singleton(zero);
            R::include(&mut interval, value);
            let Some(next) = R::addition_bounds(sum, interval) else {
                return false;
            };
            sum = next;
        }
        true
    }
    macro_rules! weights {($safe:expr,$divide:ident; $($native:ty),*)=>{$(
        impl Weight for $native {const REAL_DIVISION_SAFE:bool=$safe; fn normalized(value:Self,degree:Self)->Result<Self>{$divide(value,degree)} fn bounded(values:&[Self])->bool{bounded(values)}}
        impl GraphWeight for $native {}
    )*};}
    fn field_division<R: crate::scalar::ScalarDivision>(value: R, degree: R) -> Result<R> {
        value.division(degree)
    }
    fn integer_division<R>(_: R, _: R) -> Result<R> {
        Err(Error::new(
            ErrorKind::Domain,
            "a mathematical mean requires an explicit field domain",
        ))
    }
    weights!(true,field_division; f32,f64);
    weights!(false,integer_division; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize);
    weights!(false,field_division;
        crate::scalar::ComplexValue<f32>,crate::scalar::ComplexValue<f64>);
}

/// A native simple undirected graph for applications that already own represented values.
/// Node ordinals belong to the native interchange boundary; mathematical definitions use axes.
/// Weights bind once. Selected reductions reuse destinations without allocating when the
/// constructor proves every selected row sum finite and representable.
#[derive(Clone, Debug)]
pub struct NativeNeighborGraph<W: GraphWeight = f32> {
    edges: Vec<([usize; 2], W)>,
    offsets: Vec<usize>,
    neighbors: Vec<usize>,
    weights: Vec<W>,
    divisors: Vec<W>,
    invalid_divisor: Option<usize>,
    bounded: bool,
    homogeneous: Option<Homogeneous<W>>,
}
/// Equal edge weights admit exact prefix tables: k selected neighbors perform the
/// same k ordered additions, and degree normalization can be cached once.
#[derive(Clone, Debug)]
struct Homogeneous<W> {
    sums: Vec<W>,
    means: Vec<Vec<W>>,
}
impl<W: GraphWeight> Homogeneous<W> {
    fn new(
        edges: &[([usize; 2], W)],
        offsets: &[usize],
        divisors: &[W],
        bounded: bool,
        invalid_divisor: Option<usize>,
    ) -> Option<Self> {
        if !bounded {
            return None;
        }
        let weight = edges.first()?.1;
        if edges
            .iter()
            .any(|&(_, other)| !weight.same_storage_value(other))
        {
            return None;
        }
        let maximum = offsets
            .windows(2)
            .map(|row| row[1] - row[0])
            .max()
            .unwrap_or(0);
        let mut sums = Vec::with_capacity(maximum + 1);
        sums.push(W::zero());
        for _ in 0..maximum {
            sums.push(sums.last().copied()?.addition(weight).ok()?);
        }
        let mut means = Vec::new();
        if W::REAL_DIVISION_SAFE && invalid_divisor.is_none() {
            means.resize_with(maximum + 1, Vec::new);
            for (node, row) in offsets.windows(2).enumerate() {
                let degree = row[1] - row[0];
                if means[degree].is_empty() {
                    means[degree] = if degree == 0 {
                        vec![W::zero()]
                    } else {
                        sums[..=degree]
                            .iter()
                            .map(|&sum| W::normalized(sum, divisors[node]))
                            .collect::<Result<Vec<_>>>()
                            .ok()?
                    };
                }
            }
        }
        Some(Self { sums, means })
    }
}
impl<W: GraphWeight> NativeNeighborGraph<W> {
    /// Validates a simple topology and finite weights; caches ordered neighborhoods and proofs.
    pub fn new(
        node_count: usize,
        edges: impl IntoIterator<Item = ([usize; 2], W)>,
    ) -> Result<Self> {
        let edges = edges.into_iter().collect::<Vec<_>>();
        let doubled = edges.len().checked_mul(2).ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "graph adjacency cardinality overflows metadata",
            )
        })?;
        if node_count
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(size_of::<usize>()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .is_none()
            || doubled
                .checked_mul(size_of::<W>().max(size_of::<usize>()))
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .is_none()
        {
            return Err(Error::new(
                ErrorKind::Overflow,
                "graph cardinality exceeds native allocation capacity",
            ));
        }
        let mut seen = HashSet::with_capacity(edges.len());
        let mut degrees = vec![0usize; node_count];
        for (edge, &([left, right], weight)) in edges.iter().enumerate() {
            weight.validate()?;
            if left == right || left >= node_count || right >= node_count {
                return Err(Error::new(
                    ErrorKind::Indices,
                    format!(
                        "edge {edge}: endpoints [{left}, {right}] must be distinct native ordinals below {node_count}"
                    ),
                ));
            }
            if !seen.insert([left.min(right), left.max(right)]) {
                return Err(Error::new(
                    ErrorKind::Indices,
                    format!("duplicate undirected edge [{left}, {right}]"),
                ));
            }
            degrees[left] += 1;
            degrees[right] += 1;
        }
        let mut invalid_divisor = None;
        let divisors: Vec<W> = degrees
            .iter()
            .enumerate()
            .map(|(node, &degree)| {
                let value = <W as NumCast>::from(degree)
                    .filter(|value| value.validate().is_ok() && value.to_usize() == Some(degree));
                value.unwrap_or_else(|| {
                    invalid_divisor.get_or_insert(node);
                    W::zero()
                })
            })
            .collect();
        let mut offsets = Vec::with_capacity(
            node_count
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::Overflow, "graph row metadata overflows"))?,
        );
        offsets.push(0usize);
        for degree in degrees {
            offsets.push(offsets.last().unwrap() + degree);
        }
        let mut cursor = offsets[..node_count].to_vec();
        let mut neighbors = vec![0; doubled];
        let mut weights = vec![W::zero(); doubled];
        for &([left, right], weight) in &edges {
            for (node, neighbor) in [(left, right), (right, left)] {
                let index = cursor[node];
                neighbors[index] = neighbor;
                weights[index] = weight;
                cursor[node] += 1;
            }
        }
        let bounded =
            (0..node_count).all(|node| W::bounded(&weights[offsets[node]..offsets[node + 1]]));
        let homogeneous = Homogeneous::new(&edges, &offsets, &divisors, bounded, invalid_divisor);
        Ok(Self {
            edges,
            offsets,
            neighbors,
            weights,
            divisors,
            invalid_divisor,
            bounded,
            homogeneous,
        })
    }
    /// Counts nodes, including isolates.
    pub fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Counts each undirected edge once.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
    /// Counts incident edges at one native node ordinal.
    pub fn degree(&self, node: usize) -> Option<usize> {
        (node < self.node_count()).then(|| self.offsets[node + 1] - self.offsets[node])
    }
    /// Borrows original edges in their prescribed accumulation order.
    pub fn edges(&self) -> &[([usize; 2], W)] {
        &self.edges
    }
    /// Explicitly clones topology and converts weights into a new bound object.
    pub fn try_clone_as<V: GraphWeight + ExplicitConversion<W>>(
        &self,
    ) -> Result<NativeNeighborGraph<V>> {
        NativeNeighborGraph::new(
            self.node_count(),
            self.edges
                .iter()
                .map(|&(nodes, value)| Ok((nodes, V::convert_explicitly(value)?)))
                .collect::<Result<Vec<_>>>()?,
        )
    }
    fn check(&self, input: usize, output: usize) -> Result<()> {
        if input != self.node_count() || output != self.node_count() {
            Err(Error::new(
                ErrorKind::Indices,
                format!(
                    "graph requires {} native input/output entries, got {input}/{output}",
                    self.node_count()
                ),
            ))
        } else {
            Ok(())
        }
    }
    /// Sums incident weights whose neighbor satisfies a pure application predicate.
    /// Isolates yield positive zero. Errors preserve the complete destination.
    pub fn sum_selected_into<S>(
        &self,
        states: &[S],
        output: &mut [W],
        selected: impl Fn(&S) -> bool,
    ) -> Result<()> {
        self.reduce_selected(states, output, selected, false)
    }
    /// Divides selected-weight sums by total degree, including unselected neighbors.
    /// Isolates yield zero. An integer graph requires an explicit field conversion.
    pub fn mean_selected_into<S>(
        &self,
        states: &[S],
        output: &mut [W],
        selected: impl Fn(&S) -> bool,
    ) -> Result<()>
    where
        W: crate::scalar::ScalarDivision,
    {
        self.reduce_selected(states, output, selected, true)
    }
    pub(super) fn reduce_selected<S>(
        &self,
        states: &[S],
        output: &mut [W],
        selected: impl Fn(&S) -> bool,
        normalize: bool,
    ) -> Result<()> {
        self.check(states.len(), output.len())?;
        if normalize && let Some(node) = self.invalid_divisor {
            return Err(Error::new(
                ErrorKind::Representation,
                format!(
                    "degree at native node {node} does not fit the fixed weight representation"
                ),
            ));
        }
        if let Some(cached) = &self.homogeneous
            && (!normalize || W::REAL_DIVISION_SAFE)
        {
            for (node, value) in output.iter_mut().enumerate() {
                let row = &self.neighbors[self.offsets[node]..self.offsets[node + 1]];
                let count = row
                    .iter()
                    .filter(|&&neighbor| selected(&states[neighbor]))
                    .count();
                *value = if normalize {
                    cached.means[row.len()][count]
                } else {
                    cached.sums[count]
                };
            }
            return Ok(());
        }
        if self.bounded && (!normalize || W::REAL_DIVISION_SAFE) {
            // Each node receives exactly its original subsequence of edge additions.
            output.fill(W::zero());
            for &([left, right], weight) in &self.edges {
                if selected(&states[right]) {
                    output[left] = output[left] + weight;
                }
                if selected(&states[left]) {
                    output[right] = output[right] + weight;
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
        let mut pending = vec![W::zero(); output.len()];
        for (node, value) in pending.iter_mut().enumerate() {
            for entry in self.offsets[node]..self.offsets[node + 1] {
                if selected(&states[self.neighbors[entry]]) {
                    *value = value.addition(self.weights[entry]).map_err(|error| {
                        Error::new(
                            error.kind(),
                            format!("selected neighborhood at native node {node}: {error}"),
                        )
                    })?;
                }
            }
            if normalize && self.offsets[node] != self.offsets[node + 1] {
                *value = W::normalized(*value, self.divisors[node])?;
            }
        }
        output.copy_from_slice(&pending);
        Ok(())
    }
    /// Computes ordered weighted neighborhood sums of an already represented field.
    /// A checked staging vector preserves the supplied output on any numerical failure.
    pub fn weighted_sum_into(&self, values: &[W], output: &mut [W]) -> Result<()> {
        self.check(values.len(), output.len())?;
        for value in values {
            value.validate()?;
        }
        let mut pending = vec![W::zero(); output.len()];
        for (node, value) in pending.iter_mut().enumerate() {
            for entry in self.offsets[node]..self.offsets[node + 1] {
                *value = value
                    .addition(self.weights[entry].multiplication(values[self.neighbors[entry]])?)?;
            }
        }
        output.copy_from_slice(&pending);
        Ok(())
    }
}
