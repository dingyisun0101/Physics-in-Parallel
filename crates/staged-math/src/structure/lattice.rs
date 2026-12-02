//! A Cartesian product of mathematical index sets with explicit periodic adjacency.
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Index},
};
use std::sync::Arc;

/// Discrete Cartesian topology, independent of numeric values, units and boundary forces.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "serialization::Wire", into = "serialization::Wire")
)]
pub struct CartesianLattice {
    axes: Arc<[Axis]>,
    periodic: Arc<[bool]>,
    cardinality: usize,
}
#[cfg(feature = "serde")]
mod serialization;
impl CartesianLattice {
    /// Declares one periodicity flag per ordered argument; no field values are filled.
    pub fn new(
        axes: impl IntoIterator<Item = Axis>,
        periodic: impl IntoIterator<Item = bool>,
    ) -> Result<Self> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        let periodic = periodic.into_iter().collect::<Vec<_>>();
        if axes.len() != periodic.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "Cartesian topology needs one periodicity flag per axis",
            ));
        }
        let cardinality = crate::domain::validate_axes(&axes)?;
        Ok(Self {
            axes: axes.into(),
            periodic: periodic.into(),
            cardinality,
        })
    }
    /// Creates periodic adjacency on every declared axis.
    pub fn periodic(axes: impl IntoIterator<Item = Axis>) -> Result<Self> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        let flags = vec![true; axes.len()];
        Self::new(axes, flags)
    }
    /// Borrows the mathematical arguments in their declared order.
    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }
    /// Number of Cartesian sites; an order-zero topology has one site.
    pub fn site_count(&self) -> usize {
        self.cardinality
    }
    /// Borrows explicit topology flags; these do not select a physical boundary law.
    pub fn periodic_axes(&self) -> &[bool] {
        &self.periodic
    }
    /// Converts an explicit native storage ordinal to mathematical coordinates.
    pub fn mathematical_indices(&self, mut ordinal: usize) -> Result<Vec<Index>> {
        if ordinal >= self.cardinality {
            return Err(Error::new(
                ErrorKind::Indices,
                "native site ordinal lies outside the Cartesian product",
            ));
        }
        let mut result = Vec::with_capacity(self.axes.len());
        for axis in self.axes.iter().rev() {
            let index = axis
                .index_set()
                .at_position(ordinal % axis.len())
                .expect("validated nonempty coordinate");
            ordinal /= axis.len();
            result.push(index);
        }
        result.reverse();
        Ok(result)
    }
    /// Converts mathematical coordinates to an explicit native storage ordinal.
    pub fn native_ordinal(&self, indices: &[Index]) -> Result<usize> {
        if indices.len() != self.axes.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "Cartesian coordinate order differs from the topology",
            ));
        }
        if self.cardinality == 0 {
            return Err(Error::new(
                ErrorKind::Indices,
                "an empty Cartesian product has no site coordinates",
            ));
        }
        self.axes
            .iter()
            .zip(indices)
            .try_fold(0usize, |ordinal, (axis, index)| {
                Ok(ordinal * axis.len() + axis.index_set().position(index)?)
            })
    }
    /// Translates in ordinal steps along each axis, returning None outside a nonperiodic edge.
    /// Periodicity wraps index positions, including component-labelled axes; no numerical
    /// distance, physical spacing or boundary force is inferred from the labels.
    pub fn translated_indices(
        &self,
        indices: &[Index],
        displacement: &[isize],
    ) -> Result<Option<Vec<Index>>> {
        if indices.len() != self.axes.len() || displacement.len() != self.axes.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "Cartesian translation requires one coordinate and displacement per axis",
            ));
        }
        self.native_ordinal(indices)?;
        let mut result = Vec::with_capacity(indices.len());
        for (((axis, &periodic), index), &step) in self
            .axes
            .iter()
            .zip(self.periodic.iter())
            .zip(indices)
            .zip(displacement)
        {
            let position = axis.index_set().position(index)?;
            let moved = position as i128 + step as i128;
            let length = axis.len() as i128;
            let target = if periodic {
                moved.rem_euclid(length)
            } else if moved < 0 || moved >= length {
                return Ok(None);
            } else {
                moved
            };
            result.push(
                axis.index_set()
                    .at_position(target as usize)
                    .expect("checked translated coordinate"),
            );
        }
        Ok(Some(result))
    }
    /// Describes a field on this topology using the ordinary deferred Tensor initializer.
    pub fn field<D: crate::domain::Domain>(
        &self,
        initializer: impl crate::initialization::InitializerRecipe<crate::tensor::Tensor<D>>,
    ) -> Result<crate::tensor::Tensor<D>> {
        crate::tensor::Tensor::from_initializer(self.axes.to_vec(), initializer)
    }
}
