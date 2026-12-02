//! Ordered coordinates define a finite-dimensional space without choosing representation or metric.
use crate::{
    Result,
    domain::{Axis, Domain},
    initialization::InitializerRecipe,
    tensor::Vector,
};

/// A coordinatized finite-dimensional mathematical space, independent of numeric storage.
/// This descriptor supplies no implicit metric, units or orthogonality assumptions.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct CoordinateSpace {
    coordinates: Axis,
}
impl CoordinateSpace {
    /// Declares ordered mathematical coordinate labels, including named physical components.
    pub fn new(coordinates: Axis) -> Self {
        Self { coordinates }
    }
    /// Borrows the declared coordinate argument.
    pub fn coordinate_axis(&self) -> &Axis {
        &self.coordinates
    }
    /// Dimension, including zero; no numerical state is materialized.
    pub fn dimension(&self) -> usize {
        self.coordinates.len()
    }
    /// Defines a vector in this space using the common deferred initializer contract.
    pub fn vector<D: Domain>(
        &self,
        initializer: impl InitializerRecipe<Vector<D>>,
    ) -> Result<Vector<D>> {
        Vector::from_initializer(self.coordinates.clone(), initializer)
    }
}
