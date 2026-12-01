use super::ranked::{container_axis, ranked_container};
use crate::{
    Result,
    domain::{Axis, Domain},
    initialization::Initializer,
};

ranked_container!(
    Vector,
    PreparedVector,
    VectorState,
    VectorObservation,
    VectorUpdate,
    1
);

impl<D: Domain> Vector<D> {
    /// Describes a vector on one declared component index set, without filling values.
    pub fn from_initializer(component_axis: Axis, initializer: Initializer<D>) -> Result<Self> {
        Ok(Self {
            tensor: super::Tensor::from_initializer([component_axis], initializer)?,
        })
    }
}
container_axis!(component_axis, 0, "Borrows the vector's declared component indices."; Vector<D>, VectorState<D>, VectorObservation);
