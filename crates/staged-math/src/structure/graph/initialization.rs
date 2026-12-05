//! Graph batch inputs bind numerical edge weights while topology remains declared.
use super::NeighborGraph;
use crate::{
    Result,
    execution::{
        InitializableObject, MathematicalObject,
        object::{NumericalObservation, Sealed},
    },
    preparation::{CapturedObject, ObjectRequirements, value::NativeObservation},
    tensor::{Tensor, TensorObservation},
};

impl Sealed for NeighborGraph {
    /// Collection observation returns edge weights in declared edge order; topology stays on the graph.
    fn observation_from(&self, observation: NativeObservation) -> Result<TensorObservation> {
        self.weights.observation_from(observation)
    }
    fn capture(&self) -> CapturedObject {
        self.weights.capture()
    }
    fn object_key(&self) -> usize {
        self.weights.object_key()
    }
    fn object_requirements(&self) -> ObjectRequirements {
        self.weights.object_requirements()
    }
}
impl NumericalObservation for NeighborGraph {
    fn from_observation(observation: NativeObservation) -> TensorObservation {
        <Tensor as NumericalObservation>::from_observation(observation)
    }
}
impl MathematicalObject for NeighborGraph {
    type Observation = TensorObservation;
}
impl InitializableObject for NeighborGraph {
    type InitialValues = Tensor;
}
