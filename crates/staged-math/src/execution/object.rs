use crate::preparation::{CapturedObject, ObjectRequirements};

/// Private implementation contract; consumers cannot invent graph identities.
pub(crate) trait Sealed {
    /// Constructs the owning frontend's independent observation inside the library.
    fn from_observation(
        observation: crate::preparation::value::NativeObservation,
    ) -> <Self as MathematicalObject>::Observation
    where
        Self: MathematicalObject;

    /// Captures a reusable definition, not initialized numbers.
    fn capture(&self) -> CapturedObject;
    /// Reads identity without allocation or numerical observation.
    fn object_key(&self) -> usize;
    /// Reads only explicitly requested first-binding requirements.
    fn object_requirements(&self) -> ObjectRequirements;
}

/// A library mathematical definition that can participate in joint preparation.
///
/// Implemented by Scalar and enabled container definitions. Ready owners are not
/// definitions and cannot be included through this contract.
// The private bound deliberately closes graph identity and observation construction.
// Keeping it crate-visible prevents internal compiler types becoming a public protocol.
#[allow(
    private_bounds,
    reason = "mathematical definitions expose typed observations; graph access stays crate-private"
)]
pub trait MathematicalObject: Sealed {
    /// Independent observation retaining the frontend's scalar/vector/matrix role.
    type Observation;
}
