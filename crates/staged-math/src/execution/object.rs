use crate::preparation::{CapturedObject, ObjectRequirements};

/// Private implementation contract; consumers cannot invent graph identities.
pub trait Sealed {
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
pub trait MathematicalObject: Sealed {
    /// Independent observation retaining the frontend's scalar/vector/matrix role.
    type Observation;
    /// Internal frontend construction; the input type has no public constructor.
    #[doc(hidden)]
    fn from_observation(
        observation: crate::preparation::value::NativeObservation,
    ) -> Self::Observation;
}
