//! Closed graph identity and role-specific observations have distinct numerical adapters.
use crate::preparation::{CapturedObject, ObjectRequirements};

/// Private implementation contract; consumers cannot invent graph identities.
pub(crate) trait Sealed {
    /// Canonical input adapters preserve requested local names after checking ordered index sets.
    /// Numerical tensor roles override this metadata-only normalization; other roles retain context.
    #[cfg(feature = "serde")]
    fn initializer_with_axes(self, axes: &[crate::domain::Axis]) -> crate::Result<Self>
    where
        Self: Sized,
    {
        crate::domain::compatible_axes(axes, self.capture().axes())?;
        Ok(self)
    }
    /// Reconstructs this definition's mathematical observation, including nonnumerical role context.
    /// Scalar/container adapters ignore `self`; structural results can use retained indices or topology.
    fn observation_from(
        &self,
        observation: crate::preparation::value::NativeObservation,
    ) -> crate::Result<<Self as MathematicalObject>::Observation>
    where
        Self: MathematicalObject;

    /// Captures a reusable definition, not initialized numbers.
    fn capture(&self) -> CapturedObject;
    /// Reads identity without allocation or numerical observation.
    fn object_key(&self) -> usize;
    /// Reads only explicitly requested first-binding requirements.
    fn object_requirements(&self) -> ObjectRequirements;
}

/// Numeric roles reconstruct their observation from numerical metadata alone.
/// A single-update run stores this static adapter without allocating a role-context closure.
/// Structural results implement the contextual `Sealed` observation contract instead.
pub(crate) trait NumericalObservation: Sealed {
    /// Wraps an already validated numerical snapshot without retaining its definition or adding role state.
    fn from_observation(
        observation: crate::preparation::value::NativeObservation,
    ) -> <Self as MathematicalObject>::Observation
    where
        Self: MathematicalObject;
}

/// A library mathematical definition that can participate in joint preparation.
///
/// Implemented by mathematical-role handles, which retain their definition even
/// after in-place materialization. Observations preserve each role; they need not
/// be numerical arrays. Joint preparation captures definitions, not live numerical
/// values. Explicit independent State owners do not implement this contract.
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
