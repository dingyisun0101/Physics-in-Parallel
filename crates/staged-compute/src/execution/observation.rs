use crate::{KernelContext, Result, Value};

/// Placement supported by one measurement implementation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ObservationExecution {
    /// Host-only implementation; requested inputs are made coherent automatically.
    #[default]
    Cpu,
    /// Portable implementation that runs beside the prepared object's state.
    Resident,
}

/// A typed, read-only measurement of a resident logical value.
///
/// Mathematical owners define the measurement and its output. Implementations
/// may evaluate a backend reduction before returning its independent host result;
/// they must not mutate authoritative state or return an alias of that state.
/// Dispatch occurs once per observation, never inside numerical element loops.
pub trait Observation<T: Value> {
    /// Independent host result of this measurement.
    type Output: Send + 'static;

    /// Declares portability; arbitrary host observations remain CPU-only by default.
    fn execution(&self) -> ObservationExecution {
        ObservationExecution::Cpu
    }

    /// Evaluates the measurement inside the value's checked resource scope.
    fn observe(&self, context: &KernelContext<'_>, value: &T) -> Result<Self::Output>;
}
