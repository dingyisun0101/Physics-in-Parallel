/// Seals numerical policies so successful constructors preserve invariants.
mod sealed {
    /// Supported arithmetic policy marker.
    pub trait Sealed {}
}

/// Type-level exceptional-value policy; no runtime flag is stored in a scalar.
pub(crate) trait NonFinitePolicy:
    sealed::Sealed + Copy + std::fmt::Debug + PartialEq
{
    /// Whether documented operations may propagate IEEE 754 exceptional values.
    const PROPAGATE_NONFINITE: bool;
}

/// Finite real/complex values and checked integer overflow, the default policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Finite;
impl sealed::Sealed for Finite {}
impl NonFinitePolicy for Finite {
    const PROPAGATE_NONFINITE: bool = false;
}

/// Explicit IEEE propagation for documented real/complex arithmetic operations.
/// Integer overflow, conversion overflow and integrality rules remain checked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Ieee754Propagation;
impl sealed::Sealed for Ieee754Propagation {}
impl NonFinitePolicy for Ieee754Propagation {
    const PROPAGATE_NONFINITE: bool = true;
}
