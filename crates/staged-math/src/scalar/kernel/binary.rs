//! Sealed native kernels consume a proof that operand validation already happened.
use super::ValidatedScalar;
use crate::Result;
use crate::scalar::{Representation, ScalarArithmetic};

/// A pair constructed only after native input validation or from finite scalars.
/// Private fields prevent callers of public capability traits bypassing validation.
pub struct ValidatedPair<R> {
    left: R,
    right: R,
}
impl<R> ValidatedPair<R> {
    /// Internal proof boundary: both operands satisfy their representation policy.
    pub(in crate::scalar) fn new(left: R, right: R) -> Self {
        Self { left, right }
    }
    /// Moves the established operands into a native kernel.
    pub(in crate::scalar) fn values(self) -> (R, R) {
        (self.left, self.right)
    }
}

/// Not an extension point: Representation is sealed and the proof is unforgeable.
pub trait ArithmeticKernel: Representation {
    /// Native mathematical identities require no parsing or numeric conversion.
    fn additive_identity_native() -> Self;
    /// Native multiplicative identity in the same representation.
    fn multiplicative_identity_native() -> Self;
    /// Checked negation of an already validated operand.
    fn negation_validated(value: ValidatedScalar<Self>) -> Result<Self>;
    /// Real and integer conjugation is the identity; Complex overrides it.
    fn conjugation_validated(value: ValidatedScalar<Self>) -> Result<Self> {
        Ok(value.value())
    }

    /// Checked result from previously validated operands.
    fn addition_validated(pair: ValidatedPair<Self>) -> Result<Self>;
    /// Checked result from previously validated operands.
    fn subtraction_validated(pair: ValidatedPair<Self>) -> Result<Self>;
    /// Checked result from previously validated operands.
    fn multiplication_validated(pair: ValidatedPair<Self>) -> Result<Self>;
}
/// The same proof boundary for division.
pub trait DivisionKernel: Representation {
    /// Checks zero denominators and all unsafe algorithm intermediates.
    fn division_validated(pair: ValidatedPair<Self>) -> Result<Self>;
}

/// Validated scalar objects and dense sources avoid repeating input checks.
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn addition<R: ScalarArithmetic>(left: R, right: R) -> Result<R> {
    R::addition_validated(ValidatedPair::new(left, right))
}
/// Validated scalar operands, with a checked native result.
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn subtraction<R: ScalarArithmetic>(left: R, right: R) -> Result<R> {
    R::subtraction_validated(ValidatedPair::new(left, right))
}
/// Validated scalar operands, with a checked native result.
#[inline]
pub(crate) fn multiplication<R: ScalarArithmetic>(left: R, right: R) -> Result<R> {
    R::multiplication_validated(ValidatedPair::new(left, right))
}
/// Validated scalar operands, retaining domain and algorithm checks.
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn division<R: crate::scalar::ScalarDivision>(left: R, right: R) -> Result<R> {
    R::division_validated(ValidatedPair::new(left, right))
}
/// Integer inputs have no nonfinite policy or additional input validation.
#[cfg(test)]
pub(in crate::scalar) fn floor_division<R: crate::scalar::IntegerArithmetic>(
    left: R,
    right: R,
) -> Result<R> {
    left.floor_division(right)
}
/// Integer inputs have no nonfinite policy or additional input validation.
#[cfg(test)]
pub(in crate::scalar) fn euclidean_division<R: crate::scalar::IntegerArithmetic>(
    left: R,
    right: R,
) -> Result<R> {
    left.euclidean_division(right)
}
/// Integer inputs have no nonfinite policy or additional input validation.
#[cfg(test)]
pub(in crate::scalar) fn euclidean_remainder<R: crate::scalar::IntegerArithmetic>(
    left: R,
    right: R,
) -> Result<R> {
    left.euclidean_remainder(right)
}
/// Boolean values have no invalid native bit patterns or arithmetic overflow.
#[cfg(test)]
pub(in crate::scalar) fn conjunction<R: crate::scalar::BooleanLogic>(
    left: R,
    right: R,
) -> Result<R> {
    left.conjunction(right)
}
/// Boolean values have no invalid native bit patterns or arithmetic overflow.
#[cfg(test)]
pub(in crate::scalar) fn disjunction<R: crate::scalar::BooleanLogic>(
    left: R,
    right: R,
) -> Result<R> {
    left.disjunction(right)
}
