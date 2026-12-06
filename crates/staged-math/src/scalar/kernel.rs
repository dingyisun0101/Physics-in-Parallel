//! Sealed native kernels share explicit proofs of validated scalar input.
mod binary;
mod magnitude;
mod unary;
pub(crate) use binary::multiplication;
pub use binary::{ArithmeticKernel, DivisionKernel, ValidatedPair};
#[cfg(any(test, feature = "deferred"))]
pub(crate) use binary::{addition, division, subtraction};
#[cfg(test)]
pub(in crate::scalar) use binary::{
    conjunction, disjunction, euclidean_division, euclidean_remainder, floor_division,
};
pub use magnitude::MagnitudeKernel;
#[cfg(any(test, feature = "deferred"))]
pub(crate) use magnitude::magnitude;
#[cfg(test)]
pub(in crate::scalar) use magnitude::squared_magnitude;
pub(in crate::scalar) use unary::same_domain_squared_magnitude;
pub use unary::{AbsoluteValueKernel, SquareRootKernel, ValidatedScalar};
#[cfg(any(test, feature = "deferred"))]
pub(crate) use unary::{absolute_value, conjugation, negation, square_root};
