//! Sealed native kernels share explicit proofs of validated scalar input.
mod binary;
mod magnitude;
mod unary;
pub use binary::{ArithmeticKernel, DivisionKernel, ValidatedPair};
pub(crate) use binary::{addition, division, multiplication, subtraction};
pub(in crate::scalar) use binary::{
    conjunction, disjunction, euclidean_division, euclidean_remainder, floor_division,
};
pub use magnitude::MagnitudeKernel;
pub(crate) use magnitude::magnitude;
pub(in crate::scalar) use magnitude::squared_magnitude;
pub(in crate::scalar) use unary::same_domain_squared_magnitude;
pub use unary::{AbsoluteValueKernel, SquareRootKernel, ValidatedScalar};
pub(crate) use unary::{absolute_value, conjugation, negation, square_root};
