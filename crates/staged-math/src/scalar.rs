//! Scalar declarations, explicit native interoperability and numerical capabilities.
#![doc=include_str!("../docs/DOMAIN-EMBEDDINGS.md")]
#![cfg_attr(feature = "deferred", doc = include_str!("../docs/SCALAR-PROOFS.md"))]
#![cfg_attr(all(feature = "deferred", not(feature = "tensor")), doc = include_str!("../docs/SCALAR-INDEPENDENCE.md"))]
mod bounds;
mod codomain;
mod complex;
mod conversion;
#[cfg(feature = "deferred")]
mod deferred;
mod kernel;
#[cfg(feature = "deferred")]
mod literal;
#[cfg(feature = "deferred")]
mod operand;
#[cfg(feature = "deferred")]
pub use operand::ScalarOperand;
#[cfg(feature = "deferred")]
pub(crate) use operand::{ScalarSource, scalar_operand, scalar_source};
mod magnitude;
#[cfg(test)]
pub(crate) mod native;

#[cfg(feature = "serde")]
mod persistence;
#[cfg(test)]
mod policy;
mod representation;
mod rounding;
pub use magnitude::ScalarMagnitude;
mod unary;
pub use unary::{ScalarAbsoluteValue, ScalarSquareRoot};
#[cfg(feature = "deferred")]
mod state;
pub use bounds::IntegerBounds;
pub use codomain::{DomainArithmetic, ScalarEmbedding};
pub use conversion::ExplicitConversion;
#[cfg(feature = "deferred")]
pub use deferred::ScalarUpdate;
#[cfg(feature = "deferred")]
pub(crate) use kernel::addition as validated_addition;
#[cfg(feature = "deferred")]
pub(crate) use kernel::{
    absolute_value as validated_absolute_value, conjugation as validated_conjugation,
    division as validated_division, magnitude as validated_magnitude,
    multiplication as validated_multiplication, negation as validated_negation,
    square_root as validated_square_root, subtraction as validated_subtraction,
};
#[cfg(feature = "deferred")]
#[doc(hidden)]
pub use literal::valid_token as valid_literal_token;
#[cfg(feature = "deferred")]
pub use literal::{Literal, Scalar};
#[cfg(test)]
pub(crate) use native::ScalarValue;
pub use num_complex::Complex as ComplexValue;
#[cfg(test)]
pub(crate) use policy::{Finite, Ieee754Propagation, NonFinitePolicy};
pub use representation::{IntegerArithmetic, Representation, ScalarArithmetic, ScalarDivision};
pub use rounding::{BooleanLogic, RealRounding};
#[cfg(feature = "deferred")]
pub use state::{PreparedScalar, ScalarObservation, ScalarState};

#[cfg(feature = "deferred")]
mod operation_completion;
