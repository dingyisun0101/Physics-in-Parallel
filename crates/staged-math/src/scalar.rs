//! Direct native scalar values and narrowly scoped numerical capabilities.
mod bounds;
mod codomain;
mod complex;
mod conversion;
#[cfg(feature = "deferred")]
mod literal;
mod native;
mod operations;
mod policy;
mod representation;
mod rounding;
pub use bounds::IntegerBounds;
pub use codomain::DomainArithmetic;
pub use conversion::{ConversionFailure, ExplicitConversion};
#[cfg(feature = "deferred")]
#[doc(hidden)]
pub use literal::valid_token as valid_literal_token;
#[cfg(feature = "deferred")]
pub use literal::{Literal, Scalar};
pub use native::ScalarValue;
pub use num_complex::Complex as ComplexValue;
pub use policy::{Finite, Ieee754Propagation, NonFinitePolicy};
pub use representation::{IntegerArithmetic, Representation, ScalarArithmetic, ScalarDivision};
pub use rounding::{BooleanLogic, RealRounding};
