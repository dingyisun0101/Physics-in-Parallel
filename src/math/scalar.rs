//! Numbers and scalar arithmetic, usable without containers or models.
//!
//! Use [`Scalar`] for generic arithmetic over primitive and complex values.
//! [`Number`] retains setup values until a representation is selected; ordinary
//! scalar calculations can use primitive numbers directly.
//!
//! ```
//! use physics_in_parallel::math::scalar::Scalar;
//!
//! fn square<T: Scalar>(x: T) -> T { x * x }
//! assert_eq!(square(3_i16), 9);
//! assert_eq!(square(0.5_f32), 0.25);
//! ```
#![allow(clippy::tabs_in_doc_comments)]

mod complex;
mod number;
mod real;
mod real_scalar;
pub use real_scalar::RealScalar;
mod requirements;
mod scalar_trait;

pub use num_complex::Complex;
pub use number::Number;
pub use requirements::{NumericalRequirements, PrecisionError, RealPrecision, UnsignedWidth};
pub use scalar_trait::{Scalar, ScalarCastError};
