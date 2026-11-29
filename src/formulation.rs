//! Mathematical field updates with representation selected during preparation.
//!
//! Expressions have concrete Rust types. Preparation binds field slices and
//! constants; execution evaluates specialized arithmetic without a runtime
//! expression interpreter. Existing concrete numerical APIs remain available.
//!
//! Compilation and execution are private implementation boundaries:
//! ```compile_fail
//! use physics_in_parallel::formulation::preparation;
//! ```
//! ```compile_fail
//! use physics_in_parallel::execution;
//! ```

mod api;
mod error;
mod expression;
mod field;
mod lattice;
mod model;
mod preparation;
mod representation;

pub use crate::math::Number;
pub(crate) use api::sealed;
pub use api::{Formulation, Prepared};
pub use error::ModelError;
pub use expression::{Expression, IntoExpression};
pub use field::Field;
pub use lattice::{Laplacian, laplacian};
pub use model::Model;
pub use representation::{ComplexDomain, Count, Domain, Integer, Profile, Real, Representation};

/// Converts a setup number into a mathematical constant expression.
pub fn number(value: impl Into<Number>) -> Expression<expression::Constant> {
    Expression(expression::Constant(value.into()))
}
