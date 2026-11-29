//! Mathematical field updates with representation selected during preparation.
//!
//! Expressions have concrete Rust types. Preparation binds field slices and
//! constants; execution evaluates specialized arithmetic without a runtime
//! expression interpreter. Existing concrete numerical APIs remain available.

mod expression;
mod lattice;
mod model;
mod representation;

pub use crate::math::Number;
pub use expression::{Expression, Field, IntoExpression};
pub use lattice::{Laplacian, laplacian};
pub use model::{Model, ModelError, Prepared};
pub use representation::{ComplexDomain, Count, Domain, Integer, Profile, Real, Representation};

/// Converts a setup number into a mathematical constant expression.
pub fn number(value: impl Into<Number>) -> Expression<expression::Constant> {
    Expression(expression::Constant(value.into()))
}
