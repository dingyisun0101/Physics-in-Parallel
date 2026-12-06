//! Test-only ownership adapters exercise the unchanged checked scalar kernels.
//!
//! Production mathematical objects have one declaration and attachment grammar.
//! Raw checked capability traits remain available independently of compute.
#![allow(
    dead_code,
    reason = "test adapters retain destination variants for numerical regression coverage"
)]
mod value;
pub(crate) use value::ScalarValue;
mod codomain;
mod conversion;
mod embedding;
mod magnitude;
mod operations;
mod rounding;
mod tests;
mod unary;
