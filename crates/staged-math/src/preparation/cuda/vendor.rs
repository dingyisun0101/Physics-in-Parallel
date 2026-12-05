//! Established CUDA numerical providers behind the same checked math primitives.
mod blas;
mod resource;
pub(crate) use blas::matrix_product;

#[cfg(feature = "algorithms")]
pub(crate) use resource::{Handle, backend};
