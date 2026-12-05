//! Checked native integer widths and canonical Boolean kernels, without float casts.
mod kernels;
mod preparation;
pub(super) use preparation::{binary, unary};

mod bounds;
pub(in crate::preparation) use bounds::validate as validate_bounds;
