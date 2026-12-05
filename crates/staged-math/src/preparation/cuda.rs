//! CUDA implementations and placement, never part of the public math grammar.
pub(in crate::preparation) mod addressing;
pub(in crate::preparation) mod device;
mod elementwise;
mod elementwise_kernels;
mod execution;
pub(super) use elementwise::{binary, copy, unary};
pub(crate) use execution::{PreparedCudaPrimitive, select};
mod kernels;
mod real;
#[cfg(all(test, feature = "tensor"))]
mod tests;
pub(super) use real::{component, input};

#[cfg(all(test, feature = "tensor"))]
pub(in crate::preparation) mod elementwise_tests;

#[cfg(feature = "tensor")]
pub(in crate::preparation) mod algebra;

pub(in crate::preparation) mod transport;
#[cfg(feature = "tensor")]
pub(in crate::preparation) mod validation;
#[cfg(feature = "tensor")]
pub(in crate::preparation) mod vendor;

#[cfg(feature = "tensor")]
pub(super) use vendor::matrix_product;

mod complex;
mod complex_kernels;

mod integer;

#[cfg(all(test, feature = "tensor"))]
mod expansion_tests;

pub(super) use device::synchronize_host;
pub(super) use transport::copy_into;

pub(in crate::preparation) mod metric;
#[cfg(feature = "sparse")]
pub(in crate::preparation) mod sparse;

#[cfg(all(test, feature = "tensor"))]
mod state_tests;

pub(super) use transport::broadcast;

#[cfg(feature = "tensor")]
pub(in crate::preparation) mod fusion;

pub(in crate::preparation) use integer::validate_bounds as validate_integer_bounds;

pub(in crate::preparation) mod arithmetic;

#[cfg(all(test, feature = "tensor"))]
pub(in crate::preparation) mod measurement;

#[cfg(not(all(target_pointer_width = "64", target_endian = "little")))]
compile_error!(
    "the CUDA backend requires a 64-bit little-endian host; CPU-only mathematical features remain available"
);

#[cfg(feature = "tensor")]
pub(super) use execution::host_pointwise_is_cheaper;
