//! Internal device authoring contract for the owning mathematical layers.
//! Public mathematical APIs expose none of these backend details.
#[cfg(any(feature = "structures", feature = "transforms"))]
pub(crate) use super::cuda::addressing::position;
pub(crate) use super::cuda::device::{
    DeviceElement as NativeElement, DeviceField as NativeField, input, native_buffer, output,
};
pub(crate) use super::cuda::select;
pub(crate) use super::cuda::transport::frame_copy;
#[cfg(feature = "transforms")]
pub(crate) use super::cuda::transport::frame_mapping;
#[cfg(feature = "algorithms")]
pub(crate) use super::cuda::validation::check as check_finite;
#[cfg(feature = "algorithms")]
pub(crate) use super::cuda::vendor::{
    Handle as LibraryHandle, backend as library_error, matrix_product,
};

#[cfg(all(test, feature = "tensor"))]
pub(crate) use super::cuda::elementwise_tests::device as test_initialize;

#[cfg(feature = "structures")]
pub(crate) use super::cuda::arithmetic::checked_product;

#[cfg(test)]
pub(crate) use super::cuda::measurement::compare as measure_providers;
