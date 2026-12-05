//! CUDA device ownership and scoped vendor interoperability.
mod device;
mod external_stream;
pub(crate) use device::Cuda;
