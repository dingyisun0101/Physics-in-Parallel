//! Scoped allocation, execution and coherent transfer services.
mod access;
#[cfg(feature = "cuda")]
mod cuda;
mod host;
mod scope;
mod transfer;
pub use access::{BufferAccess, BufferAccessMode};
pub use scope::KernelContext;
