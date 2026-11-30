//! Scoped allocation, execution and coherent transfer services.
mod access;
mod host;
mod scope;
mod transfer;
pub use access::{BufferAccess, BufferAccessMode};
pub use scope::KernelContext;
