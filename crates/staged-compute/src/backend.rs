//! CPU payload ownership and CubeCL adapters behind the scoped kernel interface.
mod buffer;
#[cfg(feature = "cpu")]
mod cpu;
mod host;
pub use buffer::Buffer;
#[cfg(feature = "cpu")]
pub(crate) use buffer::BufferInner;
pub(crate) use buffer::Memory;
#[cfg(feature = "cpu")]
pub(crate) use cpu::Cpu;
pub use host::HostAllocation;
