//! CPU payload ownership and CubeCL adapters behind the scoped kernel interface.
mod buffer;
#[cfg(feature = "cuda")]
pub(crate) mod coherence;
#[cfg(feature = "cpu")]
mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
mod host;
pub use buffer::Buffer;
#[cfg(feature = "cpu")]
pub(crate) use buffer::BufferInner;
pub(crate) use buffer::Memory;
#[cfg(feature = "cpu")]
pub(crate) use cpu::Cpu;
#[cfg(feature = "cuda")]
pub(crate) use cuda::Cuda;
pub use host::HostAllocation;
