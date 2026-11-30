//! Private CubeCL adapter; operation authors use the scoped kernel interface.
mod buffer;
#[cfg(feature = "cpu")]
mod cpu;
pub use buffer::Buffer;
#[cfg(feature = "cpu")]
pub(crate) use buffer::BufferInner;
pub(crate) use buffer::Memory;
#[cfg(feature = "cpu")]
pub(crate) use cpu::Cpu;
