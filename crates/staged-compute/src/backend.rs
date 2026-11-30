//! Private CubeCL adapter; operation authors use the scoped kernel interface.
mod buffer;
#[cfg(feature = "cpu")]
mod cpu;
pub use buffer::Buffer;
pub(crate) use buffer::{BufferInner, Memory};
#[cfg(feature = "cpu")]
pub(crate) use cpu::Cpu;
