//! Mathematical recipes; constructing them never allocates numerical buffers.
mod recipe;
pub(crate) use recipe::InitializerKind;
pub use recipe::{Initializer, constant, ones, zeros};
