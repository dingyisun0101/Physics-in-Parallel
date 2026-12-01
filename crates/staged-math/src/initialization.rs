//! Mathematical recipes; constructing them never allocates numerical buffers.
mod recipe;
mod source;
pub(crate) use recipe::InitializerKind;
pub use recipe::{Initializer, constant, ones, zeros};
pub(crate) use source::NativeValues;
