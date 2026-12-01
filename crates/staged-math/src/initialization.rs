//! Mathematical recipes; constructing them never allocates numerical buffers.
mod custom;
mod recipe;
pub use custom::InitializerRecipe;
mod source;
pub(crate) use recipe::InitializerKind;
#[cfg(feature = "tensor")]
pub use recipe::identity_matrix;
pub use recipe::{Initializer, constant, ones, zeros};
pub(crate) use source::BoundSource;
pub(crate) use source::NativeValues;
