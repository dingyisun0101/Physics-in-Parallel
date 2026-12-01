//! Mathematical recipes; constructing them never allocates numerical buffers.
#![doc = include_str!("../docs/INITIALIZATION.md")]
mod custom;
mod generated;
pub use generated::{GeneratedNative, generated_native};
#[cfg(feature = "tensor")]
mod progression;
mod recipe;
pub use custom::InitializerRecipe;
#[cfg(feature = "tensor")]
pub use progression::{ArithmeticProgression, arithmetic_progression};
mod source;
pub(crate) use recipe::InitializerKind;
#[cfg(feature = "tensor")]
pub use recipe::identity_matrix;
pub use recipe::{Initializer, constant, ones, zeros};
pub(crate) use source::BoundSource;
pub(crate) use source::NativeValues;
