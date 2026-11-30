//! Typed descriptions, operation contracts and immutable dependency identity.
mod api;
mod node;
mod operation;
pub use api::Definition;
pub(crate) use api::validate;
pub(crate) use node::{Erased, Node};
pub use operation::{Operation, PreparedOperation};
