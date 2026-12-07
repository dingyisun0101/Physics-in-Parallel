//! Single-use, ownership-aware result destination selection.
mod completion;
mod descriptions;
mod writer;
pub(crate) use completion::completion;
pub(crate) mod markers;
pub(crate) mod pending;
pub(crate) mod source;
pub use descriptions::MathematicalOperations;
pub use pending::PendingOperation;
pub use writer::{CodomainDestination, NewObject, ThisObject};
pub(crate) use writer::{ResultWriter, WriteResultTo};
