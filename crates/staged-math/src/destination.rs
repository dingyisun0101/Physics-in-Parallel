//! Single-use, ownership-aware result destination selection.
mod writer;
pub use writer::{CodomainDestination, NewObject, ResultWriter, ThisObject, WriteResultTo};
