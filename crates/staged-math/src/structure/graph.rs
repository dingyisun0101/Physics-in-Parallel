//! Simple undirected graph definitions and checked native interoperability.
mod builder;
mod definition;
mod initialization;
mod kernel;
mod native;
mod ownership;
#[cfg(feature = "serde")]
mod persistence;
pub(crate) use builder::NeighborGraphBuilder;
pub use definition::{NeighborGraph, NeighborGraphState, PreparedNeighborGraph};
pub use native::{GraphWeight, NativeNeighborGraph};

#[cfg(feature = "cuda")]
mod cuda;
