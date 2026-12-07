//! Mathematical topology and geometry without physical laws or experiment policy.
mod graph;
mod lattice;
#[cfg(feature = "serde")]
mod persistence;
mod space;
mod spatial;
pub use graph::{
    GraphWeight, NativeNeighborGraph, NeighborGraph, NeighborGraphState, PreparedNeighborGraph,
};
pub use lattice::CartesianLattice;
pub use space::CoordinateSpace;
pub use spatial::{
    NativeSpatialIndex, PreparedSpatialIndex, SpatialIndex, SpatialIndexError, SpatialIndexState,
    SpatialReal,
};

mod operation_completion;
