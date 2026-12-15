/*!
Core space abstractions and utilities.
*/
#![doc = include_str!("../docs/PAIRING.md")]

mod categorical;
pub(crate) mod continuous;
pub(crate) mod discrete;
mod graph;
pub use categorical::CategoricalLattice;
pub(crate) mod io;
pub(crate) mod stencil;
pub use graph::{GraphError, NeighborGraph};

pub use continuous::boundary::{
    BoundaryError, ClampBox, ContinuousBoundary, PeriodicBox, ReflectBox,
};
pub use continuous::sampling::{
    VectorSamplingError, VectorSamplingMethod, sample_vectors, sample_vectors_indexed_on_caller,
};
pub use discrete::square_lattice::{
    BoundaryCondition, KernelError, KernelType, PAIRING_MAPPING_VERSION, PairGenerationError,
    PairGenerator, PairSampler, PairingMethod, SourceMode, SquareLattice, SquareLatticeGeometry,
    SquareLatticeGeometryError, SquareLatticeInitMethod,
};
