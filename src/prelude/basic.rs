//! Foundational user API for mathematics, randomness, spaces, and pairing.

pub use crate::formulation::{
    Expression, Field, Formulation, Model, ModelError, Prepared, Representation, laplacian, number,
};

pub use crate::math::{
    Backend, Complex, Matrix, MatrixBuilder, MatrixError, Number, RandType, Scalar,
    ScalarCastError, Tensor, TensorBuilder, TensorError, TensorRandError, TensorRandFiller, Values,
    VectorList, VectorListBuilder, VectorListError,
};
pub use crate::rng::{IndexedRng, ResolvedRng, RngError, RngMethod};
pub use crate::sampling::{CountPlacementError, counts_from_frequencies, fill_with_counts};
pub use crate::space::{
    BoundaryCondition, BoundaryError, ClampBox, ContinuousBoundary, KernelError, KernelType,
    PAIRING_MAPPING_VERSION, PairGenerationError, PairGenerator, PairSampler, PairingMethod,
    PeriodicBox, ReflectBox, SourceMode, SquareLattice, SquareLatticeGeometry,
    SquareLatticeGeometryError, SquareLatticeInitMethod, VectorSamplingError, VectorSamplingMethod,
    sample_vectors,
};
pub use crate::threading::{ParallelismError, max_threads, set_max_threads};
