//! Foundational user API for mathematics, randomness, spaces, and pairing.

pub use crate::formulation::{
    Expression, Field, Formulation, Model, ModelError, Prepared, Representation, laplacian, number,
};

pub use crate::math::{
    Backend, Complex, ConservedCounts, CountedLabels, LabelChange, LabelError, Matrix,
    MatrixBuilder, MatrixError, Number, NumericalRequirements, PrecisionError, RandType,
    RealPrecision, Scalar, ScalarCastError, Tensor, TensorBuilder, TensorError, TensorRandError,
    TensorRandFiller, UnsignedValues, UnsignedWidth, Values, VectorList, VectorListBuilder,
    VectorListError, label_counts, replace_label, validate_label_counts,
};
pub use crate::rng::{IndexedRng, ResolvedRng, RngError, RngMethod};
pub use crate::sampling::{CountPlacementError, counts_from_frequencies, fill_with_counts};
pub use crate::space::{
    BoundaryCondition, BoundaryError, CategoricalLattice, ClampBox, ContinuousBoundary, GraphError,
    KernelError, KernelType, NeighborGraph, PAIRING_MAPPING_VERSION, PairGenerationError,
    PairGenerator, PairSampler, PairingMethod, PeriodicBox, ReflectBox, SourceMode, SquareLattice,
    SquareLatticeGeometry, SquareLatticeGeometryError, SquareLatticeInitMethod,
    VectorSamplingError, VectorSamplingMethod, sample_vectors, sample_vectors_indexed_on_caller,
};
pub use crate::threading::{ParallelismError, max_threads, set_max_threads};
