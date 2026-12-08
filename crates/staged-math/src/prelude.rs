//! Common mathematical types, capabilities and recipes for application code.
//!
//! Start ordinary mathematical modules with `use staged_math::prelude::*;`.
//! The prelude follows the crate's feature gates: importing it never enables a
//! layer, adds a dependency, selects a representation or initializes a backend.
//! With no features, only native scalar capabilities, domains and errors enter
//! scope. `deferred` adds mathematical scalar objects; later features add their
//! corresponding containers and tools. Explicit imports remain available at
//! each item's defining module.
//!
//! ```rust
//! use staged_math::prelude::*;
//!
//! fn squared_sum<Number: ScalarArithmetic>(first: Number, second: Number)
//!     -> Result<Number>
//! {
//!     let sum = first.addition(second)?;
//!     sum.multiplication(sum)
//! }
//!
//! assert_eq!(squared_sum(2_i16, 3_i16)?, 25_i16);
//! # Ok::<(), staged_math::Error>(())
//! ```
//!
//! ```rust
//! # #[cfg(all(feature = "tensor", feature = "cpu"))] {
//! use staged_math::prelude::*;
//!
//! let components = Axis::with_labels(["x", "y", "z"])?.with_name("component")?;
//! let mut displacement = Vector::declare(components)?;
//! let mut doubled_displacement = (&displacement)
//!     .scalar_multiplication(real!(2))
//!     .write_result_to(NewObject)?;
//!
//! displacement.with_initializer(real!([1, 2, 3]))?;
//! doubled_displacement.materialize(&ExecutionContext::cpu()?)?;
//! let observation = doubled_displacement.observe()?;
//! assert_eq!(observation.native_values::<f32>()?, &[2.0, 4.0, 6.0]);
//! # }
//! # Ok::<(), staged_math::Error>(())
//! ```
//!
//! Helper namespaces keep broad names explicit: use `random::domain(...)` for a
//! random purpose and `serialization::reader(...)` / `writer(...)` for streams.
//! Specialized native plans, internal backend handles and wire-format constants
//! are not flattened into the prelude. Re-exports retain their original type and
//! method contracts; this module supplies no alternate construction API.
//! Internal layers import their owning modules directly, never this application
//! facade, so adding an optional export cannot create an upward layer dependency.

#[doc(no_inline)]
pub use crate::domain::{
    Boolean, Complex, Domain, EmbedsInto, FieldDomain, Integer, NumericDomain,
    OrderedNumericDomain, Real,
};
#[doc(no_inline)]
pub use crate::scalar::{
    BooleanLogic, ComplexValue, DomainArithmetic, ExplicitConversion, IntegerArithmetic,
    IntegerBounds, RealRounding, Representation, ScalarAbsoluteValue, ScalarArithmetic,
    ScalarDivision, ScalarEmbedding, ScalarMagnitude, ScalarSquareRoot,
};
#[doc(no_inline)]
pub use crate::{Error, ErrorKind, Result};

#[cfg(feature = "deferred")]
#[doc(no_inline)]
pub use crate::domain::{Axis, AxisSelector, Index, IndexSet};
#[cfg(feature = "deferred")]
#[doc(no_inline)]
pub use crate::execution::{
    BindingReport, ComputeEnvironment, CpuResources, CudaLibrary, CudaLibraryStatus, DeviceId,
    ExecutionContext, ExecutionMode, ExecutionReport, ExecutionTarget, InitializableObject,
    Initializers, MathematicalModel, MathematicalObject, ModelInputSource, PreparedState,
    PreparedStateProgram, PreparedUpdate, State, StateCheckpoint, StateInstance, StateProgram,
    StateProgramInstance, Update, UpdatePlan, UpdateSequence, UpdateState,
};
#[cfg(feature = "deferred")]
#[doc(no_inline)]
pub use crate::initialization::{
    Initializer, InitializerRecipe, constant, generated_native, ones, zeros,
};
#[cfg(feature = "deferred")]
#[doc(no_inline)]
pub use crate::input::{EncodedObject, SourceRepresentation};
#[cfg(feature = "deferred")]
#[doc(no_inline)]
pub use crate::scalar::{
    PreparedScalar, Scalar, ScalarObservation, ScalarOperand, ScalarState, ScalarUpdate,
};
#[cfg(feature = "deferred")]
#[doc(no_inline)]
pub use crate::{
    CodomainDestination, MathematicalOperations, NewObject, OperationFailure, ThisObject,
    execution, initialization, input, integer, real,
};

#[cfg(feature = "tensor")]
#[doc(no_inline)]
pub use crate::initialization::{arithmetic_progression, canonical_entries, identity_matrix};
#[cfg(feature = "tensor")]
#[doc(no_inline)]
pub use crate::tensor::{
    Matrix, MatrixObservation, MatrixState, MatrixUpdate, PreparedMatrix, PreparedTensor,
    PreparedVector, ReadyTensorView, ReadyTensorViewMut, Selection, Storage, StoredEntry, Tensor,
    TensorObservation, TensorState, TensorUpdate, TensorViewMut, Vector, VectorObservation,
    VectorState, VectorUpdate,
};

#[cfg(feature = "algorithms")]
#[doc(no_inline)]
pub use crate::algorithm::random::{
    IndexedBernoulli, IndexedNormal, IndexedRng, IndexedUniform, RandomCoordinates, ResolvedRng,
    RngError, RngMethod,
};
#[cfg(feature = "algorithms")]
#[doc(no_inline)]
pub use crate::algorithm::sampling::{
    DistributionObservation, DistributionSummary, PreparedSampledIndex,
    PreparedWeightedDistribution, SampledIndex, SampledIndexState, SamplingCoordinates,
    WeightedDistribution, WeightedDistributionState,
};
#[cfg(feature = "algorithms")]
#[doc(no_inline)]
pub use crate::algorithm::{
    CholeskyFactorization, FactorSummary, Factorization, FactorizationAlgorithm,
    FactorizationState, GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr,
    InitializedLinearSystemRightHandSide, LeastSquaresSolver, LinearSystemRightHandSide,
    LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition, categorical, random, sampling,
};

#[cfg(all(feature = "algorithms", feature = "structures"))]
#[doc(no_inline)]
pub use crate::algorithm::coordinates::{
    Basis, BasisState, LinearMap, LinearMapState, MetricTensor, MetricTensorState, PreparedBasis,
    PreparedLinearMap, PreparedMetricTensor,
};
#[cfg(feature = "structures")]
#[doc(no_inline)]
pub use crate::structure::{
    CartesianLattice, CoordinateSpace, NeighborGraph, NeighborGraphState, PreparedNeighborGraph,
    PreparedSpatialIndex, SpatialIndex, SpatialIndexState,
};

#[cfg(feature = "formulations")]
#[doc(no_inline)]
pub use crate::formulation::{Field, FieldOperand, FieldState, PreparedField};

#[cfg(feature = "transforms")]
#[doc(no_inline)]
pub use crate::algorithm::fourier::{self, FourierNormalization};

#[cfg(feature = "random-streams")]
#[doc(no_inline)]
pub use crate::algorithm::random::{
    SeededBernoulli, SeededNormal, SeededUniform, SeededUniformInteger, seeded_bernoulli,
    seeded_normal, seeded_uniform, seeded_uniform_integer,
};

#[cfg(feature = "serde")]
#[doc(no_inline)]
pub use crate::execution::{
    ModelInputBatch, ModelInputObject, ModelInputSchema, PreparedModelInputSource,
    prepare_model_inputs_from,
};
#[cfg(feature = "serde")]
#[doc(no_inline)]
pub use crate::serialization::{
    self, PreparedDeserialization, PreparedSerialization, SerializationDestination,
    SerializationSource,
};
