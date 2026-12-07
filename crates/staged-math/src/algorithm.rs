//! Mathematical algorithms built on scalar and tensor contracts.
mod linear_algebra;
pub use linear_algebra::{
    CholeskyFactorization, FactorSummary, Factorization, FactorizationAlgorithm,
    FactorizationState, GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr,
    InitializedLinearSystemRightHandSide, LeastSquaresSolver, LinearSystemRightHandSide,
    LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition,
};

/// Exact categorical histograms and transactional local replacements.
pub mod categorical;
/// Exact dynamic order-statistic selection without an implicit random source.
pub mod sampling;

/// Finite-dimensional coordinate maps and numerically validated reusable bases.
#[cfg(feature = "structures")]
pub mod coordinates;
/// Explicitly normalized Fourier transforms with internal reusable CPU plans.
#[cfg(feature = "transforms")]
pub mod fourier;
/// Explicit random sources with schedule-independent indexed mappings.
pub mod random;

mod operation_completion;
