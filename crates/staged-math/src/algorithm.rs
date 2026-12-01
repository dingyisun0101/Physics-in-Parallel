//! Mathematical algorithms built on scalar and tensor contracts.
mod linear_algebra;
pub use linear_algebra::{
    CholeskyFactorization, FactorSummary, Factorization, FactorizationAlgorithm,
    FactorizationState, GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr,
    InitializedLinearSystemRightHandSide, LeastSquaresSolver, LinearSystemRightHandSide,
    LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition,
};
