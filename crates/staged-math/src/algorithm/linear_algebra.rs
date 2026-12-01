//! Qualified dense linear algebra through the mathematical facade.
mod backend;
mod definition;
mod systems;
pub use definition::{
    CholeskyFactorization, FactorSummary, Factorization, FactorizationAlgorithm,
    FactorizationState, GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr,
    LeastSquaresSolver, LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition,
};
