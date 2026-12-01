//! Qualified dense linear algebra through the mathematical facade.
mod backend;
mod definition;
mod right_hand_side;
mod systems;
pub use definition::{
    CholeskyFactorization, FactorSummary, Factorization, FactorizationAlgorithm,
    FactorizationState, GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr,
    LeastSquaresSolver, LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition,
};
pub use right_hand_side::{InitializedLinearSystemRightHandSide, LinearSystemRightHandSide};
