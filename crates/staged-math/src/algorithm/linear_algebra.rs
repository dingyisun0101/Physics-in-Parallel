//! Linear algebra with explicit source formats, result destinations and working storage.
#![doc = include_str!("../../docs/WORKING-STORAGE.md")]
mod backend;
mod definition;
mod right_hand_side;
mod systems;
mod workspace;
pub use definition::{
    CholeskyFactorization, FactorSummary, Factorization, FactorizationAlgorithm,
    FactorizationState, GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr,
    LeastSquaresSolver, LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition,
};
pub use right_hand_side::{InitializedLinearSystemRightHandSide, LinearSystemRightHandSide};

#[cfg(feature = "structures")]
pub(in crate::algorithm) use backend::{HermitianCongruence, MetricValidation};
