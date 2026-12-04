//! Reusable CPU factors with representation-independent definitions and explicit result destinations.
mod deferred;
mod ownership;
#[cfg(feature = "serde")]
mod persistence;
use super::backend::{self, FactorMetadata, FactorValue, Method, Piece};
use super::right_hand_side::{
    InitializedLinearSystemRightHandSide, LinearSystemRightHandSide, solution_axes,
};
use crate::tensor::{Matrix, MatrixState, TensorState, VectorState};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, Real},
    preparation::{execution_error, value::ObjectMetadata},
};
pub use backend::FactorSummary;
use std::{marker::PhantomData, sync::Arc};
mod native;
pub(super) use native::general_eigen_state;
use native::internal_axis;
#[cfg(feature = "serde")]
use native::method;
pub use native::{
    CholeskyFactorization, Factorization, FactorizationAlgorithm, FactorizationState,
    GeneralEigendecomposition, HermitianEigendecomposition, HouseholderQr, LeastSquaresSolver,
    LinearSystemSolver, PivotedLu, PreparedFactorization, SchurDecomposition,
    SingularValueDecomposition,
};
