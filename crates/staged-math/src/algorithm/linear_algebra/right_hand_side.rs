//! Static RHS roles preserve vector/matrix results without runtime shape tags.
use crate::{
    Result,
    tensor::{Matrix, MatrixState, Tensor, TensorState, Vector, VectorState},
};

/// Defined vector or multiple-column right-hand side of a field linear system.
/// Solving a Vector returns a Vector; solving a Matrix returns a Matrix.
pub trait LinearSystemRightHandSide: sealed::Defined + Sized {}
/// Initialized vector or multiple-column right-hand side with a fixed representation.
/// Its field precision must match the operator or retained factorization.
pub trait InitializedLinearSystemRightHandSide: sealed::Initialized + Sized {}
/// Sealed lowering protocol has no publicly constructible backend types or handles.
mod sealed {
    use super::*;
    pub trait Defined {
        /// Borrows the numerical definition without weakening its public role.
        fn rhs_tensor(&self) -> &Tensor;
        /// Rewraps a checked result with the statically selected vector/matrix role.
        fn solution(values: Tensor) -> Result<Self>
        where
            Self: Sized;
    }
    pub trait Initialized {
        /// Borrows a fixed-binding numerical owner without exposing backend handles.
        fn rhs_tensor(&self) -> &TensorState;
        /// Rewraps a separately owned checked result with the same mathematical role.
        fn solution(values: TensorState) -> Result<Self>
        where
            Self: Sized;
    }
}
impl LinearSystemRightHandSide for Matrix {}
impl LinearSystemRightHandSide for Vector {}
impl InitializedLinearSystemRightHandSide for MatrixState {}
impl InitializedLinearSystemRightHandSide for VectorState {}
impl sealed::Defined for Matrix {
    fn rhs_tensor(&self) -> &Tensor {
        self.as_tensor()
    }
    fn solution(values: Tensor) -> Result<Matrix> {
        Matrix::from_tensor(&values)
    }
}
impl sealed::Defined for Vector {
    fn rhs_tensor(&self) -> &Tensor {
        self.as_tensor()
    }
    fn solution(values: Tensor) -> Result<Vector> {
        Vector::from_tensor(&values)
    }
}
impl sealed::Initialized for MatrixState {
    fn rhs_tensor(&self) -> &TensorState {
        self.as_tensor()
    }
    fn solution(values: TensorState) -> Result<MatrixState> {
        MatrixState::from_tensor_state(values)
    }
}
impl sealed::Initialized for VectorState {
    fn rhs_tensor(&self) -> &TensorState {
        self.as_tensor()
    }
    fn solution(values: TensorState) -> Result<VectorState> {
        VectorState::from_tensor_state(values)
    }
}
/// Validates the equation's row labels and preserves all RHS column arguments.
pub(super) fn solution_axes(
    operator: &[crate::domain::Axis],
    right: &[crate::domain::Axis],
    square: bool,
) -> Result<Vec<crate::domain::Axis>> {
    if operator.len() != 2
        || !(1..=2).contains(&right.len())
        || operator[0].index_set() != right[0].index_set()
        || (square && operator[0].index_set() != operator[1].index_set())
    {
        return Err(crate::Error::new(
            crate::ErrorKind::Indices,
            "linear solve requires matching operator/RHS row indices and the declared square operator",
        ));
    }
    let mut axes = vec![operator[1].clone()];
    axes.extend_from_slice(&right[1..]);
    crate::domain::validate_axes(&axes)?;
    Ok(axes)
}
