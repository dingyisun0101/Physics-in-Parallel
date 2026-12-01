//! Static RHS roles preserve vector/matrix results without runtime shape tags.
use crate::{
    Result,
    domain::FieldDomain,
    tensor::{Matrix, MatrixState, Tensor, TensorState, Vector, VectorState},
};

/// Defined vector or multiple-column right-hand side of a field linear system.
/// Solving a Vector returns a Vector; solving a Matrix returns a Matrix.
pub trait LinearSystemRightHandSide<D: FieldDomain>: sealed::Defined<D> + Sized {}
/// Initialized vector or multiple-column right-hand side with a fixed representation.
/// Its field precision must match the operator or retained factorization.
pub trait InitializedLinearSystemRightHandSide<D: FieldDomain>:
    sealed::Initialized<D> + Sized
{
}
/// Sealed lowering protocol has no publicly constructible backend types or handles.
mod sealed {
    use super::*;
    pub trait Defined<D: FieldDomain> {
        /// Borrows the numerical definition without weakening its public role.
        fn rhs_tensor(&self) -> &Tensor<D>;
        /// Rewraps a checked result with the statically selected vector/matrix role.
        fn solution(values: Tensor<D>) -> Result<Self>
        where
            Self: Sized;
    }
    pub trait Initialized<D: FieldDomain> {
        /// Borrows a fixed-binding numerical owner without exposing backend handles.
        fn rhs_tensor(&self) -> &TensorState<D>;
        /// Rewraps a separately owned checked result with the same mathematical role.
        fn solution(values: TensorState<D>) -> Result<Self>
        where
            Self: Sized;
    }
}
impl<D: FieldDomain> LinearSystemRightHandSide<D> for Matrix<D> {}
impl<D: FieldDomain> LinearSystemRightHandSide<D> for Vector<D> {}
impl<D: FieldDomain> InitializedLinearSystemRightHandSide<D> for MatrixState<D> {}
impl<D: FieldDomain> InitializedLinearSystemRightHandSide<D> for VectorState<D> {}
impl<D: FieldDomain> sealed::Defined<D> for Matrix<D> {
    fn rhs_tensor(&self) -> &Tensor<D> {
        self.as_tensor()
    }
    fn solution(values: Tensor<D>) -> Result<Matrix<D>> {
        Matrix::from_tensor(&values)
    }
}
impl<D: FieldDomain> sealed::Defined<D> for Vector<D> {
    fn rhs_tensor(&self) -> &Tensor<D> {
        self.as_tensor()
    }
    fn solution(values: Tensor<D>) -> Result<Vector<D>> {
        Vector::from_tensor(&values)
    }
}
impl<D: FieldDomain> sealed::Initialized<D> for MatrixState<D> {
    fn rhs_tensor(&self) -> &TensorState<D> {
        self.as_tensor()
    }
    fn solution(values: TensorState<D>) -> Result<MatrixState<D>> {
        MatrixState::from_tensor_state(values)
    }
}
impl<D: FieldDomain> sealed::Initialized<D> for VectorState<D> {
    fn rhs_tensor(&self) -> &TensorState<D> {
        self.as_tensor()
    }
    fn solution(values: TensorState<D>) -> Result<VectorState<D>> {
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
