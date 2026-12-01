use super::ranked::{container_axis, ranked_container};
use crate::{
    Result,
    domain::{Axis, Domain},
    initialization::Initializer,
};

ranked_container!(
    Matrix,
    PreparedMatrix,
    MatrixState,
    MatrixObservation,
    MatrixUpdate,
    2
);

impl<D: Domain> Matrix<D> {
    /// Describes row-then-column indices; tensor order is distinct from algebraic rank.
    pub fn from_initializer(
        row_axis: Axis,
        column_axis: Axis,
        initializer: Initializer<D>,
    ) -> Result<Self> {
        Ok(Self {
            tensor: super::Tensor::from_initializer([row_axis, column_axis], initializer)?,
        })
    }
}
container_axis!(row_axis, 0, "Borrows the matrix's declared row indices."; Matrix<D>, MatrixState<D>, MatrixObservation);
container_axis!(column_axis, 1, "Borrows the matrix's declared column indices."; Matrix<D>, MatrixState<D>, MatrixObservation);
