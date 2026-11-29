/*!
Core math foundations.
*/

pub(crate) mod io;
pub(crate) mod kernels;
pub mod scalar;
pub(crate) mod tensor;

// Minimal foundational facade. Backend and interchange types live in
// `crate::advanced`.
pub use scalar::{Complex, Number, Scalar, ScalarCastError};
pub(crate) use tensor::rank_n::errors::checked_num_elements;
pub use tensor::{
    Backend, Matrix, MatrixBuilder, MatrixError, RandType, Tensor, TensorBuilder, TensorError,
    TensorRandError, TensorRandFiller, Values, VectorList, VectorListBuilder, VectorListError,
};
