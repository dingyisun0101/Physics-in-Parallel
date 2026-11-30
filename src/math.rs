/*!
Core math foundations.
*/

pub(crate) mod io;
pub(crate) mod kernels;
mod labels;
mod unsigned_values;
pub use labels::{
    CountedLabels, LabelChange, LabelError, label_counts, replace_label, validate_label_counts,
};
pub(crate) use unsigned_values::serialize_values as serialize_unsigned_values;
pub use unsigned_values::{
    ConservedCounts, UnsignedPairKernel, UnsignedPairReduction, UnsignedValues,
};
pub mod scalar;
pub(crate) mod tensor;

// Minimal foundational facade. Backend and interchange types live in
// `crate::advanced`.
pub use scalar::{
    Complex, Number, NumericalRequirements, PrecisionError, RealPrecision, Scalar, ScalarCastError,
    UnsignedWidth,
};
pub(crate) use tensor::rank_n::errors::checked_num_elements;
pub use tensor::{
    Backend, Matrix, MatrixBuilder, MatrixError, RandType, Tensor, TensorBuilder, TensorError,
    TensorRandError, TensorRandFiller, Values, VectorList, VectorListBuilder, VectorListError,
};
