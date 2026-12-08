//! Mathematical index sets, immutable definitions and explicit access views.
#![doc = include_str!("../docs/TENSOR-PROOFS.md")]
#![doc = include_str!("../docs/CONTAINER-PROOFS.md")]
#![doc = include_str!("../docs/SPARSE-STORAGE.md")]
#![doc = include_str!("../docs/PACKED-STORAGE.md")]
#![doc = include_str!("../docs/FILLING-AND-METRICS.md")]
#![doc = include_str!("../docs/INNER-PRODUCTS.md")]
mod access;
mod algebra;
mod assignment;
pub(crate) use algebra::product_provider;
mod conversion;
mod definition;
mod destinations;
mod embedding;
mod encoding;
#[cfg(feature = "sparse")]
mod entries;
mod generated;
mod initialization;
mod inner_product;
mod intrinsic_codomain;
mod matrix;
#[cfg(feature = "algorithms")]
mod native_product;
#[cfg(feature = "algorithms")]
mod native_transpose;
#[cfg(feature = "serde")]
mod persistence;
mod prepare;
mod ranked;
mod ranked_operations;
mod ready_algebra;
mod ready_products;
mod reindex;
mod result_destinations;
mod state;
mod stored_entries;
mod vector;
pub use crate::domain::{Axis, Index, IndexSet, Selection};
pub use crate::object::Storage;
pub use definition::{Tensor, TensorUpdate, TensorViewMut};
pub use matrix::{Matrix, MatrixObservation, MatrixState, MatrixUpdate, PreparedMatrix};
pub use prepare::PreparedTensor;
pub use state::{ReadyTensorView, ReadyTensorViewMut, TensorObservation, TensorState};
pub use stored_entries::StoredEntry;
pub use vector::{PreparedVector, Vector, VectorObservation, VectorState, VectorUpdate};
crate::object::assignments!(Tensor, TensorState, TensorUpdate);
crate::object::assignments!(Vector, VectorState, VectorUpdate);
crate::object::assignments!(Matrix, MatrixState, MatrixUpdate);

mod operation_completion;
