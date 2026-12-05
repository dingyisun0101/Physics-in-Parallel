//! Shared immutable numerical definitions, independent of public object wrappers.
mod arithmetic;
mod frontend;
mod mapping;
mod metric_destinations;
pub(crate) use frontend::{
    assignments, binary_method, consuming_unary, definition_copies, ready_unary_method,
    unary_method,
};
pub(crate) use mapping::host_mappings;
pub(crate) use metric_destinations::metric_owned;
#[cfg(feature = "tensor")]
pub(crate) use metric_destinations::metric_supplied;
mod declaration;
mod definition;
pub(crate) use declaration::{Declaration, configuration_snapshot};
mod embedding;
pub(crate) use arithmetic::{BinaryArithmetic, UnaryArithmetic};
pub(crate) use embedding::{embedding_grammar, ready_embedding_grammar};
mod primitive;
mod storage;
pub(crate) use definition::{ObjectDefinition, ObjectExpression};
/// Public mathematical frontends retain a domain variable until preparation.
pub(crate) type InferredDefinition = ObjectDefinition<crate::domain::Inferred>;
pub(crate) use primitive::{BindingRelation, PreparedPrimitive, Primitive, PrimitiveNode};
#[cfg(feature = "tensor")]
pub(crate) use storage::PackedLayout;
pub use storage::Storage;
pub(crate) use storage::StorageRule;

#[cfg(all(feature = "cuda", feature = "tensor"))]
pub(crate) use arithmetic::ElementwiseMeaning;
