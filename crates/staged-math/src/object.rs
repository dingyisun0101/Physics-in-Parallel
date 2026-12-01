//! Shared immutable numerical definitions, independent of public object wrappers.
mod arithmetic;
mod frontend;
pub(crate) use frontend::{binary_method, definition_copies, unary_method};
mod definition;
pub(crate) use arithmetic::{BinaryArithmetic, UnaryArithmetic};
mod primitive;
pub(crate) use definition::{ObjectDefinition, ObjectExpression};
pub(crate) use primitive::{BindingRelation, PreparedPrimitive, Primitive, PrimitiveNode};
