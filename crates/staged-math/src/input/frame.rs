//! Validated self-describing numerical bytes; persistence policy remains external.
use super::{ByteOrder, EncodedRepresentation, encoded_values};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Domain},
    scalar::{ComplexValue, IntegerBounds, Representation},
};
use std::sync::Arc;
mod definition;
#[cfg(feature = "tensor")]
pub use definition::COMPACT_ENCODED_OBJECT_SCHEMA_VERSION;
#[cfg(feature = "tensor")]
use definition::FrameFormat;
#[cfg(feature = "sparse")]
pub use definition::SPARSE_ENCODED_OBJECT_SCHEMA_VERSION;
pub(crate) use definition::encode;
pub use definition::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject};
#[cfg(feature = "tensor")]
mod compact;
mod representation;
pub use representation::SourceRepresentation;
