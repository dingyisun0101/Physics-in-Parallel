//! Validated self-describing numerical bytes; persistence policy remains external.
use super::{EncodedRepresentation, encoded_values};
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    scalar::{ComplexValue, IntegerBounds, Representation},
};
use std::sync::Arc;
mod definition;
#[cfg(feature = "tensor")]
use definition::FrameFormat;
pub(crate) use definition::encode;
pub use definition::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject};
#[cfg(feature = "tensor")]
mod compact;
mod representation;
pub use representation::SourceRepresentation;
