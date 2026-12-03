//! Canonical record framing and counted payload reads have independent private scopes.
use super::failure;
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    input::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject, SourceRepresentation},
    scalar::IntegerBounds,
};
use std::io::{Read, Write};
const MAGIC: &[u8; 8] = b"STGMATH4";
mod definition;
mod payload;
pub(crate) use definition::Record;
