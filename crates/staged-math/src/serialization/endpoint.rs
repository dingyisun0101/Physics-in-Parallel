//! File and stream endpoint definitions are separate from atomic file publication.
use super::{failure, record::Record};
use crate::{Error, ErrorKind, Result};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
};
mod definition;
mod replacement;
pub use definition::{SerializationDestination, SerializationSource, reader, writer};
