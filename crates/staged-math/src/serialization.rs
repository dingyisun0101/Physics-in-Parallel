//! Deferred canonical file/stream I/O; numerical values still instantiate through compute.
mod endpoint;
mod error;
mod operation;
mod record;
pub use endpoint::{SerializationDestination, SerializationSource, reader, writer};
use error::failure;
pub use operation::{PreparedDeserialization, PreparedSerialization};
pub(crate) use record::Record;
