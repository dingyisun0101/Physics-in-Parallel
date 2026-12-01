//! Already typed numerical inputs retain their dtype and rounded values.
#[cfg(feature = "sparse")]
mod entries;
#[cfg(feature = "sparse")]
pub use entries::{NativeEntries, native_entries};
mod encoded;
mod frame;
#[cfg(feature = "tensor")]
pub use frame::COMPACT_ENCODED_OBJECT_SCHEMA_VERSION;
#[cfg(feature = "sparse")]
pub use frame::SPARSE_ENCODED_OBJECT_SCHEMA_VERSION;
pub(crate) use frame::encode as encode_object;
pub use frame::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject, SourceRepresentation};
mod native;
pub use encoded::{ByteOrder, EncodedInput, EncodedRepresentation, encoded_values};
pub use native::{native_value, native_values};
