//! Already typed numerical inputs retain their dtype and rounded values.
mod encoded;
mod frame;
pub(crate) use frame::encode as encode_object;
pub use frame::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject, SourceRepresentation};
mod native;
pub use encoded::{ByteOrder, EncodedInput, EncodedRepresentation, encoded_values};
pub use native::{native_value, native_values};
