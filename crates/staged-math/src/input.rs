//! Already typed numerical inputs retain their dtype and rounded values.
#[cfg(feature = "sparse")]
mod entries;
#[cfg(feature = "sparse")]
pub(crate) use entries::NativeEntries;
mod encoded;
mod frame;
pub(crate) use frame::encode as encode_object;
pub use frame::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject, SourceRepresentation};
mod native;
pub use encoded::{EncodedInput, EncodedRepresentation, encoded_values};
#[cfg(test)]
pub(crate) use native::fixed_width_value;
#[cfg(all(test, feature = "cuda"))]
pub(crate) use native::fixed_width_values;
