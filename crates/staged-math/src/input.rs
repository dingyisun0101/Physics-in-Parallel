//! Already typed numerical inputs retain their dtype and rounded values.
mod encoded;
mod native;
pub use encoded::{ByteOrder, EncodedInput, EncodedRepresentation, encoded_values};
pub use native::{native_value, native_values};
