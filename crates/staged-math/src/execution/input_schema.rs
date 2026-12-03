//! Stable input identities sit at the model boundary, separately from optional mathematical names.
mod batch;
mod definition;
mod source;
pub use batch::ModelInputBatch;
pub(crate) use definition::{InputDescriptor, InputSchemaObject};
pub use definition::{ModelInputObject, ModelInputSchema};
pub use source::{PreparedModelInputSource, prepare_model_inputs_from};
