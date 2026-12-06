//! Execution lifecycle supplied by our backend-independent compute crate.
#![doc = include_str!("../docs/OBJECT-COLLECTION-PROOFS.md")]
#![doc = include_str!("../docs/CHECKPOINTS.md")]
#![doc = include_str!("../docs/MODEL-INITIALIZATION.md")]
mod checkpoint;
mod error;
mod initializers;
#[cfg(feature = "serde")]
mod input_schema;
mod live;
mod materialization;
mod model;
mod model_source;
pub(crate) mod object;
mod objects;
#[cfg(feature = "serde")]
mod persistence;
pub use checkpoint::{STATE_CHECKPOINT_SCHEMA_VERSION, StateCheckpoint};
mod single_update;
mod state;
mod updates;
pub use crate::preparation::{
    BindingReport, ObjectBinding, OperationPlacement, WorkingStorageRequirement,
};
pub use initializers::{InitializableObject, Initializers};
#[cfg(feature = "serde")]
pub(crate) use input_schema::{InputDescriptor, InputSchemaObject};
#[cfg(feature = "serde")]
pub use input_schema::{
    ModelInputBatch, ModelInputObject, ModelInputSchema, PreparedModelInputSource,
    prepare_model_inputs_from,
};
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) use live::with_object_state;
pub(crate) use live::{CollectionOwner, materialize_collection};
pub(crate) use live::{
    MaterializationRole, ReadyObject, ensure_unmaterialized, materializable_role,
    materialize_object, observe_object,
};
pub(crate) use materialization::Materialization;
pub use model::MathematicalModel;
pub use model_source::ModelInputSource;
pub use object::MathematicalObject;
pub use objects::{ObjectCollection, ObjectCollectionState, PreparedObjectCollection};
pub(crate) use single_update::materialize_update;
pub(crate) use single_update::prepare_single_update;
pub use single_update::{PreparedUpdate, UpdateState};
pub use staged_compute::{
    ComputeEnvironment, CpuResources, CudaLibrary, CudaLibraryStatus, DeviceId, ExecutionContext,
    ExecutionMode, ExecutionReport, ExecutionTarget, PlacementReport,
};
pub use state::{
    PreparedStatefulObjectCollection, StatefulObjectCollection, StatefulObjectCollectionState,
};
pub use updates::{Update, UpdatePlan, UpdateSequence};
