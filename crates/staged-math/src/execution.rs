//! Execution lifecycle supplied by our backend-independent compute crate.
#![doc = include_str!("../docs/OBJECT-COLLECTION-PROOFS.md")]
#![doc = include_str!("../docs/CHECKPOINTS.md")]
mod checkpoint;
mod error;
pub(crate) mod object;
mod objects;
pub use checkpoint::{STATE_CHECKPOINT_SCHEMA_VERSION, StateCheckpoint};
mod single_update;
mod state;
mod updates;
pub use crate::preparation::{BindingReport, ObjectBinding};
pub use object::MathematicalObject;
pub use objects::{ObjectCollection, ObjectCollectionState, PreparedObjectCollection};
pub(crate) use single_update::prepare_single_update;
pub use single_update::{PreparedUpdate, UpdateState};
pub use staged_compute::{
    ComputeEnvironment, CpuResources, DeviceId, ExecutionContext, ExecutionMode, ExecutionReport,
    ExecutionTarget, PlacementReport,
};
pub use state::{
    PreparedStatefulObjectCollection, StatefulObjectCollection, StatefulObjectCollectionState,
};
pub use updates::{Update, UpdatePlan, UpdateSequence};
