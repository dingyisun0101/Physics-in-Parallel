//! Execution lifecycle supplied by our backend-independent compute crate.
#![doc = include_str!("../docs/OBJECT-COLLECTION-PROOFS.md")]
pub(crate) mod object;
mod objects;
mod state;
mod updates;
pub use crate::preparation::{BindingReport, ObjectBinding};
pub use object::MathematicalObject;
pub use objects::{ObjectCollection, ObjectCollectionState, PreparedObjectCollection};
pub use staged_compute::{
    ComputeEnvironment, CpuResources, DeviceId, ExecutionContext, ExecutionMode, ExecutionReport,
    ExecutionTarget, PlacementReport,
};
pub use state::{
    PreparedStatefulObjectCollection, StatefulObjectCollection, StatefulObjectCollectionState,
};
pub use updates::{Update, UpdatePlan};
