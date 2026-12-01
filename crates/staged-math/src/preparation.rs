//! Shared first-binding compiler and lifecycle, independent of public math layers.
mod bounds;
mod collection;
mod collector;
mod compiled;
#[cfg(feature = "cuda")]
mod cuda;
mod diagnostic;
mod element;
mod graph;
mod instruction;
mod layout;
mod plan;
mod resolve;
mod runtime;
pub(crate) mod value;
pub(crate) use collection::{
    CollectionBindings, PreparedCollection, ResidentObjects, observe_root, prepare_collection,
};
pub(crate) use collector::{CapturedObject, ObjectRequirements};
pub use plan::{BindingReport, ObjectBinding};
pub(crate) use plan::{PreparedObject, execution_error};
