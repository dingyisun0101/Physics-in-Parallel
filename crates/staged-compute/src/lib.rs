//! Deferred computation definitions and checked, reusable execution.
//!
//! The CPU implementation uses CubeCL. Mathematical domains and physical models
//! belong to consuming crates. This package is under phased implementation; see
//! its contract and qualification documents before relying on a capability.

mod backend;
mod definition;
mod error;
mod execution;
mod input;
mod prepare;
mod resource;

pub use backend::Buffer;
pub use definition::{
    Definition, Operation, PreparedOperation, PreparedTransition, StatefulDefinition, Transition,
};
pub use error::{Error, Phase, Result};
pub use execution::{Context, Host, Instance, KernelContext, StatefulInstance, Value};
pub use input::Input;
pub use prepare::{Bindings, PrepareContext, Prepared, PreparedState, Requirements};
pub use resource::{CpuResources, ResourceLease};
