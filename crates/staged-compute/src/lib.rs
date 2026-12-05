//! Deferred computation definitions and checked, reusable execution.
//!
//! CPU and optional CUDA implementations use CubeCL. Mathematical domains and physical models
//! belong to consuming crates. This package is under phased implementation; see
//! its contract and qualification documents before relying on a capability.
//!
//! A definition retains a recipe; preparation fixes its resources and policies;
//! initialization creates independent live values. Host input needs no numeric
//! representation policy from this crate:
//!
//! ```
//! use staged_compute::{ExecutionContext, Definition, Host, Input, Result};
//! fn observe_independent_runs(execution_context: &ExecutionContext) -> Result<Vec<f32>> {
//!     let computation_definition = Definition::input(Input::owned(Host::new(vec![1.0_f32, 2.0])));
//!     let prepared_computation = computation_definition.prepare(execution_context)?;
//!     let first_run = prepared_computation.initialize()?;
//!     let second_run = prepared_computation.initialize()?;
//!     assert_eq!(first_run.observe()?, second_run.observe()?);
//!     first_run.observe()
//! }
//! ```
//!
//! Live instances cannot be cloned into aliases of mutable state. Reuse their
//! prepared recipe to initialize another object:
//!
//! ```compile_fail
//! use staged_compute::{Host, Instance};
//! fn alias(instance: Instance<Host<Vec<f32>>>) {
//!     let second = instance.clone();
//! }
//! ```
//!
//! Stateless instances do not expose retained transitions. A definition must
//! explicitly supply a transition through `with_transition`:
//!
//! ```compile_fail
//! use staged_compute::{Host, Instance};
//! fn step(mut instance: Instance<Host<Vec<f32>>>) {
//!     instance.execute().unwrap();
//! }
//! ```
//!
//! Implementation owners are private; primitive authors use the selected public
//! `KernelContext`, `Buffer`, `Operation` and `Transition` contracts:
//!
//! ```compile_fail
//! use staged_compute::backend;
//! ```

mod backend;
mod definition;
mod environment;
mod error;
mod execution;
mod input;
mod prepare;
mod resource;

/// This implementation's Cargo package version, for execution provenance.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use backend::{Buffer, HostAllocation};
/// Scoped native jobs in the same CPU pool used by CubeCL kernels.
#[cfg(feature = "cpu")]
pub use cubecl::cpu::native::Scope as CpuScope;
pub use definition::{
    Definition, Operation, PreparedOperation, PreparedTransition, StatefulDefinition, Transition,
};
pub use environment::{
    BackendDiagnostic, BackendStatus, ComputeEnvironment, CpuInfo, CudaLibrary, CudaLibraryStatus,
    DeviceId, GpuInfo,
};
pub use error::{Error, Phase, Result};
pub use execution::{
    BufferAccess, BufferAccessMode, DeviceVerification, Edit, ExecutionContext,
    ExecutionContextBuilder, ExecutionMode, ExecutionReport, ExecutionTarget, Host, Instance,
    KernelContext, Observation, ObservationExecution, StatefulInstance, TransferReport, Value,
    VerificationReport,
};
pub use input::Input;
pub use prepare::{Bindings, PrepareContext, Prepared, PreparedState, Requirements};
pub use prepare::{
    DeviceCapabilities, ExecutionProfile, ImplementationEstimate, PlacementReport, ScalarFormat,
};
pub use resource::{CpuResources, ResourceLease};
