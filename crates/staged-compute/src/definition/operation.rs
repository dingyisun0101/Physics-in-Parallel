use crate::{KernelContext, PrepareContext, Requirements, Result, Value};
use std::sync::Arc;

/// A primitive operation supplied by a mathematical library or application.
///
/// Implementations describe requirements and lower an invocation. They must not
/// perform numerical execution during construction, requirement collection or
/// preparation. GPU portability requires a supported kernel implementation; an
/// arbitrary Rust closure does not acquire that property automatically.
/// Initializers are conservatively treated as ordered effects. Dependencies run
/// in stable left-to-right order; distinct nodes are never deduplicated, fused or
/// scheduled concurrently by this graph. Parallel work belongs inside a kernel.
pub trait Operation<I: Value>: Send + Sync + 'static {
    /// Logical result contract, independent of the backend's storage handles.
    type Output: Value;
    /// Stable human-readable operation name for diagnostics.
    fn name(&self) -> &str;
    /// Declares semantic binding constraints before any node is lowered.
    fn requirements(&self, _: &mut Requirements) -> Result<()> {
        Ok(())
    }
    /// Validates capabilities and binds an invocation from input metadata.
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        input: &I::Metadata,
    ) -> Result<PreparedOperation<I, Self::Output>>;
}

/// Bound initialization invocation; the closure runs once per independent launch.
///
/// The callback is host launch/control code, not an interpreted numerical loop.
/// CubeCL may JIT-compile a selected kernel on its first invocation. Preparation
/// does not claim that upstream compilation has already completed.
pub struct PreparedOperation<I: Value, O: Value> {
    /// Conservative target/cost declaration supplied by the implementation owner.
    pub(crate) profile: crate::ExecutionProfile,
    /// Resolved binding invariants used to validate the initialized result.
    pub(crate) metadata: O::Metadata,
    /// Kernel-launch or source-materialization callback.
    pub(crate) initialize: Arc<Initializer<I, O>>,
}

/// Erases a launch callback without boxing individual scalar elements.
type Initializer<I, O> = dyn Fn(&KernelContext<'_>, &I) -> Result<O> + Send + Sync;

impl<I: Value, O: Value> PreparedOperation<I, O> {
    /// Stores a validated output descriptor and its per-launch implementation.
    ///
    /// The callback must return newly initialized state and preserve declared
    /// metadata. Mutable device storage must not be shared across launches.
    pub fn new(
        metadata: O::Metadata,
        initialize: impl Fn(&KernelContext<'_>, &I) -> Result<O> + Send + Sync + 'static,
    ) -> Self {
        Self {
            profile: crate::ExecutionProfile::Cpu,
            metadata,
            initialize: Arc::new(initialize),
        }
    }

    /// Declares portable execution after validating both implementation paths.
    /// Estimates describe the complete region; no calibration or kernel runs here.
    pub fn with_execution(mut self, profile: crate::ExecutionProfile) -> Self {
        self.profile = profile;
        self
    }
}
