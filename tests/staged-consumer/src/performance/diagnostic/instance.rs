//! Ordinary existing adapters, without extra buffers or timed conversions.
use super::{
    super::{
        kernel::{Configuration, PreparedKernel},
        native::Native,
        state::{self, Raw, Source, Spec, State},
    },
    options::{Mode, Options},
};
use staged_compute::{Context, StatefulInstance};
use std::sync::Arc;

/// One owned adapter; dispatch is outside every element loop.
pub(super) enum Instance {
    /// Existing raw launch plus checked completion.
    Raw(Raw),
    /// Existing public retained lifecycle plus the identical launch.
    Staged(StatefulInstance<State>),
    /// Existing PiP tensor or model execution.
    Native(Native),
}
impl Instance {
    /// Identifies samples without relying on array position.
    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Raw(_) => "raw",
            Self::Staged(_) => "staged",
            Self::Native(_) => "native",
        }
    }
    /// Completes one ordinary call; no snapshot is taken.
    pub(super) fn execute(&mut self) {
        match self {
            Self::Raw(value) => value.execute(),
            Self::Staged(value) => value.execute().unwrap(),
            Self::Native(value) => value.execute(),
        }
    }
    /// Copies output outside the measured execution interval.
    pub(super) fn observe(&mut self) -> Vec<f64> {
        match self {
            Self::Raw(value) => value.observe(),
            Self::Staged(value) => value.observe().unwrap(),
            Self::Native(value) => value.observe(),
        }
    }
}

/// Creates exactly the requested resident set and initializes only its backend.
pub(super) fn create(options: &Options, spec: Spec) -> (Option<Context>, Vec<Instance>) {
    if matches!(options.mode, Mode::Native | Mode::NativePair) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(std::thread::available_parallelism().unwrap().get())
            .build_global()
            .unwrap();
        let count = if matches!(options.mode, Mode::NativePair) {
            2
        } else {
            1
        };
        return (
            None,
            (0..count)
                .map(|_| Instance::Native(Native::new(spec)))
                .collect(),
        );
    }
    let context = Context::cpu().unwrap();
    let source = Arc::new(Source::new(spec));
    let kernel = Arc::new(PreparedKernel::new(Some(Configuration {
        units: options.units,
        lanes: options.lanes,
    })));
    let mut instances = Vec::new();
    if matches!(options.mode, Mode::Raw | Mode::RawStaged) {
        instances.push(Instance::Raw(Raw::new(
            cubecl::Device::cpu().unwrap().client(),
            cubecl_environment::stream::Stream::new(),
            spec,
            &source,
            Arc::clone(&kernel),
        )));
    }
    if matches!(options.mode, Mode::Staged | Mode::RawStaged) {
        let plan = state::definition(spec, source, kernel)
            .prepare(&context)
            .unwrap();
        instances.push(Instance::Staged(plan.initialize().unwrap()));
    }
    (Some(context), instances)
}
