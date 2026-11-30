//! Ordinary existing adapters, without extra buffers or timed conversions.
use super::{
    super::{
        kernel::{Configuration, PreparedKernel},
        native::Native,
        state::{self, Raw, Source, Spec, State},
    },
    options::{Mode, Options},
};
use staged_compute::{ExecutionContext, StatefulInstance};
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
pub(super) fn create(
    options: &Options,
    spec: Spec,
) -> (
    Option<ExecutionContext>,
    Vec<Instance>,
    Option<Arc<PreparedKernel>>,
) {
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
            None,
        );
    }
    let context = ExecutionContext::cpu().unwrap();
    // This is primitive-owner policy, independent of generic compute. The
    // Crossover qualification includes odd lengths and both scalar widths. A
    // byte grain keeps the per-array cache footprint consistent across types.
    // Smaller allocations benefit from pooling earlier; single-CPU objects and
    // logical-order sums remain inline at every size.
    let inline_array_bytes = if context.resources().capacity() <= 4 {
        256 * 1024
    } else {
        512 * 1024
    };
    let inline_limit = inline_array_bytes / spec.width();
    if matches!(
        options.mode,
        Mode::Host | Mode::HostEncoded | Mode::Automatic
    ) {
        let definition = if matches!(options.mode, Mode::HostEncoded) {
            state::native_definition(spec, Arc::new(Source::new(spec)))
        } else if matches!(options.mode, Mode::Automatic)
            && spec.kind != state::Kind::Sum
            && spec.len > inline_limit
            && context.resources().capacity() > 1
        {
            state::pooled_native_definition(spec)
        } else {
            state::generated_native_definition(spec)
        };
        let plan = definition.prepare(&context).unwrap();
        return (
            Some(context),
            vec![Instance::Staged(plan.initialize().unwrap())],
            None,
        );
    }
    let source = Arc::new(Source::new(spec));
    let kernel = Arc::new(PreparedKernel::new(
        (!options.automatic_selection && !matches!(options.mode, Mode::Automatic)).then_some(
            Configuration {
                units: options.units,
                lanes: options.lanes,
            },
        ),
    ));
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
    if matches!(
        options.mode,
        Mode::Staged | Mode::RawStaged | Mode::Automatic
    ) {
        let plan = state::definition(spec, source, Arc::clone(&kernel))
            .prepare(&context)
            .unwrap();
        instances.push(Instance::Staged(plan.initialize().unwrap()));
    }
    (Some(context), instances, Some(kernel))
}
