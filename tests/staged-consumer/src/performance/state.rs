//! Test-owned storage contracts, shared inputs and raw/staged launch adapters.
use super::kernel::{self, TILE};
use crate::Precision;
use cubecl::{client::Client, prelude::*, server::Handle};
use cubecl_environment::{future::block_on, stream::Stream};
use staged_compute::{
    Buffer, Definition, HostAllocation, Input, KernelContext, PrepareContext, PreparedTransition,
    Result, StatefulDefinition, Transition, Value,
};
use std::sync::Arc;

/// Exact bounded arithmetic workloads, independent of any physical model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Two immutable inputs summed into reusable output.
    Add,
    /// Two-pass resident scalar reduction.
    Sum,
    /// Periodic one-dimensional Laplacian.
    Stencil,
    /// Three ordered additions fused into one memory pass and kernel.
    Chain,
    /// Identical ordered additions in three separate kernels.
    SeparateChain,
}

/// Complete fixed representation/layout for one measurement case.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Spec {
    /// Logical positive input length.
    pub(super) len: usize,
    /// Fixed consumer-selected representation.
    pub(super) precision: Precision,
    /// Arithmetic operation.
    pub(super) kind: Kind,
    /// Once-bound CPU capacity used to distribute independent units.
    pub(super) workers: usize,
}
impl Spec {
    /// Number of typed elements in the observable output.
    pub(super) fn output_len(self) -> usize {
        if self.kind == Kind::Sum { 1 } else { self.len }
    }
    /// Reduction scratch has one entry per block; other cases reserve one element.
    pub(super) fn partials(self) -> usize {
        if matches!(self.kind, Kind::Chain | Kind::SeparateChain) {
            self.len
        } else if self.kind == Kind::Sum {
            self.len.div_ceil(TILE)
        } else {
            1
        }
    }
    /// Width of the single fixed representation.
    pub(super) fn width(self) -> usize {
        if self.precision == Precision::F32 {
            4
        } else {
            8
        }
    }
    /// All four authoritative buffer lengths in bytes, in shared launch order.
    pub(super) fn sizes(self) -> [usize; 4] {
        [self.len, self.len, self.output_len(), self.partials()].map(|n| n * self.width())
    }
    /// Independently computed exact output, also exact in f32 for selected sizes.
    pub(super) fn expected(self) -> Vec<f64> {
        let a = |i: usize| (i % 16) as f64 * 0.125;
        match self.kind {
            Kind::Add => (0..self.len).map(|i| a(i) + 0.5).collect(),
            Kind::Sum => vec![(0..self.len).map(a).sum()],
            Kind::Chain | Kind::SeparateChain => {
                (0..self.len).map(|i| ((a(i) + 0.5) + 0.5) + 0.5).collect()
            }
            Kind::Stencil => (0..self.len)
                .map(|i| a((i + 1) % self.len) + a((i + self.len - 1) % self.len) - 2.0 * a(i))
                .collect(),
        }
    }
}

/// Immutable prepacked source; conversion is timed independently of upload.
pub(super) struct Source {
    /// Bytes of the first input.
    pub(super) a: Vec<u8>,
    /// Bytes of the constant second input.
    pub(super) b: Vec<u8>,
}
impl Source {
    /// Packs exact dyadic source values into the selected representation once.
    pub(super) fn new(spec: Spec) -> Self {
        macro_rules! typed {
            ($ty:ty) => {{
                let a: Vec<$ty> = (0..spec.len).map(|i| (i % 16) as $ty * 0.125).collect();
                let b = vec![0.5 as $ty; spec.len];
                Self {
                    a: <$ty>::as_bytes(&a).to_vec(),
                    b: <$ty>::as_bytes(&b).to_vec(),
                }
            }};
        }
        match spec.precision {
            Precision::F32 => typed!(f32),
            Precision::F64 => typed!(f64),
        }
    }
}

/// Converts owned observation bytes without relying on allocation alignment.
pub(super) fn decode(spec: Spec, bytes: &[u8]) -> Vec<f64> {
    match spec.precision {
        Precision::F32 => bytes
            .chunks_exact(4)
            .map(|v| f32::from_ne_bytes(v.try_into().unwrap()) as f64)
            .collect(),
        Precision::F64 => bytes
            .chunks_exact(8)
            .map(|v| f64::from_ne_bytes(v.try_into().unwrap()))
            .collect(),
    }
}

/// Independently owned resident inputs/output/scratch.
pub(super) struct State {
    /// Fixed binding compared by the compute contract after every step.
    spec: Spec,
    /// Authoritative buffers in the shared primitive launch order.
    buffers: Vec<Buffer>,
    /// Optional typed CPU lowering; owns the same charged payload and admission.
    native: Option<HostAllocation<super::native_cpu::NativeData>>,
}
impl Value for State {
    type Metadata = Spec;
    type Snapshot = Vec<f64>;
    fn metadata(&self) -> Spec {
        self.spec
    }
    fn buffers(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }
    fn observe(&self, context: &KernelContext<'_>) -> Result<Vec<f64>> {
        if let Some(native) = &self.native {
            return Ok(context.host(native)?.observe());
        }
        Ok(decode(self.spec, &context.read(&self.buffers[2])?))
    }
}

/// Resident arithmetic controller; does no element work in its Rust callback.
struct Step {
    /// Immutable plan-local launch resolution, shared without sharing numerical state.
    kernel: Option<Arc<kernel::PreparedKernel>>,
    /// Once-selected native parallel policy; scalar/type choices remain fixed.
    native_pool: bool,
}
impl Transition<State> for Step {
    fn name(&self) -> &str {
        "performance-kernel"
    }
    fn prepare(&self, _: &PrepareContext<'_>, spec: &Spec) -> Result<PreparedTransition<State>> {
        let spec = *spec;
        let kernel = self.kernel.clone();
        let native_pool = self.native_pool;
        Ok(PreparedTransition::new(
            move |context, value: &mut State| {
                if let Some(native) = &mut value.native {
                    let data = context.host_mut(native)?;
                    if native_pool {
                        data.execute_pooled(spec.kind, context)?;
                    } else {
                        data.execute(spec.kind);
                    }
                    return Ok(());
                }
                let buffers: Vec<_> = value.buffers.iter().collect();
                // Every accessed buffer is declared. The launcher documents typed
                // extents and disjoint output/scratch. No raw handle escapes the call.
                unsafe {
                    context.launch(&buffers[..2], &buffers[2..], |client, input, output| {
                        let handles: Vec<_> = input.iter().chain(output).cloned().collect();
                        kernel
                            .as_ref()
                            .expect("CubeCL lowering must have a kernel")
                            .execute(client, &handles, spec);
                        Ok(())
                    })
                }
            },
        ))
    }
}

/// Constructs a deferred launch description; no storage is allocated until initialize.
pub(super) fn definition(
    spec: Spec,
    source: Arc<Source>,
    kernel: Arc<kernel::PreparedKernel>,
) -> StatefulDefinition<State> {
    Definition::input(Input::deferred(spec, move |context| {
        let sizes = spec.sizes();
        Ok(State {
            spec,
            native: None,
            buffers: vec![
                context.upload(&source.a)?,
                context.upload(&source.b)?,
                context.allocate(sizes[2])?,
                context.allocate(sizes[3])?,
            ],
        })
    }))
    .with_transition(Step {
        kernel: Some(kernel),
        native_pool: false,
    })
}

/// Builds a typed CPU object with budget admission before numerical allocation.
pub(super) fn native_definition(spec: Spec, source: Arc<Source>) -> StatefulDefinition<State> {
    native_input(spec, false, move || {
        super::native_cpu::NativeData::new(spec, &source)
    })
}

/// Generates typed CPU data directly from its deferred recipe, without byte packing.
pub(super) fn generated_native_definition(spec: Spec) -> StatefulDefinition<State> {
    native_input(spec, false, move || {
        super::native_cpu::NativeData::generate(spec)
    })
}

/// Binds precompiled parallel CPU work and initializes its shared pool once.
pub(super) fn pooled_native_definition(spec: Spec) -> StatefulDefinition<State> {
    native_input(spec, true, move || {
        super::native_cpu::NativeData::generate(spec)
    })
}

/// Exercises prebound encoded inputs with the same scoped native lowering.
#[cfg(test)]
pub(super) fn pooled_encoded_definition(
    spec: Spec,
    source: Arc<Source>,
) -> StatefulDefinition<State> {
    native_input(spec, true, move || {
        super::native_cpu::NativeData::new(spec, &source)
    })
}

/// Reserves the owner's payload before invoking either typed initializer.
fn native_input(
    spec: Spec,
    native_pool: bool,
    initialize: impl Fn() -> super::native_cpu::NativeData + Send + Sync + 'static,
) -> StatefulDefinition<State> {
    Definition::input(Input::deferred(spec, move |context| {
        if native_pool {
            context.cpu_scope(|_| ())?;
        }
        let sizes = spec.sizes();
        Ok(State {
            spec,
            buffers: Vec::new(),
            native: Some(context.allocate_host(sizes.iter().sum(), || Ok(initialize()))?),
        })
    }))
    .with_transition(Step {
        kernel: None,
        native_pool,
    })
}

/// Raw CubeCL control with the same buffers, stream lifetime and completion rule.
pub(super) struct Raw {
    /// Public type-erased CPU client.
    client: Client,
    /// Stable logical stream, independent of calling thread.
    stream: Stream,
    /// Fixed representation/layout.
    spec: Spec,
    /// Authoritative input/output/scratch handles.
    handles: Vec<Handle>,
    /// Shared immutable launch choice; numerical buffers remain independent.
    kernel: Arc<kernel::PreparedKernel>,
}
impl Raw {
    /// Creates an explicitly configured correctness fixture before any dispatch.
    #[cfg(test)]
    pub(super) fn fixed(
        client: Client,
        stream: Stream,
        spec: Spec,
        source: &Source,
        configuration: kernel::Configuration,
    ) -> Self {
        Self::new(
            client,
            stream,
            spec,
            source,
            Arc::new(kernel::PreparedKernel::new(Some(configuration))),
        )
    }
    /// Allocates/uploads without compiling or executing arithmetic.
    pub(super) fn new(
        client: Client,
        stream: Stream,
        spec: Spec,
        source: &Source,
        kernel: Arc<kernel::PreparedKernel>,
    ) -> Self {
        let handles = stream.enter(|| {
            let sizes = spec.sizes();
            let handles = vec![
                client.create_from_slice(&source.a),
                client.create_from_slice(&source.b),
                client.empty(sizes[2].max(1)),
                client.empty(sizes[3].max(1)),
            ];
            block_on(client.sync_buffers(handles.iter())).unwrap();
            handles
        });
        Self {
            client,
            stream,
            spec,
            handles,
            kernel,
        }
    }
    /// Executes the exact same kernels and checks every authoritative buffer.
    pub(super) fn execute(&mut self) {
        self.stream.enter(|| {
            self.kernel.execute(&self.client, &self.handles, self.spec);
            block_on(self.client.sync_buffers(self.handles.iter())).unwrap();
        });
    }
    /// Returns the same owned host representation as the staged observation.
    pub(super) fn observe(&self) -> Vec<f64> {
        if self.spec.output_len() == 0 {
            return Vec::new();
        }
        self.stream.enter(|| {
            let bytes = self
                .client
                .read_one(self.handles[2].clone())
                .unwrap()
                .to_vec();
            block_on(self.client.sync_buffers(self.handles.iter())).unwrap();
            decode(self.spec, &bytes)
        })
    }
    /// Reports the immutable selection for equal-kernel comparison and provenance.
    pub(super) fn configuration(&self) -> kernel::Configuration {
        self.kernel.selected()
    }
}
