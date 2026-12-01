//! Bound f32/f64 controllers, coherent observation and conservative placement.
use super::kernels;
use crate::preparation::{
    compiled::{CompiledKind, Program},
    diagnostic::at_entry,
    element::Element,
    graph::BoundComponent,
    instruction::Instruction,
    layout::Layout,
    runtime::{self, ComponentLoader, Payload, ResidentStorage},
    value::{NativeSnapshot, ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result};
use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement, CubePrimitive, Float};
use staged_compute::{
    Buffer, BufferAccess, ExecutionContext, ExecutionProfile, ExecutionTarget,
    ImplementationEstimate, Input, KernelContext, Phase, PlacementReport, ScalarFormat,
};
use std::{marker::PhantomData, sync::Arc, time::Duration};

/// Registered native real formats; byte decoding never assumes Vec<u8> alignment.
pub(super) trait Real:
    Element + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>
{
    /// Decodes one native value without an alignment assumption.
    fn decode(bytes: &[u8]) -> Self;
    /// Encodes one native value without a cast or an alignment assumption.
    fn encode(self, bytes: &mut [u8]);
}
impl Real for f32 {
    fn encode(self, bytes: &mut [u8]) {
        bytes.copy_from_slice(&self.to_ne_bytes());
    }
    fn decode(bytes: &[u8]) -> Self {
        Self::from_ne_bytes(bytes.try_into().unwrap())
    }
}
impl Real for f64 {
    fn encode(self, bytes: &mut [u8]) {
        bytes.copy_from_slice(&self.to_ne_bytes());
    }
    fn decode(bytes: &[u8]) -> Self {
        Self::from_ne_bytes(bytes.try_into().unwrap())
    }
}

/// Buffer aliases keep one charged allocation and a prepared logical mapping.
struct GpuValue<R: Real> {
    /// Coherent storage and its admitted allocation lifetime.
    owner: Buffer,
    /// Logical addressing over the shared allocation.
    layout: Arc<Layout>,
    /// Statically selected precision, with no per-entry type tag.
    representation: PhantomData<R>,
}
impl<R: Real> Payload for GpuValue<R> {
    fn alias(&self) -> Box<dyn Payload> {
        Box::new(Self {
            owner: self.owner.clone(),
            layout: Arc::clone(&self.layout),
            representation: PhantomData,
        })
    }
    fn len(&self) -> usize {
        self.layout.len()
    }
    #[cfg(feature = "tensor")]
    fn selected(
        &self,
        axes: &[crate::domain::Axis],
        selection: &crate::domain::ResolvedSelection,
    ) -> Box<dyn Payload> {
        Box::new(Self {
            owner: self.owner.clone(),
            layout: Arc::new(self.layout.selected(axes, selection)),
            representation: PhantomData,
        })
    }
    #[cfg(feature = "tensor")]
    fn permuted(&self, order: &[usize]) -> Box<dyn Payload> {
        Box::new(Self {
            owner: self.owner.clone(),
            layout: Arc::new(self.layout.permuted(order)),
            representation: PhantomData,
        })
    }
    fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout, values)
    }
    #[cfg(feature = "tensor")]
    fn write_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        selection: &crate::domain::ResolvedSelection,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout.selected(axes, selection), values)
    }
    fn buffers(&self) -> Vec<Buffer> {
        vec![self.owner.clone()]
    }
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout)
    }
    #[cfg(feature = "tensor")]
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        selection: &crate::domain::ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout.selected(axes, selection))
    }
}
impl<R: Real> GpuValue<R> {
    /// Publishes one coherent overwrite only after the complete edit is valid.
    fn write_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        let source = values
            .native_values::<R>()
            .map_err(|error| staged_compute::Error::caused_by(Phase::Execution, error))?;
        if source.len() != layout.len() {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "write cardinality differs from destination",
            ));
        }
        if layout.len() == 0 {
            return Ok(());
        }
        let width = size_of::<R>();
        let start = (0..layout.len()).map(|i| layout.position(i)).min().unwrap();
        let end = (0..layout.len()).map(|i| layout.position(i)).max().unwrap() + 1;
        context.edit_range(&self.owner, start * width..end * width, |bytes| {
            for (entry, value) in source.iter().enumerate() {
                let offset = (layout.position(entry) - start) * width;
                value.encode(&mut bytes[offset..offset + width]);
            }
            Ok(())
        })
    }
    /// Reads the selected enclosing byte span and gathers independent values.
    fn snapshot_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
    ) -> staged_compute::Result<NativeSnapshot> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(layout.len())
            .map_err(|error| staged_compute::Error::caused_by(Phase::Observation, error))?;
        if let Some(range) = layout.contiguous_range() {
            let width = size_of::<R>();
            let bytes = context.read_range(&self.owner, range.start * width..range.end * width)?;
            values.extend(bytes.chunks_exact(width).map(R::decode));
        } else if layout.len() != 0 {
            let start = (0..layout.len())
                .map(|entry| layout.position(entry))
                .min()
                .unwrap();
            let end = (0..layout.len())
                .map(|entry| layout.position(entry))
                .max()
                .unwrap()
                + 1;
            let width = size_of::<R>();
            let bytes = context.read_range(&self.owner, start * width..end * width)?;
            for entry in 0..layout.len() {
                let offset = (layout.position(entry) - start) * width;
                values.push(R::decode(&bytes[offset..offset + width]));
            }
        }
        Ok(NativeSnapshot::new(values))
    }
    /// Checked contiguous byte region for a compiled operand.
    fn range(&self) -> std::ops::Range<usize> {
        let range = self
            .layout
            .contiguous_range()
            .expect("CUDA arithmetic layout was qualified");
        range.start * size_of::<R>()..range.end * size_of::<R>()
    }
}

/// Declared initial cost model, not measured universal hardware throughput.
/// Includes cold compilation, both host crossings, launch/completion per node,
/// and a deliberately costly serial logical-order reduction.
fn profile<R: Real>(program: &Program<R>) -> ExecutionProfile {
    const COLD_COMPILATION_NS: f64 = 500_000_000.0;
    const CPU_BYTES_PER_NS: f64 = 10.0;
    const GPU_BYTES_PER_NS: f64 = 100.0;
    const TRANSFER_BYTES_PER_NS: f64 = 8.0;
    const LAUNCH_COMPLETION_NS: f64 = 50_000.0;
    #[cfg(feature = "tensor")]
    const ORDERED_SUM_NS_PER_ENTRY: f64 = 1000.0;
    let mut traffic = 0_f64;
    let mut gpu_ns = COLD_COMPILATION_NS;
    let mut payload = program.instructions.len().saturating_mul(4);
    for instruction in &program.instructions {
        let bytes = instruction.layout.len().saturating_mul(size_of::<R>());
        if u32::try_from(instruction.layout.len()).is_err() {
            return ExecutionProfile::Cpu;
        }
        let dependencies = instruction.kind.dependencies();
        if dependencies.into_iter().flatten().any(|source| {
            program.instructions[source]
                .layout
                .contiguous_range()
                .is_none()
        }) {
            return ExecutionProfile::Cpu;
        }
        match &instruction.kind {
            CompiledKind::Native { .. } | CompiledKind::Constant { .. } => {
                traffic += bytes as f64;
                gpu_ns += bytes as f64 / TRANSFER_BYTES_PER_NS;
            }
            CompiledKind::Addition(_, _) => {
                traffic += 3.0 * bytes as f64;
                gpu_ns += LAUNCH_COMPLETION_NS + 3.0 * bytes as f64 / GPU_BYTES_PER_NS;
            }
            CompiledKind::Broadcast(_) => {
                traffic += bytes as f64;
                gpu_ns += LAUNCH_COMPLETION_NS + bytes as f64 / GPU_BYTES_PER_NS;
            }
            #[cfg(feature = "tensor")]
            CompiledKind::Sum(source) => {
                let count = program.instructions[*source].layout.len() as f64;
                traffic += count * size_of::<R>() as f64;
                gpu_ns += LAUNCH_COMPLETION_NS + ORDERED_SUM_NS_PER_ENTRY * count;
            }
            #[cfg(feature = "tensor")]
            CompiledKind::View(_) => continue,
        }
        payload = payload.saturating_add(bytes.max(1));
        if matches!(instruction.kind, CompiledKind::Constant { .. })
            && instruction.layout.len() != 1
        {
            payload = payload.saturating_add(size_of::<R>());
            gpu_ns += LAUNCH_COMPLETION_NS;
        }
    }
    // Include observation of retained roots in placement; no manual transfer hint.
    gpu_ns += program
        .roots
        .iter()
        .map(|root| {
            program.instructions[*root]
                .layout
                .len()
                .saturating_mul(size_of::<R>()) as f64
                / TRANSFER_BYTES_PER_NS
        })
        .sum::<f64>();
    ExecutionProfile::Portable(ImplementationEstimate {
        cpu: Duration::try_from_secs_f64(traffic / CPU_BYTES_PER_NS / 1_000_000_000.0).unwrap_or(Duration::MAX),
        gpu: Duration::try_from_secs_f64(gpu_ns / 1_000_000_000.0).unwrap_or(Duration::MAX),
        gpu_memory_bytes: payload,
        formats: vec![if size_of::<R>() == 4 { ScalarFormat::Float32 } else { ScalarFormat::Float64 }, ScalarFormat::Uint32],
        provenance: "staged-math initial conservative model: CPU 10 GB/s, GPU 100 GB/s, crossings 8 GB/s, 500 ms cold startup, 50 us/node; ordered sum 1 us/entry; performance qualification pending".into(),
    })
}

/// Registers a portable real controller only when CUDA is admitted.
pub(in crate::preparation) fn input(
    instructions: &[Instruction],
    metadata: ObjectMetadata,
    context: &ExecutionContext,
) -> Result<Option<Input<ResidentValue>>> {
    if context.gpu_capabilities().is_none() {
        return Ok(None);
    }
    macro_rules! dispatch { ($($kind:ty),*) => {$(if metadata.representation == std::any::type_name::<$kind>() {
        let program = Program::<$kind>::compile(instructions)?;
        let execution = profile(&program);
        if matches!(execution, ExecutionProfile::Cpu) { return Ok(None); }
        return Ok(Some(prepared(program, metadata, execution)));
    })*}; }
    dispatch!(f32, f64);
    Ok(None)
}
/// Reuses the typed program on native CPU or CUDA.
fn prepared<R: Real>(
    program: Program<R>,
    metadata: ObjectMetadata,
    execution: ExecutionProfile,
) -> Input<ResidentValue> {
    Input::deferred(metadata.clone(), move |context| {
        let storage = if context.target() == ExecutionTarget::Gpu {
            let mut values = evaluate(context, &program)?;
            ResidentStorage::from_payload(values.pop().flatten().expect("nonempty compiled root"))
        } else {
            runtime::evaluate(context, &program)?
        };
        Ok(ResidentValue {
            metadata: metadata.clone(),
            storage,
        })
    })
    .with_execution(execution)
}

/// Resolves a component independently of unrelated CPU-only roots.
pub(in crate::preparation) fn component(
    component: &BoundComponent,
    context: &ExecutionContext,
) -> Result<Option<(ComponentLoader, PlacementReport)>> {
    if context.gpu_capabilities().is_none() {
        return Ok(None);
    }
    macro_rules! dispatch { ($($kind:ty),*) => {$(if component.representation == std::any::type_name::<$kind>() {
        let program = Program::<$kind>::compile_roots(&component.instructions, &component.roots)?;
        let execution = profile(&program);
        if matches!(execution, ExecutionProfile::Cpu) { return Ok(None); }
        let placement = context.placement_for(execution);
        let metadata = component.metadata.clone();
        let load: ComponentLoader = Box::new(move |context| {
            let mut values = evaluate(context, &program)?;
            Ok(metadata.iter().zip(&program.roots).map(|(metadata, root)| ResidentValue {
                metadata: metadata.clone(), storage: ResidentStorage::from_payload(values[*root].take().expect("retained root")),
            }).collect())
        });
        // A CPU choice uses the existing native controller, preserving its fast path.
        if placement.target == ExecutionTarget::Cpu { return Ok(None); }
        return Ok(Some((load, placement)));
    })*}; }
    dispatch!(f32, f64);
    Ok(None)
}

/// Evaluates typed device instructions. Status readback precedes publication.
fn evaluate<R: Real>(
    context: &KernelContext<'_>,
    program: &Program<R>,
) -> staged_compute::Result<Vec<Option<GpuValue<R>>>> {
    let mut values: Vec<Option<GpuValue<R>>> = Vec::with_capacity(program.instructions.len());
    let failure = context.upload(u32::as_bytes(&vec![u32::MAX; program.instructions.len()]))?;
    for (index, instruction) in program.instructions.iter().enumerate() {
        let layout = Arc::clone(&instruction.layout);
        let bytes = layout.len().checked_mul(size_of::<R>()).ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "CUDA payload size overflow")
        })?;
        let numerical = |error| {
            staged_compute::Error::caused_by(
                Phase::Initialization,
                at_entry::<R>(
                    error,
                    instruction.object,
                    "CUDA initialization",
                    0,
                    &instruction.axes,
                ),
            )
        };
        let owner = match &instruction.kind {
            CompiledKind::Constant { token, value } => {
                let value = value
                    .get_or_init(|| R::parse_literal(token))
                    .clone()
                    .map_err(numerical)?;
                if layout.len() == 1 {
                    context.upload(R::as_bytes(&[value]))?
                } else {
                    let output = context.allocate(bytes)?;
                    if layout.len() != 0 {
                        let scalar = context.upload(R::as_bytes(&[value]))?;
                        // One finite scalar fills every destination entry; buffers
                        // are disjoint and the grid guards the final partial cube.
                        unsafe {
                            context.launch_access(
                                &[
                                    BufferAccess::read(&scalar, 0..size_of::<R>()),
                                    BufferAccess::overwrite(&output, 0..bytes),
                                ],
                                |client, handles| {
                                    kernels::broadcast::launch::<R>(
                                        client,
                                        CubeCount::Static(layout.len().div_ceil(256) as u32, 1, 1),
                                        CubeDim::new_1d(256),
                                        BufferArg::from_raw_parts(handles[0].clone(), 1),
                                        BufferArg::from_raw_parts(handles[1].clone(), layout.len()),
                                    );
                                    Ok(())
                                },
                            )?;
                        }
                        context.complete_pending()?;
                    }
                    output
                }
            }
            CompiledKind::Native {
                values: source,
                facts,
            } => {
                let source = source.get().map_err(numerical)?;
                facts
                    .get_or_init(|| {
                        let mut bounds = None;
                        for (entry, value) in source.iter().enumerate() {
                            value.validate().map_err(|error| {
                                at_entry::<R>(
                                    error,
                                    instruction.object,
                                    "native initialization",
                                    entry,
                                    &instruction.axes,
                                )
                            })?;
                            match &mut bounds {
                                Some(bounds) => R::include(bounds, *value),
                                None => bounds = Some(R::singleton(*value)),
                            }
                        }
                        Ok(bounds)
                    })
                    .clone()
                    .map_err(|error| {
                        staged_compute::Error::caused_by(Phase::Initialization, error)
                    })?;
                context.upload(R::as_bytes(source))?
            }
            #[cfg(feature = "tensor")]
            CompiledKind::View(source) => {
                values[*source].as_ref().expect("live source").owner.clone()
            }
            kind => {
                let output = context.allocate(bytes)?;
                let workgroups = u32::try_from(layout.len().div_ceil(256)).map_err(|_| {
                    staged_compute::Error::new(Phase::Preparation, "CUDA grid too large")
                })?;
                let flag = BufferAccess::modify(&failure, index * 4..(index + 1) * 4);
                let destination = BufferAccess::overwrite(&output, 0..bytes);
                match kind {
                    CompiledKind::Addition(left, right) if layout.len() != 0 => {
                        let left = values[*left].as_ref().expect("live operand");
                        let right = values[*right].as_ref().expect("live operand");
                        // Typed, disjoint output and checked contiguous argument ranges;
                        // atomic status is one aligned u32. All entries are guarded.
                        unsafe {
                            context.launch_access(
                                &[
                                    BufferAccess::read(&left.owner, left.range()),
                                    BufferAccess::read(&right.owner, right.range()),
                                    destination,
                                    flag,
                                ],
                                |client, handles| {
                                    kernels::addition::launch::<R>(
                                        client,
                                        CubeCount::Static(workgroups, 1, 1),
                                        CubeDim::new_1d(256),
                                        BufferArg::from_raw_parts(handles[0].clone(), layout.len()),
                                        BufferArg::from_raw_parts(handles[1].clone(), layout.len()),
                                        BufferArg::from_raw_parts(handles[2].clone(), layout.len()),
                                        BufferArg::from_raw_parts(handles[3].clone(), 1),
                                    );
                                    Ok(())
                                },
                            )?;
                        }
                    }
                    CompiledKind::Broadcast(source) if layout.len() != 0 => {
                        let source = values[*source].as_ref().expect("live scalar");
                        // One validated scalar and a disjoint, fully filled output.
                        unsafe {
                            context.launch_access(
                                &[
                                    BufferAccess::read(&source.owner, source.range()),
                                    destination,
                                ],
                                |client, handles| {
                                    kernels::broadcast::launch::<R>(
                                        client,
                                        CubeCount::Static(workgroups, 1, 1),
                                        CubeDim::new_1d(256),
                                        BufferArg::from_raw_parts(handles[0].clone(), 1),
                                        BufferArg::from_raw_parts(handles[1].clone(), layout.len()),
                                    );
                                    Ok(())
                                },
                            )?;
                        }
                    }
                    #[cfg(feature = "tensor")]
                    CompiledKind::Sum(source) => {
                        let source = values[*source].as_ref().expect("live reduction source");
                        // One unit preserves CPU logical accumulation order and writes
                        // exactly one result and one checked atomic failure slot.
                        unsafe {
                            context.launch_access(
                                &[
                                    BufferAccess::read(&source.owner, source.range()),
                                    destination,
                                    flag,
                                ],
                                |client, handles| {
                                    kernels::summation::launch::<R>(
                                        client,
                                        CubeCount::new_single(),
                                        CubeDim::new_1d(1),
                                        BufferArg::from_raw_parts(
                                            handles[0].clone(),
                                            source.layout.len(),
                                        ),
                                        BufferArg::from_raw_parts(handles[1].clone(), 1),
                                        BufferArg::from_raw_parts(handles[2].clone(), 1),
                                    );
                                    Ok(())
                                },
                            )?;
                        }
                    }
                    CompiledKind::Addition(_, _) | CompiledKind::Broadcast(_) => {}
                    _ => unreachable!("source instructions handled above"),
                }
                output
            }
        };
        if !program.release_after[index].is_empty() {
            context.complete_pending()?;
            for source in &program.release_after[index] {
                values[*source] = None;
            }
        }
        values.push(Some(GpuValue {
            owner,
            layout,
            representation: PhantomData,
        }));
    }
    let flags = context.read(&failure)?;
    for (index, bytes) in flags.chunks_exact(4).enumerate() {
        let entry = u32::from_ne_bytes(bytes.try_into().unwrap());
        if entry != u32::MAX {
            let instruction = &program.instructions[index];
            #[cfg(feature = "tensor")]
            let (operation, axes) = if let CompiledKind::Sum(source) = instruction.kind {
                ("summation partial sum", &program.instructions[source].axes)
            } else {
                ("tensor/scalar addition", &instruction.axes)
            };
            #[cfg(not(feature = "tensor"))]
            let (operation, axes) = ("scalar addition", &instruction.axes);
            return Err(staged_compute::Error::caused_by(
                Phase::Initialization,
                at_entry::<R>(
                    Error::new(
                        ErrorKind::Overflow,
                        "CUDA real addition produced a nonfinite result",
                    ),
                    instruction.object,
                    operation,
                    entry as usize,
                    axes,
                ),
            ));
        }
    }
    context.complete_pending()?;
    Ok(values)
}
