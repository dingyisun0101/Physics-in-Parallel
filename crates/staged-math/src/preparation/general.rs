//! Typed object DAGs separate numerical dependencies from representation equality.
use super::{
    compiled::Program,
    diagnostic::ObjectDiagnostic,
    element::Element,
    graph::BoundGraph,
    instruction::{Instruction, InstructionKind},
    runtime::{self, ResidentStorage},
    value::{ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result, object::PreparedPrimitive, scalar::ComplexValue};

/// Prepared callbacks dispatch once per object, never once per scalar entry.
pub(super) struct GeneralPlan {
    kernels: Vec<PreparedPrimitive>,
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fusion: super::cuda::fusion::FusionPlan,
    /// Report identity is attached at graph boundaries, never invented in local kernels.
    diagnostics: Vec<ObjectDiagnostic>,
    dependencies: Vec<Vec<usize>>,
    metadata: Vec<ObjectMetadata>,
    release_after: Vec<Vec<usize>>,
    roots: Vec<usize>,
}
impl GeneralPlan {
    /// Reconstructs an immutable dependency from its own saved canonical input.
    #[cfg(feature = "algorithms")]
    pub(super) fn restore_snapshot(
        &self,
        context: &staged_compute::KernelContext<'_>,
        node: usize,
        source: &ResidentValue,
    ) -> staged_compute::Result<ResidentStorage> {
        self.kernels[node](context, &[source])
            .map_err(|error| self.diagnostics[node].execution_failure(error))
    }
    /// Lowers all supported nodes without invoking source decoders or numerical work.
    pub(super) fn compile(graph: &BoundGraph) -> Result<Self> {
        let (instructions, metadata) = graph.general.as_ref().ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "heterogeneous graph metadata is missing",
            )
        })?;
        let roots = graph.report.outputs.clone();
        let mut kernels = Vec::new();
        let mut diagnostics = Vec::new();
        let mut dependencies = Vec::new();
        let mut last_use = vec![None; instructions.len()];
        for (index, instruction) in instructions.iter().enumerate() {
            let sources: Vec<_> = instruction
                .kind
                .dependencies()
                .into_iter()
                .flatten()
                .collect();
            let inputs = sources
                .iter()
                .map(|source| metadata[*source].clone())
                .collect::<Vec<_>>();
            let operation = match &instruction.kind {
                InstructionKind::Constant(_) => "constant initialization",
                InstructionKind::Native(_) => "native input initialization",
                InstructionKind::Primitive(operation, _) => operation.name(),
                InstructionKind::Addition(..) => "addition",
                InstructionKind::Broadcast(_) => "constant broadcast",
                #[cfg(feature = "tensor")]
                InstructionKind::Sum(_) => "summation",
                #[cfg(feature = "tensor")]
                InstructionKind::View(..) => "selected view",
            };
            let diagnostic = ObjectDiagnostic::new(instruction.object, operation);
            let kernel = match &instruction.kind {
                InstructionKind::Primitive(operation, _) => {
                    operation.prepare(&metadata[index], &inputs)
                }
                _ => lower_builtin(instruction, &metadata[index], &inputs),
            }
            .map_err(|error| diagnostic.preparation_failure(error))?;
            for source in &sources {
                last_use[*source] = Some(index);
            }
            kernels.push(kernel);
            diagnostics.push(diagnostic);
            dependencies.push(sources);
        }
        let mut release_after = vec![Vec::new(); instructions.len()];
        for (source, last) in last_use.into_iter().enumerate() {
            if let Some(last) = last
                && !roots.contains(&source)
            {
                release_after[last].push(source);
            }
        }
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let fusion = super::cuda::fusion::FusionPlan::compile(instructions, metadata, &roots)?;
        Ok(Self {
            kernels,
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            fusion,
            diagnostics,
            dependencies,
            metadata: metadata.clone(),
            release_after,
            roots,
        })
    }
    /// Prunes one executable region and stops traversal at fixed live-state inputs.
    pub(super) fn select(&self, roots: Vec<usize>, live: &[(usize, usize)]) -> GeneralSelection {
        let mut needed = vec![false; self.kernels.len()];
        let mut live_slots = vec![None; self.kernels.len()];
        for (node, slot) in live {
            live_slots[*node] = Some(*slot);
        }
        for root in &roots {
            needed[*root] = true;
        }
        let mut last_use = vec![None; self.kernels.len()];
        for node in (0..self.kernels.len()).rev() {
            if needed[node] && live_slots[node].is_none() {
                for dependency in &self.dependencies[node] {
                    needed[*dependency] = true;
                }
            }
        }
        let mut active = Vec::new();
        let mut inputs = Vec::new();
        for node in 0..self.kernels.len() {
            if needed[node] {
                if let Some(slot) = live_slots[node] {
                    inputs.push((node, slot));
                } else {
                    active.push(node);
                    for dependency in &self.dependencies[node] {
                        last_use[*dependency] = Some(node);
                    }
                }
            }
        }
        let mut release_after = vec![Vec::new(); self.kernels.len()];
        for (source, last) in last_use.into_iter().enumerate() {
            if let Some(last) = last
                && !roots.contains(&source)
            {
                release_after[last].push(source);
            }
        }
        GeneralSelection {
            active,
            inputs,
            release_after,
            roots,
        }
    }
    /// Evaluates dependencies in logical construction order and releases dead owners.
    pub(super) fn initialize(
        &self,
        context: &staged_compute::KernelContext<'_>,
    ) -> staged_compute::Result<Vec<ResidentValue>> {
        #[cfg(not(all(feature = "cuda", feature = "tensor")))]
        let mut values: Vec<Option<ResidentValue>> = Vec::with_capacity(self.kernels.len());
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let mut values: Vec<Option<ResidentValue>> =
            (0..self.kernels.len()).map(|_| None).collect();
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let active = if self.fusion.is_empty() {
            Vec::new()
        } else {
            vec![true; self.kernels.len()]
        };
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let mut bypassed = vec![false; active.len()];
        for (index, kernel) in self.kernels.iter().enumerate() {
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            if !active.is_empty()
                && (bypassed[index]
                    || self.fusion.execute(
                        index,
                        &active,
                        &self.roots,
                        context,
                        &mut values,
                        &mut bypassed,
                    )?)
            {
                #[cfg(feature = "cuda")]
                context.complete_pending()?;
                for source in &self.release_after[index] {
                    values[*source] = None;
                }
                continue;
            }
            let inputs = self.dependencies[index]
                .iter()
                .map(|source| {
                    values[*source]
                        .as_ref()
                        .expect("prepared dependency is live")
                })
                .collect::<Vec<_>>();
            let storage = kernel(context, &inputs)
                .map_err(|error| self.diagnostics[index].execution_failure(error))?;
            if let Some(bounds) = self.metadata[index].integer_bounds {
                validate_bounds(context, &storage, &self.metadata[index], bounds)
                    .map_err(|error| self.diagnostics[index].execution_failure(error))?;
            }
            let value = Some(ResidentValue {
                metadata: self.metadata[index].clone(),
                storage,
            });
            #[cfg(not(all(feature = "cuda", feature = "tensor")))]
            values.push(value);
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            {
                values[index] = value;
            }
            #[cfg(feature = "cuda")]
            context.complete_pending()?;
            for source in &self.release_after[index] {
                values[*source] = None;
            }
        }
        self.roots
            .iter()
            .map(|root| {
                values[*root].take().ok_or_else(|| {
                    staged_compute::Error::new(
                        staged_compute::Phase::Initialization,
                        "missing retained mathematical root",
                    )
                })
            })
            .collect()
    }
}

/// One prepared reachable subgraph, with live input slots and last-use releases fixed.
pub(super) struct GeneralSelection {
    active: Vec<usize>,
    inputs: Vec<(usize, usize)>,
    release_after: Vec<Vec<usize>>,
    roots: Vec<usize>,
}
impl GeneralSelection {
    /// Evaluates only this selected region; live values are never initialized again.
    pub(super) fn evaluate(
        &self,
        plan: &GeneralPlan,
        context: &staged_compute::KernelContext<'_>,
        live: &[ResidentValue],
    ) -> staged_compute::Result<Vec<ResidentValue>> {
        let mut values: Vec<Option<ResidentValue>> =
            (0..plan.kernels.len()).map(|_| None).collect();
        for (node, slot) in &self.inputs {
            values[*node] = Some(ResidentValue {
                metadata: live[*slot].metadata.clone(),
                storage: live[*slot].storage.alias(),
            });
        }
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let mut bypassed = if plan.fusion.is_empty() {
            Vec::new()
        } else {
            vec![false; plan.kernels.len()]
        };
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let active = {
            let mut mask = vec![false; bypassed.len()];
            if !mask.is_empty() {
                for &node in &self.active {
                    mask[node] = true;
                }
            }
            mask
        };
        for node in &self.active {
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            if !active.is_empty()
                && (bypassed[*node]
                    || plan.fusion.execute(
                        *node,
                        &active,
                        &self.roots,
                        context,
                        &mut values,
                        &mut bypassed,
                    )?)
            {
                #[cfg(feature = "cuda")]
                context.complete_pending()?;
                for source in &self.release_after[*node] {
                    values[*source] = None;
                }
                continue;
            }
            let inputs = plan.dependencies[*node]
                .iter()
                .map(|source| {
                    values[*source]
                        .as_ref()
                        .expect("prepared dependency is live")
                })
                .collect::<Vec<_>>();
            let storage = plan.kernels[*node](context, &inputs)
                .map_err(|error| plan.diagnostics[*node].execution_failure(error))?;
            if let Some(bounds) = plan.metadata[*node].integer_bounds {
                validate_bounds(context, &storage, &plan.metadata[*node], bounds)
                    .map_err(|error| plan.diagnostics[*node].execution_failure(error))?;
            }
            values[*node] = Some(ResidentValue {
                metadata: plan.metadata[*node].clone(),
                storage,
            });
            #[cfg(feature = "cuda")]
            context.complete_pending()?;
            for source in &self.release_after[*node] {
                values[*source] = None;
            }
        }
        self.roots
            .iter()
            .map(|root| {
                values[*root]
                    .as_ref()
                    .map(|value| ResidentValue {
                        metadata: value.metadata.clone(),
                        storage: value.storage.alias(),
                    })
                    .ok_or_else(|| {
                        staged_compute::Error::new(
                            staged_compute::Phase::Execution,
                            "missing retained program output",
                        )
                    })
            })
            .collect()
    }
}

/// Selects a concrete representation once before constructing a native callback.
fn lower_builtin(
    instruction: &Instruction,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<PreparedPrimitive> {
    #[cfg(feature = "cuda")]
    {
        let gpu = cuda_builtin(instruction, output, inputs)?;
        if let Some(gpu) = gpu {
            return Ok(super::cuda_select(
                output,
                inputs,
                gpu,
                lower_native_builtin(instruction, output)?,
            ));
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = inputs;
    lower_native_builtin(instruction, output)
}
/// The unchanged CPU builtin remains available to mixed and CPU-only plans.
fn lower_native_builtin(
    instruction: &Instruction,
    output: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    macro_rules! dispatch { ($($kind:ty),*)=>{$(if output.representation==std::any::type_name::<$kind>() { return builtin::<$kind>(instruction,output); })*}; }
    dispatch!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>,
        bool
    );
    Err(Error::new(
        ErrorKind::Representation,
        "unregistered primitive representation",
    ))
}
fn builtin<R: Element>(
    instruction: &Instruction,
    output: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    if matches!(
        instruction.kind,
        InstructionKind::Constant(_) | InstructionKind::Native(_)
    ) {
        let program = Program::<R>::compile(std::slice::from_ref(instruction))?;
        let storage = output.storage;
        return Ok(Box::new(move |context, _| {
            runtime::evaluate_source(context, &program, storage)
        }));
    }
    let kind = instruction.kind.clone();
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| match &kind {
        InstructionKind::Addition(_, _) => {
            let left = inputs[0].storage.read::<R>(context)?;
            let right = inputs[1].storage.read::<R>(context)?;
            produce_native!(R, context, storage, &axes, |values| {
                if let (Some(left), Some(right)) = (left.contiguous(), right.contiguous()) {
                    for (entry, (left, right)) in left.iter().zip(right).enumerate() {
                        values.push_checked(left.checked_addition(*right).map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error, "addition", entry, &axes,
                            ))
                        })?)?;
                    }
                } else {
                    for entry in 0..left.len() {
                        values.push_checked(
                            left.get(entry).checked_addition(right.get(entry)).map_err(
                                |error| {
                                    failure(super::diagnostic::at_local_entry::<R>(
                                        error, "addition", entry, &axes,
                                    ))
                                },
                            )?,
                        )?;
                    }
                }
                Ok(())
            })
        }
        InstructionKind::Broadcast(_) => {
            let source = inputs[0].storage.read::<R>(context)?;
            if source.len() != 1 {
                return Err(failure(Error::new(
                    ErrorKind::Indices,
                    "scalar broadcast source must have one value",
                )));
            }
            let value = source.get(0);
            let length = crate::domain::validate_axes(&axes).map_err(failure)?;
            produce_native!(R, context, storage, &axes, |values| {
                values.resize_checked(length, value)?;
                Ok(())
            })
        }
        #[cfg(feature = "tensor")]
        InstructionKind::View(_, selection) => Ok(inputs[0]
            .storage
            .selected(&inputs[0].metadata.axes, selection)),
        #[cfg(feature = "tensor")]
        InstructionKind::Sum(_) => {
            let source = inputs[0].storage.read::<R>(context)?;
            let sum = super::fold::summation(&source, &inputs[0].metadata.axes)?;
            produce_native!(R, context, storage, &axes, |values| {
                values.push_checked(sum)?;
                Ok(())
            })
        }
        _ => Err(failure(Error::new(
            ErrorKind::Execution,
            "unexpected builtin primitive lowering",
        ))),
    }))
}

/// Preserves native numerical categories through compute's initialization boundary.
pub(crate) fn failure(error: Error) -> staged_compute::Error {
    staged_compute::Error::caused_by(staged_compute::Phase::Initialization, error)
}

/// Result bounds remain enforceable across explicit conversions and mixed domains.
fn validate_bounds(
    context: &staged_compute::KernelContext<'_>,
    storage: &ResidentStorage,
    metadata: &ObjectMetadata,
    bounds: crate::scalar::IntegerBounds,
) -> staged_compute::Result<()> {
    #[cfg(feature = "cuda")]
    if let Some(result) = super::cuda::validate_integer_bounds(context, storage, metadata, bounds) {
        return result;
    }
    fn typed<R: Element>(
        context: &staged_compute::KernelContext<'_>,
        storage: &ResidentStorage,
        metadata: &ObjectMetadata,
        bounds: crate::scalar::IntegerBounds,
    ) -> staged_compute::Result<()> {
        let values = storage.read::<R>(context)?;
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if let Some((support, canonical)) = values.canonical_full() {
            // Every omitted entry has the identical canonical positive-zero value.
            // Keep the first invalid logical coordinate even when that zero is invalid.
            let zero = R::storage_default();
            let mut invalid = support
                .first_background()
                .filter(|_| !zero.satisfies(&bounds))
                .map(|entry| (entry, zero));
            for (entry, value) in support.positions().zip(canonical.iter().copied()) {
                if invalid.is_some_and(|(first, _)| entry >= first) {
                    break;
                }
                if !value.satisfies(&bounds) {
                    invalid = Some((entry, value));
                    break;
                }
            }
            return match invalid {
                Some((entry, value)) => Err(failure(super::diagnostic::at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        format!("value {value:?} violates fixed lifetime bounds {bounds:?}"),
                    ),
                    "integer lifetime bounds validation",
                    entry,
                    &metadata.axes,
                ))),
                None => Ok(()),
            };
        }
        for entry in 0..values.len() {
            let value = values.get(entry);
            if !value.satisfies(&bounds) {
                return Err(failure(super::diagnostic::at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        format!("value {value:?} violates fixed lifetime bounds {bounds:?}"),
                    ),
                    "integer lifetime bounds validation",
                    entry,
                    &metadata.axes,
                )));
            }
        }
        Ok(())
    }
    macro_rules! dispatch { ($($kind:ty),*)=>{$(if metadata.representation==std::any::type_name::<$kind>() { return typed::<$kind>(context,storage,metadata,bounds); })*}; }
    dispatch!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(failure(Error::new(
        ErrorKind::Domain,
        "integer lifetime bounds applied to a noninteger result",
    )))
}

/// CUDA alternatives for builtins share preparation and diagnostic reporting.
#[cfg(feature = "cuda")]
pub(super) fn cuda_builtin(
    instruction: &Instruction,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<super::PreparedCudaPrimitive>> {
    Ok(match &instruction.kind {
        InstructionKind::Addition(..) => super::cuda::binary(
            crate::object::BinaryArithmetic::Addition,
            false,
            output,
            inputs,
        )?,
        InstructionKind::Broadcast(_) => super::cuda::broadcast(output, inputs)?,
        #[cfg(feature = "tensor")]
        InstructionKind::Sum(_) => super::cuda::algebra::reduction(
            output,
            inputs,
            &[],
            &(0..inputs[0].axes.len()).collect::<Vec<_>>(),
            crate::domain::validate_axes(&inputs[0].axes)?,
        )?,
        _ => None,
    })
}
