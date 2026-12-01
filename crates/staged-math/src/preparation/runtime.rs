use super::diagnostic::at_entry;
use super::value::{NativeSnapshot, ObjectMetadata, ResidentValue};
use super::{
    compiled::{CompiledKind, Program},
    element::Element,
    instruction::Instruction,
    layout::Layout,
};
#[cfg(feature = "tensor")]
use crate::domain::{Axis, ResolvedSelection};
use crate::scalar::ComplexValue;
use staged_compute::{HostAllocation, KernelContext, Phase};
use std::sync::Arc;

/// One launch's owned native array and its regular logical view.
struct NativeValue<R: Element> {
    /// Allocation/admission shared only by explicit views within this launch.
    owner: Arc<HostAllocation<Vec<R>>>,
    /// Root or view addressing selected before numerical loops.
    layout: Arc<Layout>,
    /// Initialization-local range; a view may conservatively inherit its owner.
    bounds: Option<R::Bounds>,
}

/// Native CPU storage remains specialized by representation outside element loops.
pub(crate) struct DenseStorage {
    /// A single dispatch at observation; typed numerical kernels have no vtable.
    payload: Box<dyn Payload>,
}

impl DenseStorage {
    /// Erases one typed backend owner, retaining no per-entry dynamic dispatch.
    #[cfg(feature = "cuda")]
    pub(super) fn from_payload(payload: impl Payload + 'static) -> Self {
        Self {
            payload: Box::new(payload),
        }
    }
    pub(crate) fn buffers(&self) -> Vec<staged_compute::Buffer> {
        self.payload.buffers()
    }
    /// Copies logical values at the explicit host observation boundary.
    pub(crate) fn snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot(context)
    }
    /// Observes a logical subregion without copying the rest of its owner.
    #[cfg(feature = "tensor")]
    pub(crate) fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot_selection(context, axes, selection)
    }
}

/// Erases only the container owner, never an individual numerical value.
pub(super) trait Payload: Send + Sync {
    /// Resident backend allocations; native CPU storage has no opaque buffers.
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
    /// Copies selected native values at the explicit observation boundary.
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot>;
    /// Applies an already checked metadata mapping before making an independent copy.
    #[cfg(feature = "tensor")]
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot>;
}

impl<R: Element> Payload for NativeValue<R>
where
    R::Bounds: Send + Sync,
{
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout)
    }
    #[cfg(feature = "tensor")]
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout.selected(axes, selection))
    }
}

impl<R: Element> NativeValue<R> {
    /// Copies the requested logical mapping; no alias escapes observation.
    fn snapshot_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
    ) -> staged_compute::Result<NativeSnapshot> {
        let values = context.host(&self.owner)?;
        let mut snapshot = empty_buffer(layout.len(), Phase::Observation)?;
        if let Some(range) = layout.contiguous_range() {
            snapshot.extend_from_slice(&values[range]);
        } else {
            snapshot.extend((0..layout.len()).map(|index| values[layout.position(index)]));
        }
        Ok(NativeSnapshot::new(snapshot))
    }
}

/// Binds a typed controller once, without initializing numerical state.
pub(super) fn input(
    instructions: &[Instruction],
    metadata: ObjectMetadata,
    context: &staged_compute::ExecutionContext,
) -> crate::Result<staged_compute::Input<ResidentValue>> {
    #[cfg(feature = "cuda")]
    if let Some(input) = super::cuda::input(instructions, metadata.clone(), context)? {
        return Ok(input);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = context;
    // The sealed representation registry is resolved once during preparation.
    macro_rules! dispatch {
        ($($representation:ty),* $(,)?) => {
            $(if metadata.representation == std::any::type_name::<$representation>() {
                return prepared_input::<$representation>(instructions, metadata);
            })*
        };
    }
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
    Err(crate::Error::new(
        crate::ErrorKind::Unsupported,
        "unsupported bound dense representation",
    ))
}

/// Keeps static R in the compiled controller shared by independent launches.
fn prepared_input<R: Element>(
    instructions: &[Instruction],
    metadata: ObjectMetadata,
) -> crate::Result<staged_compute::Input<ResidentValue>> {
    let program = Program::<R>::compile(instructions)?;
    Ok(staged_compute::Input::deferred(
        metadata.clone(),
        move |context| {
            Ok(ResidentValue {
                metadata: metadata.clone(),
                storage: evaluate(context, &program)?,
            })
        },
    ))
}

/// Reserves owned payload before filling, with no numerical allocation in prepare.
fn allocate<R>(
    context: &KernelContext<'_>,
    length: usize,
    fill: impl FnOnce(&mut Vec<R>) -> staged_compute::Result<()>,
) -> staged_compute::Result<Arc<HostAllocation<Vec<R>>>> {
    let bytes = length
        .checked_mul(std::mem::size_of::<R>())
        .ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "dense payload byte count overflow")
        })?;
    #[cfg(feature = "cpu")]
    {
        Ok(Arc::new(context.allocate_host(bytes, || {
            let mut values = empty_buffer(length, Phase::Resource)?;
            fill(&mut values)?;
            Ok(values)
        })?))
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (context, bytes, fill);
        Err(staged_compute::Error::new(
            Phase::Backend,
            "native dense initialization requires the cpu feature",
        ))
    }
}

/// Evaluates compiled instructions; each arithmetic loop has one concrete R.
fn evaluate_values<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
) -> staged_compute::Result<Vec<Option<NativeValue<R>>>>
where
    R::Bounds: Send + Sync,
{
    let mut values: Vec<Option<NativeValue<R>>> = Vec::with_capacity(program.instructions.len());
    for (index, instruction) in program.instructions.iter().enumerate() {
        let layout = Arc::clone(&instruction.layout);
        let length = layout.len();
        let value = match &instruction.kind {
            CompiledKind::Constant { token, value } => {
                let constant = value
                    .get_or_init(|| R::parse_literal(token))
                    .clone()
                    .map_err(|error| {
                        numerical_error(at_entry::<R>(
                            error,
                            instruction.object,
                            "constant initialization",
                            0,
                            &[],
                        ))
                    })?;
                NativeValue {
                    owner: allocate(context, length, |output| {
                        output.resize(length, constant);
                        Ok(())
                    })?,
                    layout,
                    bounds: Some(R::singleton(constant)),
                }
            }
            CompiledKind::Native {
                values: source,
                facts,
            } => {
                // The source is immutable and R/policy are fixed for this plan.
                // Cache facts, never a mutable resident allocation or resource lease.
                let bounds = facts
                    .get_or_init(|| {
                        let mut bounds: Option<R::Bounds> = None;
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
                    .map_err(numerical_error)?;
                let owner = allocate(context, length, |output| {
                    output.extend_from_slice(source);
                    Ok(())
                })?;
                NativeValue {
                    owner,
                    layout,
                    bounds,
                }
            }
            CompiledKind::Addition(left, right) => {
                let left = values[*left]
                    .as_ref()
                    .expect("compiled operand is still live");
                let right = values[*right]
                    .as_ref()
                    .expect("compiled operand is still live");
                let left_values = context.host(&left.owner)?;
                let right_values = context.host(&right.owner)?;
                let contiguous = left
                    .layout
                    .contiguous_range()
                    .zip(right.layout.contiguous_range());
                let bounds = left
                    .bounds
                    .zip(right.bounds)
                    .and_then(|(left, right)| R::addition_bounds(left, right));
                let owner = allocate(context, length, |output| {
                    if let Some((left, right)) = contiguous {
                        if bounds.is_some() {
                            output.extend(
                                left_values[left]
                                    .iter()
                                    .zip(&right_values[right])
                                    .map(|(left, right)| left.native_addition(*right)),
                            );
                            return Ok(());
                        }
                        for (entry, (left, right)) in left_values[left]
                            .iter()
                            .zip(&right_values[right])
                            .enumerate()
                        {
                            output.push(left.checked_addition(*right).map_err(|error| {
                                numerical_error(at_entry::<R>(
                                    error,
                                    instruction.object,
                                    "tensor/scalar addition",
                                    entry,
                                    &instruction.axes,
                                ))
                            })?);
                        }
                        return Ok(());
                    }
                    for entry in 0..length {
                        let left = left_values[left.layout.position(entry)];
                        let right = right_values[right.layout.position(entry)];
                        output.push(if bounds.is_some() {
                            left.native_addition(right)
                        } else {
                            left.checked_addition(right).map_err(|error| {
                                numerical_error(at_entry::<R>(
                                    error,
                                    instruction.object,
                                    "tensor/scalar addition",
                                    entry,
                                    &instruction.axes,
                                ))
                            })?
                        });
                    }
                    Ok(())
                })?;
                NativeValue {
                    owner,
                    layout,
                    bounds,
                }
            }
            #[cfg(feature = "tensor")]
            CompiledKind::View(source) => {
                let source_value = values[*source]
                    .as_ref()
                    .expect("compiled view source is still live");
                NativeValue {
                    owner: Arc::clone(&source_value.owner),
                    layout,
                    bounds: source_value.bounds,
                }
            }
            CompiledKind::Broadcast(source) => {
                let source = values[*source]
                    .as_ref()
                    .expect("compiled scalar source is live");
                let source_values = context.host(&source.owner)?;
                let constant = source_values[source.layout.position(0)];
                NativeValue {
                    owner: allocate(context, length, |output| {
                        output.resize(length, constant);
                        Ok(())
                    })?,
                    layout,
                    bounds: source.bounds,
                }
            }
            #[cfg(feature = "tensor")]
            CompiledKind::Sum(source) => {
                let source_axes = &program.instructions[*source].axes;
                let source = values[*source]
                    .as_ref()
                    .expect("compiled reduction source is live");
                let entries = context.host(&source.owner)?;
                let zero = R::parse_literal("0").map_err(numerical_error)?;
                let mut sum = zero;
                let integer_proof = source.bounds.and_then(|bounds| {
                    R::integer_summation_bounds(bounds, source.layout.len(), zero)
                });
                let entry_error = |error, entry| {
                    numerical_error(at_entry::<R>(
                        error,
                        instruction.object,
                        "summation partial sum",
                        entry,
                        source_axes,
                    ))
                };
                if R::SUM_CHECK_AT_END || integer_proof.is_some() {
                    if let Some(range) = source.layout.contiguous_range() {
                        for value in &entries[range] {
                            sum = sum.native_addition(*value);
                        }
                    } else {
                        for entry in 0..source.layout.len() {
                            sum = sum.native_addition(entries[source.layout.position(entry)]);
                        }
                    }
                    if sum.validate().is_err() {
                        // Nonfinite addition-only partials cannot become finite again.
                        // Replay only a failed fold to locate its first unsafe entry.
                        let mut partial = zero;
                        for entry in 0..source.layout.len() {
                            partial = partial
                                .checked_addition(entries[source.layout.position(entry)])
                                .map_err(|error| entry_error(error, entry))?;
                        }
                        return Err(numerical_error(crate::Error::new(
                            crate::ErrorKind::Overflow,
                            "summation result is nonfinite",
                        )));
                    }
                } else if let Some(range) = source.layout.contiguous_range() {
                    for (entry, value) in entries[range].iter().enumerate() {
                        sum = sum
                            .checked_addition(*value)
                            .map_err(|error| entry_error(error, entry))?;
                    }
                } else {
                    for entry in 0..source.layout.len() {
                        sum = sum
                            .checked_addition(entries[source.layout.position(entry)])
                            .map_err(|error| entry_error(error, entry))?;
                    }
                }
                NativeValue {
                    owner: allocate(context, 1, |output| {
                        output.push(sum);
                        Ok(())
                    })?,
                    layout,
                    bounds: Some(R::singleton(sum)),
                }
            }
        };
        if let Some(requirement) = instruction.integer_bounds
            && !value
                .bounds
                .is_some_and(|facts| R::within_integer_bounds(facts, &requirement))
        {
            // Inconclusive enclosing intervals require checking actual entries.
            // Initialization facts never authorize unchecked future writes.
            let entries = context.host(&value.owner)?;
            if let Some(entry) = (0..value.layout.len())
                .find(|entry| !entries[value.layout.position(*entry)].satisfies(&requirement))
            {
                return Err(numerical_error(at_entry::<R>(
                    crate::Error::new(
                        crate::ErrorKind::Domain,
                        format!(
                            "value {:?} violates lifetime bounds {requirement:?}",
                            entries[value.layout.position(entry)]
                        ),
                    ),
                    instruction.object,
                    "integer requirement",
                    entry,
                    &instruction.axes,
                )));
            }
        }
        for source in &program.release_after[index] {
            values[*source] = None;
        }
        values.push(Some(value));
    }
    Ok(values)
}

/// The standalone owner keeps its existing allocation-free output selection.
pub(super) fn evaluate<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
) -> staged_compute::Result<DenseStorage> {
    let mut values = evaluate_values(context, program)?;
    let root = values.pop().flatten().ok_or_else(|| {
        staged_compute::Error::new(Phase::Preparation, "empty mathematical program")
    })?;
    Ok(DenseStorage {
        payload: Box::new(root),
    })
}

/// Preserves numerical cause text while compute reports the failed lifecycle phase.
fn numerical_error(error: crate::Error) -> staged_compute::Error {
    staged_compute::Error::caused_by(Phase::Initialization, error)
}

/// Uses Rust's fallible allocation API so address/capacity and allocator failures
/// become errors before initialization or observation publishes a result.
fn empty_buffer<R>(length: usize, phase: Phase) -> staged_compute::Result<Vec<R>> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|error| {
        staged_compute::Error::caused_by(phase, error).in_operation(format!(
            "allocate {length} {} entries",
            std::any::type_name::<R>()
        ))
    })?;
    Ok(values)
}

/// Erases only one already compiled component controller, not numerical entries.
pub(super) type ComponentLoader =
    Box<dyn Fn(&KernelContext<'_>) -> staged_compute::Result<Vec<ResidentValue>> + Send + Sync>;

/// Resolves the representation once, reusing the same typed kernels as standalone owners.
pub(super) fn component(
    component: &super::graph::BoundComponent,
    context: &staged_compute::ExecutionContext,
) -> crate::Result<(ComponentLoader, staged_compute::PlacementReport)> {
    #[cfg(feature = "cuda")]
    if let Some(component) = super::cuda::component(component, context)? {
        return Ok(component);
    }
    let placement = context.placement_for(staged_compute::ExecutionProfile::Cpu);
    macro_rules! dispatch {
        ($($representation:ty),* $(,)?) => {$(if component.representation == std::any::type_name::<$representation>() {
            return Ok((compiled_component::<$representation>(component)?, placement));
        })*};
    }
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
    Err(crate::Error::new(
        crate::ErrorKind::Unsupported,
        "unsupported bound component representation",
    ))
}
fn compiled_component<R: Element>(
    component: &super::graph::BoundComponent,
) -> crate::Result<ComponentLoader> {
    let program = Program::<R>::compile_roots(&component.instructions, &component.roots)?;
    let metadata = component.metadata.clone();
    Ok(Box::new(move |context| {
        let mut values = evaluate_values(context, &program)?;
        metadata
            .iter()
            .zip(&program.roots)
            .map(|(metadata, root)| {
                let root = values[*root].take().ok_or_else(|| {
                    staged_compute::Error::new(
                        Phase::Initialization,
                        "requested mathematical output was not retained",
                    )
                })?;
                Ok(ResidentValue {
                    metadata: metadata.clone(),
                    storage: DenseStorage {
                        payload: Box::new(root),
                    },
                })
            })
            .collect()
    }))
}
