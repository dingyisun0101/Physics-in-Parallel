use super::{
    compiled::{CompiledKind, Program},
    element::Element,
    layout::Layout,
    plan::Instruction,
};
use crate::{
    scalar::ComplexValue,
    tensor::{
        Axis,
        selection::ResolvedSelection,
        state::{NativeSnapshot, ResidentTensor, TensorMetadata},
    },
};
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
pub(in crate::tensor) struct DenseStorage {
    /// A single dispatch at observation; typed numerical kernels have no vtable.
    payload: Box<dyn Payload>,
}

impl DenseStorage {
    /// Copies logical values at the explicit host observation boundary.
    pub(in crate::tensor) fn snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot(context)
    }
    /// Observes a logical subregion without copying the rest of its owner.
    pub(in crate::tensor) fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot_selection(context, axes, selection)
    }
}

/// Erases only the container owner, never an individual numerical value.
trait Payload: Send + Sync {
    /// Copies selected native values at the explicit observation boundary.
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot>;
    /// Applies an already checked metadata mapping before making an independent copy.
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
        let snapshot = if let Some(range) = layout.contiguous_range() {
            values[range].to_vec()
        } else {
            (0..layout.len())
                .map(|index| values[layout.position(index)])
                .collect()
        };
        Ok(NativeSnapshot::new(snapshot))
    }
}

/// Binds a typed controller once, without initializing numerical state.
pub(super) fn input(
    instructions: &[Instruction],
    metadata: TensorMetadata,
) -> crate::Result<staged_compute::Input<ResidentTensor>> {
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
    metadata: TensorMetadata,
) -> crate::Result<staged_compute::Input<ResidentTensor>> {
    let program = Program::<R>::compile(instructions)?;
    Ok(staged_compute::Input::deferred(
        metadata.clone(),
        move |context| {
            Ok(ResidentTensor {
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
    fill: impl FnOnce() -> staged_compute::Result<Vec<R>>,
) -> staged_compute::Result<Arc<HostAllocation<Vec<R>>>> {
    let bytes = length
        .checked_mul(std::mem::size_of::<R>())
        .ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "dense payload byte count overflow")
        })?;
    #[cfg(feature = "cpu")]
    {
        Ok(Arc::new(context.allocate_host(bytes, fill)?))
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
fn evaluate<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
) -> staged_compute::Result<DenseStorage>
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
                    .map_err(numerical_error)?;
                NativeValue {
                    owner: allocate(context, length, || Ok(vec![constant; length]))?,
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
                        for value in source.iter() {
                            value.validate()?;
                            match &mut bounds {
                                Some(bounds) => R::include(bounds, *value),
                                None => bounds = Some(R::singleton(*value)),
                            }
                        }
                        Ok(bounds)
                    })
                    .clone()
                    .map_err(numerical_error)?;
                let owner = allocate(context, length, || Ok(source.as_ref().clone()))?;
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
                let owner = allocate(context, length, || {
                    if let Some((left, right)) = contiguous {
                        if bounds.is_some() {
                            // The endpoint proof replaces per-entry validation; it
                            // changes neither the native addition nor its order.
                            return Ok(left_values[left]
                                .iter()
                                .zip(&right_values[right])
                                .map(|(left, right)| left.proven_addition(*right))
                                .collect());
                        }
                        return left_values[left]
                            .iter()
                            .zip(&right_values[right])
                            .map(|(left, right)| {
                                left.checked_addition(*right).map_err(numerical_error)
                            })
                            .collect();
                    }
                    (0..length)
                        .map(|index| {
                            let left = left_values[left.layout.position(index)];
                            let right = right_values[right.layout.position(index)];
                            if bounds.is_some() {
                                Ok(left.proven_addition(right))
                            } else {
                                left.checked_addition(right).map_err(numerical_error)
                            }
                        })
                        .collect()
                })?;
                NativeValue {
                    owner,
                    layout,
                    bounds,
                }
            }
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
        };
        if let Some(requirement) = instruction.integer_bounds
            && !value
                .bounds
                .is_some_and(|facts| R::within_integer_bounds(facts, &requirement))
        {
            // Inconclusive enclosing intervals require checking actual entries.
            // Initialization facts never authorize unchecked future writes.
            let entries = context.host(&value.owner)?;
            if (0..value.layout.len())
                .any(|index| !entries[value.layout.position(index)].satisfies(&requirement))
            {
                return Err(numerical_error(crate::Error::new(
                    crate::ErrorKind::Domain,
                    "initialized integer value violates its lifetime bounds",
                )));
            }
        }
        for source in &program.release_after[index] {
            values[*source] = None;
        }
        values.push(Some(value));
    }
    let root = values.pop().flatten().ok_or_else(|| {
        staged_compute::Error::new(Phase::Preparation, "empty mathematical program")
    })?;
    Ok(DenseStorage {
        payload: Box::new(root),
    })
}

/// Preserves numerical cause text while compute reports the failed lifecycle phase.
fn numerical_error(error: crate::Error) -> staged_compute::Error {
    staged_compute::Error::new(Phase::Initialization, error.to_string())
}
