use super::{
    element::Element,
    plan::{Instruction, InstructionKind},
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

/// Prepared regular addressing, independent of logical index origins and names.
#[derive(Clone)]
pub(in crate::tensor) struct Layout {
    /// Position of the first selected value in the owning allocation.
    base: usize,
    /// Logical result lengths in declared order.
    lengths: Vec<usize>,
    /// Once-computed physical strides for those mathematical arguments.
    strides: Vec<usize>,
    /// Prevalidated cardinality, including order-zero and empty index sets.
    length: usize,
}

impl Layout {
    /// Chooses an internal dense layout without changing mathematical axis order.
    fn dense(axes: &[Axis]) -> Self {
        let lengths: Vec<_> = axes.iter().map(Axis::len).collect();
        if lengths.contains(&0) {
            return Self {
                base: 0,
                strides: vec![0; lengths.len()],
                lengths,
                length: 0,
            };
        }
        let mut strides = vec![1; lengths.len()];
        let mut stride = 1;
        for (index, length) in lengths.iter().enumerate().rev() {
            strides[index] = stride;
            stride *= length;
        }
        Self {
            base: 0,
            lengths,
            strides,
            length: stride,
        }
    }
    /// Returns element cardinality; an order-zero scalar has one value.
    pub(in crate::tensor) fn len(&self) -> usize {
        self.length
    }
    /// Recognizes contiguous data once so core loops need no stride arithmetic.
    fn contiguous_range(&self) -> Option<std::ops::Range<usize>> {
        let length = self.len();
        if length == 0 {
            return Some(self.base..self.base);
        }
        let mut expected = 1;
        for (length, stride) in self.lengths.iter().zip(&self.strides).rev() {
            if *length > 1 && *stride != expected {
                return None;
            }
            expected *= length;
        }
        Some(self.base..self.base + length)
    }
    /// Uses prepared strides only; no names or representation tags enter this loop.
    pub(in crate::tensor) fn position(&self, mut ordinal: usize) -> usize {
        let mut position = self.base;
        for (length, stride) in self.lengths.iter().zip(&self.strides).rev() {
            position += (ordinal % length) * stride;
            ordinal /= length;
        }
        position
    }
    /// Composes a checked regular region while preserving its selected labels.
    fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Self {
        let mut base = self.base;
        let mut strides = Vec::new();
        for ((axis, range), stride) in axes.iter().zip(&selection.ranges).zip(&self.strides) {
            base += range.start * stride;
            if selection
                .axes
                .iter()
                .any(|selected| selected.name() == axis.name())
            {
                strides.push(*stride);
            }
        }
        Self {
            base,
            lengths: selection.axes.iter().map(Axis::len).collect(),
            strides,
            length: if selection.axes.iter().any(Axis::is_empty) {
                0
            } else {
                selection.axes.iter().map(Axis::len).product()
            },
        }
    }
}

/// One launch's owned native array and its regular logical view.
struct NativeValue<R: Element> {
    /// Allocation/admission shared only by explicit views within this launch.
    owner: Arc<HostAllocation<Vec<R>>>,
    /// Root or view addressing selected before numerical loops.
    layout: Layout,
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

/// Initializes through the existing compute resource/lifecycle scope.
pub(super) fn initialize(
    context: &KernelContext<'_>,
    instructions: &[Instruction],
    metadata: TensorMetadata,
) -> staged_compute::Result<ResidentTensor> {
    // The finite sealed representation registry is resolved once per launch.
    macro_rules! dispatch {
        ($($representation:ty),* $(,)?) => {
            $(if metadata.representation == std::any::type_name::<$representation>() {
                return Ok(ResidentTensor { metadata, storage: evaluate::<$representation>(context, instructions)? });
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
    Err(staged_compute::Error::new(
        Phase::Initialization,
        "unsupported bound dense representation",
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
    instructions: &[Instruction],
) -> staged_compute::Result<DenseStorage>
where
    R::Bounds: Send + Sync,
{
    let mut values: Vec<NativeValue<R>> = Vec::with_capacity(instructions.len());
    for instruction in instructions {
        let layout = Layout::dense(&instruction.axes);
        let length = layout.len();
        let value = match &instruction.kind {
            InstructionKind::Constant(token) => {
                if !crate::scalar::valid_literal_token(token, true) {
                    return Err(staged_compute::Error::new(
                        Phase::Preparation,
                        "invalid numerical literal descriptor",
                    ));
                }
                let token: String = token
                    .chars()
                    .filter(|character| !character.is_ascii_whitespace() && *character != '_')
                    .collect();
                let constant = R::parse_literal(&token).map_err(numerical_error)?;
                NativeValue {
                    owner: allocate(context, length, || Ok(vec![constant; length]))?,
                    layout,
                    bounds: Some(R::singleton(constant)),
                }
            }
            InstructionKind::Native(source) => {
                let mut bounds: Option<R::Bounds> = None;
                let owner = allocate(context, length, || {
                    let source = source.values::<R>().map_err(numerical_error)?.to_vec();
                    for value in &source {
                        value.validate().map_err(numerical_error)?;
                        match &mut bounds {
                            Some(bounds) => R::include(bounds, *value),
                            None => bounds = Some(R::singleton(*value)),
                        }
                    }
                    Ok(source)
                })?;
                NativeValue {
                    owner,
                    layout,
                    bounds,
                }
            }
            InstructionKind::Addition(left, right) => {
                let left = &values[*left];
                let right = &values[*right];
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
                            left_values[left.layout.position(index)]
                                .checked_addition(right_values[right.layout.position(index)])
                                .map_err(numerical_error)
                        })
                        .collect()
                })?;
                NativeValue {
                    owner,
                    layout,
                    bounds,
                }
            }
            InstructionKind::View(source, selection) => {
                let source_value = &values[*source];
                NativeValue {
                    owner: Arc::clone(&source_value.owner),
                    layout: source_value
                        .layout
                        .selected(&instructions[*source].axes, selection),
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
        values.push(value);
    }
    let root = values.pop().ok_or_else(|| {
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
