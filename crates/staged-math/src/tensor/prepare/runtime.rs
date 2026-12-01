use super::plan::{Instruction, InstructionKind};
use crate::{
    scalar::{Representation, ScalarArithmetic},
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
        }
    }
    /// Returns element cardinality; an order-zero scalar has one value.
    pub(in crate::tensor) fn len(&self) -> usize {
        self.lengths.iter().product()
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
        }
    }
}

/// One launch's owned native array and its regular logical view.
struct NativeValue<R> {
    /// Allocation/admission shared only by explicit views within this launch.
    owner: Arc<HostAllocation<Vec<R>>>,
    /// Root or view addressing selected before numerical loops.
    layout: Layout,
}

/// Native CPU storage remains specialized by representation outside element loops.
pub(in crate::tensor) enum DenseStorage {
    /// Single-precision independently initialized allocation.
    F32(Arc<HostAllocation<Vec<f32>>>, Layout),
    /// Double-precision independently initialized allocation.
    F64(Arc<HostAllocation<Vec<f64>>>, Layout),
}

impl DenseStorage {
    /// Copies logical values at the explicit host observation boundary.
    pub(in crate::tensor) fn snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        match self {
            Self::F32(owner, layout) => {
                let values = context.host(owner)?;
                let snapshot = if let Some(range) = layout.contiguous_range() {
                    values[range].to_vec()
                } else {
                    (0..layout.len())
                        .map(|index| values[layout.position(index)])
                        .collect()
                };
                Ok(NativeSnapshot::F32(snapshot))
            }
            Self::F64(owner, layout) => {
                let values = context.host(owner)?;
                let snapshot = if let Some(range) = layout.contiguous_range() {
                    values[range].to_vec()
                } else {
                    (0..layout.len())
                        .map(|index| values[layout.position(index)])
                        .collect()
                };
                Ok(NativeSnapshot::F64(snapshot))
            }
        }
    }
}

/// Concrete native arithmetic selected once by the prepared representation.
trait Element: Representation + ScalarArithmetic + std::str::FromStr {
    /// Adopts only a matching typed input; never converts a foreign dtype.
    fn source(kind: &InstructionKind) -> Option<Vec<Self>>;
    /// Wraps the final owner without copying its numerical payload.
    fn storage(owner: Arc<HostAllocation<Vec<Self>>>, layout: Layout) -> DenseStorage;
}
/// Source variants stay statically typed even while graph metadata is erased.
macro_rules! element {
    ($representation:ty, $source:ident, $storage:ident) => {
        impl Element for $representation {
            fn source(kind: &InstructionKind) -> Option<Vec<Self>> {
                if let InstructionKind::$source(values) = kind {
                    Some(values.as_ref().clone())
                } else {
                    None
                }
            }
            fn storage(owner: Arc<HostAllocation<Vec<Self>>>, layout: Layout) -> DenseStorage {
                DenseStorage::$storage(owner, layout)
            }
        }
    };
}
element!(f32, NativeF32, F32);
element!(f64, NativeF64, F64);

/// Initializes through the existing compute resource/lifecycle scope.
pub(super) fn initialize(
    context: &KernelContext<'_>,
    instructions: &[Instruction],
    metadata: TensorMetadata,
) -> staged_compute::Result<ResidentTensor> {
    let storage = match metadata.representation {
        "f32" => evaluate::<f32>(context, instructions)?,
        "f64" => evaluate::<f64>(context, instructions)?,
        _ => {
            return Err(staged_compute::Error::new(
                Phase::Initialization,
                "unsupported bound dense representation",
            ));
        }
    };
    Ok(ResidentTensor { metadata, storage })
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
) -> staged_compute::Result<DenseStorage> {
    let mut values: Vec<NativeValue<R>> = Vec::with_capacity(instructions.len());
    for instruction in instructions {
        let length: usize = instruction.axes.iter().map(Axis::len).product();
        let layout = Layout::dense(&instruction.axes);
        let value = match &instruction.kind {
            InstructionKind::Constant(token) => {
                let token: String = token
                    .chars()
                    .filter(|character| !character.is_ascii_whitespace() && *character != '_')
                    .collect();
                let constant = token.parse::<R>().map_err(|_| {
                    staged_compute::Error::new(
                        Phase::Initialization,
                        "invalid or out-of-range literal for bound representation",
                    )
                })?;
                constant.validate().map_err(numerical_error)?;
                NativeValue {
                    owner: allocate(context, length, || Ok(vec![constant; length]))?,
                    layout,
                }
            }
            InstructionKind::NativeF32(_) | InstructionKind::NativeF64(_) => {
                let owner = allocate(context, length, || {
                    let source = R::source(&instruction.kind).ok_or_else(|| {
                        staged_compute::Error::new(
                            Phase::Initialization,
                            "typed source would require an implicit cast",
                        )
                    })?;
                    for value in &source {
                        value.validate().map_err(numerical_error)?;
                    }
                    Ok(source)
                })?;
                NativeValue { owner, layout }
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
                let owner = allocate(context, length, || {
                    if let Some((left, right)) = contiguous {
                        return left_values[left]
                            .iter()
                            .zip(&right_values[right])
                            .map(|(left, right)| left.addition(*right).map_err(numerical_error))
                            .collect();
                    }
                    (0..length)
                        .map(|index| {
                            left_values[left.layout.position(index)]
                                .addition(right_values[right.layout.position(index)])
                                .map_err(numerical_error)
                        })
                        .collect()
                })?;
                NativeValue { owner, layout }
            }
            InstructionKind::View(source, selection) => {
                let source_value = &values[*source];
                NativeValue {
                    owner: Arc::clone(&source_value.owner),
                    layout: source_value
                        .layout
                        .selected(&instructions[*source].axes, selection),
                }
            }
        };
        values.push(value);
    }
    let root = values.pop().ok_or_else(|| {
        staged_compute::Error::new(Phase::Preparation, "empty mathematical program")
    })?;
    Ok(R::storage(root.owner, root.layout))
}

/// Preserves numerical cause text while compute reports the failed lifecycle phase.
fn numerical_error(error: crate::Error) -> staged_compute::Error {
    staged_compute::Error::new(Phase::Initialization, error.to_string())
}
