use super::runtime;
use crate::tensor::{
    Axis, Tensor, TensorState,
    axis::validate_axes,
    definition::TensorExpression,
    selection::ResolvedSelection,
    state::{ResidentTensor, TensorMetadata},
};
use crate::{
    Error, ErrorKind, Result,
    domain::{Domain, Real},
    initialization::InitializerKind,
};
use staged_compute::{Definition, ExecutionContext, Input, Prepared};
use std::{collections::HashMap, marker::PhantomData, sync::Arc};

/// One object's representation fixed during mathematical preparation.
#[derive(Clone, Debug)]
pub struct ObjectBinding {
    /// Stable ordinal within this report, not a pointer or portable object ID.
    pub object: usize,
    /// Mathematical domain, distinct from storage representation.
    pub domain: &'static str,
    /// Selected numerical representation; immutable for initialized instances.
    pub representation: &'static str,
    /// Mathematical axes, independently of physical strides.
    pub axes: Arc<[Axis]>,
}

/// Per-object binding evidence available before numerical state is filled.
#[derive(Clone, Debug)]
pub struct BindingReport {
    /// Every reachable object, including view definitions and shared dependencies.
    pub objects: Vec<ObjectBinding>,
}

/// A prepared computation that can initialize independent numerical owners.
pub struct PreparedTensor<D: Domain> {
    /// Backend lifecycle; numerical policy is already fixed by the math owner.
    compute: Prepared<ResidentTensor>,
    /// Binding information independent of live numerical values.
    report: BindingReport,
    /// Root metadata used by borrowed ready views.
    metadata: TensorMetadata,
    /// Mathematical domain, with no per-element runtime tag.
    domain: PhantomData<D>,
}

impl<D: Domain> PreparedTensor<D> {
    /// Borrows all bindings without initializing arrays or requesting observation.
    pub fn binding_report(&self) -> &BindingReport {
        &self.report
    }
    /// Allocates and fills one independent instance using the fixed plan.
    pub fn initialize(&self) -> Result<TensorState<D>> {
        Ok(TensorState {
            instance: self.compute.initialize().map_err(execution_error)?,
            metadata: self.metadata.clone(),
            domain: PhantomData,
        })
    }
}

/// One mathematical instruction, with all index names already resolved.
#[derive(Clone)]
pub(super) struct Instruction {
    /// Mathematical result signature, not byte layout.
    pub(super) axes: Arc<[Axis]>,
    /// Selected source or numerical meaning.
    pub(super) kind: InstructionKind,
}

/// Small bound program; instruction dispatch is outside all numerical loops.
#[derive(Clone)]
pub(super) enum InstructionKind {
    /// Exact constant descriptor, converted only in initialization.
    Constant(Arc<str>),
    /// Immutable source values retain their already-selected precision.
    NativeF32(Arc<Vec<f32>>),
    /// Immutable double source values cannot be silently narrowed.
    NativeF64(Arc<Vec<f64>>),
    /// Addition ties the operands' and result's representations.
    Addition(usize, usize),
    /// A metadata mapping aliases one preceding allocation within the launch.
    View(usize, ResolvedSelection),
}

impl<D: Domain> Tensor<D> {
    /// Resolves constraints and lowers numerical meaning without filling arrays.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedTensor<D>> {
        if std::any::TypeId::of::<D>() != std::any::TypeId::of::<Real>() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "this phase implements staged dense execution for Real only; native scalar integer/Boolean/Complex APIs are independent",
            ));
        }
        let mut instructions = Vec::new();
        let mut seen = HashMap::new();
        let mut required = None;
        gather(self, &mut instructions, &mut seen, &mut required)?;
        let representation = required.unwrap_or("f32");
        if representation != "f32" && representation != "f64" {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "requested representation has no dense lowering in this phase",
            ));
        }
        let metadata = TensorMetadata {
            axes: Arc::clone(&self.node.axes),
            representation,
        };
        let report = BindingReport {
            objects: instructions
                .iter()
                .enumerate()
                .map(|(object, instruction)| ObjectBinding {
                    object,
                    domain: D::NAME,
                    representation,
                    axes: Arc::clone(&instruction.axes),
                })
                .collect(),
        };
        let fixed_metadata = metadata.clone();
        let definition = Definition::input(Input::deferred(metadata.clone(), move |scope| {
            runtime::initialize(scope, &instructions, fixed_metadata.clone())
        }));
        Ok(PreparedTensor {
            compute: definition.prepare(context).map_err(execution_error)?,
            report,
            metadata,
            domain: PhantomData,
        })
    }
    /// Prepares and initializes once without exposing intermediate machinery.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<TensorState<D>> {
        self.prepare(context)?.initialize()
    }
}

/// Enforces equality constraints in this connected addition/view component.
/// Other mathematical operations add their own relationships in later phases.
fn require(selected: &mut Option<&'static str>, next: &'static str) -> Result<()> {
    if selected.is_some_and(|previous| previous != next) {
        return Err(Error::new(
            ErrorKind::Representation,
            "connected operands have conflicting bound or first-binding representations; request an explicit conversion",
        ));
    }
    *selected = Some(next);
    Ok(())
}

/// Gathers alias constraints before deduplicating identity, avoiding lost requests.
fn gather<D: Domain>(
    tensor: &Tensor<D>,
    instructions: &mut Vec<Instruction>,
    seen: &mut HashMap<usize, usize>,
    required: &mut Option<&'static str>,
) -> Result<usize> {
    if let Some(representation) = tensor.representation {
        require(required, representation)?;
    }
    let identity = Arc::as_ptr(&tensor.node) as usize;
    if let Some(index) = seen.get(&identity) {
        return Ok(*index);
    }
    validate_axes(tensor.axes())?;
    let kind = match &tensor.node.expression {
        TensorExpression::Initialize(initializer) => match &initializer.kind {
            InitializerKind::Zero(_) => InstructionKind::Constant(Arc::from("0")),
            InitializerKind::One(_) => InstructionKind::Constant(Arc::from("1")),
            InitializerKind::Constant(scalar) => {
                InstructionKind::Constant(Arc::from(scalar.literal().token()))
            }
            InitializerKind::NativeF32(values) => {
                require(required, "f32")?;
                InstructionKind::NativeF32(Arc::clone(values))
            }
            InitializerKind::NativeF64(values) => {
                require(required, "f64")?;
                InstructionKind::NativeF64(Arc::clone(values))
            }
        },
        TensorExpression::Addition(left, right) => InstructionKind::Addition(
            gather(left, instructions, seen, required)?,
            gather(right, instructions, seen, required)?,
        ),
        TensorExpression::View(source, selection) => InstructionKind::View(
            gather(source, instructions, seen, required)?,
            selection.clone(),
        ),
    };
    let index = instructions.len();
    instructions.push(Instruction {
        axes: Arc::clone(&tensor.node.axes),
        kind,
    });
    seen.insert(identity, index);
    Ok(index)
}

/// Retains the backend phase/error explanation at the mathematical facade.
pub(in crate::tensor) fn execution_error(error: staged_compute::Error) -> Error {
    Error::new(ErrorKind::Execution, error.to_string())
}
