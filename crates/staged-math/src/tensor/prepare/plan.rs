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
    domain::{Boolean, Complex, Domain, Integer, Real},
    initialization::{InitializerKind, NativeValues},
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
    /// Declared or derived lifetime requirement, independent of initial values.
    pub integer_bounds: Option<crate::scalar::IntegerBounds>,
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
    /// Declared or derived lifetime bounds, checked on every initialized object.
    pub(super) integer_bounds: Option<crate::scalar::IntegerBounds>,
}

/// Small bound program; instruction dispatch is outside all numerical loops.
#[derive(Clone)]
pub(super) enum InstructionKind {
    /// Exact constant descriptor, converted only in initialization.
    Constant(Arc<str>),
    /// Immutable source values retain their already-selected representation.
    Native(NativeValues),
    /// Addition ties the operands' and result's representations.
    Addition(usize, usize),
    /// A metadata mapping aliases one preceding allocation within the launch.
    View(usize, ResolvedSelection),
}

impl<D: Domain> Tensor<D> {
    /// Resolves constraints and lowers numerical meaning without filling arrays.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedTensor<D>> {
        let mut instructions = Vec::new();
        let mut seen = HashMap::new();
        let mut required = None;
        gather(self, &mut instructions, &mut seen, &mut required)?;
        derive_integer_bounds(&mut instructions);
        let representation = select_representation::<D>(&instructions, required)?;
        let metadata = TensorMetadata {
            axes: Arc::clone(&self.node.axes),
            representation,
            integer_bounds: instructions
                .last()
                .and_then(|instruction| instruction.integer_bounds),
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
                    integer_bounds: instruction.integer_bounds,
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
        if let Some(bounds) = tensor.integer_bounds {
            let existing = &mut instructions[*index].integer_bounds;
            if existing.is_some_and(|existing| existing != bounds) {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "aliases of one object declare conflicting integer lifetime bounds",
                ));
            }
            *existing = Some(bounds);
        }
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
            InitializerKind::Native(values) => {
                require(required, values.representation)?;
                InstructionKind::Native(values.clone())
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
        integer_bounds: tensor.integer_bounds,
    });
    seen.insert(identity, index);
    Ok(index)
}

/// Chooses a soft default only after checking literal representability constraints.
fn select_representation<D: Domain>(
    instructions: &[Instruction],
    required: Option<&'static str>,
) -> Result<&'static str> {
    use std::any::TypeId;
    for instruction in instructions {
        if let InstructionKind::Constant(token) = &instruction.kind
            && !crate::scalar::valid_literal_token(
                token,
                TypeId::of::<D>() != TypeId::of::<Integer>(),
            )
        {
            return Err(Error::new(
                ErrorKind::Domain,
                "invalid numerical literal descriptor",
            ));
        }
    }
    if TypeId::of::<D>() == TypeId::of::<Integer>() {
        let bounds: Vec<_> = instructions
            .iter()
            .filter_map(|instruction| instruction.integer_bounds)
            .collect();
        if let Some(required) = required {
            if bounds
                .iter()
                .any(|bounds| !bounds.fits_representation(required))
            {
                return Err(Error::new(
                    ErrorKind::Representation,
                    "required integer representation cannot cover lifetime bounds",
                ));
            }
            return Ok(required);
        }
        if bounds.is_empty() {
            return Err(Error::new(
                ErrorKind::Representation,
                "integer binding requires lifetime bounds or an explicit representation; initial values alone do not prove lifetime bounds",
            ));
        }
        // Consider signed storage as well when one interval contains negatives.
        let signed = bounds
            .iter()
            .any(|bounds| bounds.includes_negative_values());
        let candidates: &[&str] = if signed {
            &["i8", "i16", "i32", "i64", "i128"]
        } else {
            &["u8", "u16", "u32", "u64", "u128"]
        };
        return candidates.iter().copied().find(|candidate| bounds.iter().all(|bounds| bounds.fits_representation(candidate))).ok_or_else(|| Error::new(ErrorKind::Representation, "no supported integer representation covers this connected component's lifetime bounds"));
    }
    if TypeId::of::<D>() == TypeId::of::<Boolean>() {
        return Ok("bool");
    }
    let complex = TypeId::of::<D>() == TypeId::of::<Complex>();
    let single = if complex {
        std::any::type_name::<crate::scalar::ComplexValue<f32>>()
    } else {
        "f32"
    };
    let double = if complex {
        std::any::type_name::<crate::scalar::ComplexValue<f64>>()
    } else {
        "f64"
    };
    let mut needs_double = false;
    for instruction in instructions {
        if let InstructionKind::Constant(token) = &instruction.kind {
            if !crate::scalar::valid_literal_token(
                token,
                TypeId::of::<D>() == TypeId::of::<Real>() || complex,
            ) {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "invalid numerical literal descriptor",
                ));
            }
            let token: String = token
                .chars()
                .filter(|character| !character.is_ascii_whitespace() && *character != '_')
                .collect();
            if !token.parse::<f64>().is_ok_and(f64::is_finite) {
                return Err(Error::new(
                    ErrorKind::Representation,
                    "literal exceeds every supported finite representation",
                ));
            }
            needs_double |= !token.parse::<f32>().is_ok_and(f32::is_finite);
        }
    }
    if required == Some(single) && needs_double {
        return Err(Error::new(
            ErrorKind::Representation,
            "finite literal does not fit the required single-precision representation",
        ));
    }
    Ok(required.unwrap_or(if needs_double { double } else { single }))
}

/// Propagates operation meanings after all aliases have supplied their constraints.
fn derive_integer_bounds(instructions: &mut [Instruction]) {
    for index in 0..instructions.len() {
        if instructions[index].integer_bounds.is_some() {
            continue;
        }
        instructions[index].integer_bounds = match instructions[index].kind {
            InstructionKind::Addition(left, right) => instructions[left]
                .integer_bounds
                .zip(instructions[right].integer_bounds)
                .and_then(|(left, right)| left.addition(right)),
            InstructionKind::View(source, _) => instructions[source].integer_bounds,
            _ => None,
        };
    }
}

/// Retains the backend phase/error explanation at the mathematical facade.
pub(in crate::tensor) fn execution_error(error: staged_compute::Error) -> Error {
    Error::new(ErrorKind::Execution, error.to_string())
}
