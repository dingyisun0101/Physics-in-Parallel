use super::{collector::CapturedObject, graph, runtime};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Domain},
    object::ObjectDefinition,
    preparation::value::{ObjectMetadata, ResidentValue},
};
use staged_compute::{Definition, ExecutionContext, Prepared};
use std::{marker::PhantomData, sync::Arc};

/// Fixed upper-bound reservation for one algorithm, excluding its inputs and public result.
/// Dense working arrays do not change the source owner's storage or numerical representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorkingStorageRequirement {
    /// Concrete algorithm or operation that owns this reservation.
    pub operation: &'static str,
    /// Internal numerical working format, independently of source/result storage.
    pub storage: &'static str,
    /// Bytes retained with reusable factors, including their canonical operator copy.
    pub retained_bytes: usize,
    /// Additional temporary bytes reserved while the algorithm runs.
    pub temporary_bytes: usize,
    /// Whether a non-dense operand makes the explicit dense-workspace choice necessary.
    pub explicit_choice_required: bool,
    /// Whether the caller supplied that choice for this operation.
    pub explicit_choice_supplied: bool,
}

/// One object's representation fixed during mathematical preparation.
#[derive(Clone, Debug)]
pub struct ObjectBinding {
    /// Stable ordinal within this report, not a pointer or portable object ID.
    pub object: usize,
    /// Equality component; independent components can select different widths.
    pub component: usize,
    /// Mathematical domain, distinct from storage representation.
    pub domain: &'static str,
    /// Selected numerical representation; immutable for initialized instances.
    pub representation: &'static str,
    /// Selected resident format, independently of numerical precision and device placement.
    pub storage: &'static str,
    /// Mathematical axes, independently of physical strides.
    pub axes: Arc<[Axis]>,
    /// Declared or derived lifetime requirement, independent of initial values.
    pub integer_bounds: Option<crate::scalar::IntegerBounds>,
    /// Algorithm accumulator requirements, distinct from the stored result's bounds.
    pub intermediate_integer_bounds: Option<crate::scalar::IntegerBounds>,
    /// Algorithm-owned working arrays, estimated before numerical initialization.
    pub working_storage: Option<WorkingStorageRequirement>,
}

/// Native mathematical alternatives; eligibility does not claim a GPU launch.
#[derive(Clone, Debug)]
pub struct OperationPlacement {
    /// Stable object ordinal in this binding report.
    pub object: usize,
    /// Mathematical operation, independent of its implementation provider.
    pub operation: &'static str,
    /// This build supplies a CUDA implementation for the bound metadata.
    pub gpu_implementation: bool,
    /// The accepted environment supplies the required GPU and optional runtimes.
    pub gpu_available: bool,
    /// Eligibility limit or the conditions used by automatic runtime selection.
    pub reason: String,
}

/// Per-object binding evidence available before numerical state is filled.
#[derive(Clone, Debug)]
pub struct BindingReport {
    /// Every reachable object, including view definitions and shared dependencies.
    pub objects: Vec<ObjectBinding>,
    /// Explicitly retained output object ordinals, with aliases deduplicated.
    pub outputs: Vec<usize>,
    /// Mathematical alternatives in generalized graphs. Selection may vary with
    /// current residency; eligibility never counts as actual GPU execution.
    pub operations: Vec<OperationPlacement>,
    /// Prepared controller placement for each equality component. Generalized
    /// host controllers dispatch the alternatives described by `operations`.
    pub placements: Vec<staged_compute::PlacementReport>,
}

impl<D: Domain> ObjectDefinition<D> {
    /// Uses the same resolver as collections, retaining the existing single-owner path.
    pub(crate) fn prepare(&self, context: &ExecutionContext) -> Result<PreparedObject<D>> {
        self.prepare_root(CapturedObject::new(self.clone()), context)
    }
    /// Resolves an independent input binding without modifying any shared definition.
    pub(crate) fn prepare_from(
        &self,
        source: Self,
        context: &ExecutionContext,
    ) -> Result<PreparedObject<D>> {
        let root = CapturedObject::new(self.clone()).with_source(CapturedObject::new(source))?;
        self.prepare_root(root, context)
    }
    fn prepare_root(
        &self,
        root: CapturedObject,
        context: &ExecutionContext,
    ) -> Result<PreparedObject<D>> {
        let mut graph = graph::bind(&[root])?;
        if graph.general.is_some() {
            let program = super::general::GeneralPlan::compile(&graph)?;
            graph.report.operations = super::placement::operations(&graph, context)?;
            let metadata = graph.metadata[0].clone();
            let output = metadata.clone();
            let input = staged_compute::Input::deferred(output, move |context| {
                program.instantiate(context)?.pop().ok_or_else(|| {
                    staged_compute::Error::new(
                        staged_compute::Phase::Initialization,
                        "missing primitive result",
                    )
                })
            })
            .with_execution(staged_compute::ExecutionProfile::Control);
            let compute = Definition::input(input)
                .prepare(context)
                .map_err(execution_error)?;
            graph.report.placements = graph
                .components
                .iter()
                .map(|_| context.placement_for(staged_compute::ExecutionProfile::Control))
                .collect();
            return Ok(PreparedObject {
                compute,
                report: graph.report,
                metadata,
                domain: PhantomData,
            });
        }
        let component = &graph.components[0];
        let metadata = graph.metadata[0].clone();
        let definition = Definition::input(runtime::input(
            &component.instructions,
            metadata.clone(),
            context,
        )?);
        let compute = definition.prepare(context).map_err(execution_error)?;
        graph
            .report
            .placements
            .push(compute.placement_report().clone());
        Ok(PreparedObject {
            compute,
            report: graph.report,
            metadata,
            domain: PhantomData,
        })
    }
}

/// A prepared computation that can instantiate independent numerical owners.
pub(crate) struct PreparedObject<D: Domain> {
    /// Backend lifecycle; numerical policy is already fixed by the math owner.
    pub(crate) compute: Prepared<ResidentValue>,
    /// Binding information independent of live numerical values.
    pub(crate) report: BindingReport,
    /// Root metadata used by borrowed ready views.
    pub(crate) metadata: ObjectMetadata,
    /// Mathematical domain, with no per-element runtime tag.
    domain: PhantomData<D>,
}

impl<D: Domain> PreparedObject<D> {
    /// Borrows all bindings without initializing arrays or requesting observation.
    pub fn binding_report(&self) -> &BindingReport {
        &self.report
    }
    /// Allocates and fills one independent instance using the fixed plan.
    pub(crate) fn instantiate(&self) -> Result<staged_compute::Instance<ResidentValue>> {
        self.compute.initialize().map_err(execution_error)
    }
}

/// Retains the backend phase/error explanation at the mathematical facade.
pub(crate) fn execution_error(error: staged_compute::Error) -> Error {
    // Preserve machine-readable numerical causes through the backend boundary.
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        if let Some(numerical) = cause.downcast_ref::<Error>() {
            return Error::new(numerical.kind(), error.to_string());
        }
        source = cause.source();
    }
    Error::new(ErrorKind::Execution, error.to_string())
}
