use crate::{
    Result,
    preparation::runtime::ResidentStorage,
    preparation::{
        CapturedObject,
        value::{ObjectMetadata, ResidentValue},
    },
};
use std::sync::Arc;

/// Binding relationship supplied by an operation's mathematical meaning.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BindingRelation {
    /// Every operand and the result have one unchanged representation.
    SameRepresentation,
    /// Result matches one selected operand; other data inputs keep independent domains.
    #[cfg(feature = "structures")]
    InputRepresentation(usize),
    /// Preserves a field operand's precision; Integer introduces a new real width.
    FieldOperandComponentWidth(usize),
    /// Supplied magnitudes preserve Integer or use an explicitly Real destination.
    Magnitude(usize),
    /// Every operand and result share component precision while retaining their mathematical domains.
    ComponentWidths,
    /// Preserves field precision and prefers an intrinsic codomain after hard requirements.
    #[cfg(feature = "transforms")]
    ComponentWidthsPreferResult(crate::domain::DomainKind),
    /// Explicit inclusion: equal domains share dtype; Real into Complex preserves component precision.
    DomainInclusion(usize),
    /// Equates Real/Complex component widths only for a parameter prefix, excluding counters.
    #[cfg(feature = "algorithms")]
    ComponentWidthsPrefix(usize),
    /// Couples a parameter prefix only when the resolved result is Real or Complex.
    #[cfg(feature = "algorithms")]
    FieldResultComponentWidthsPrefix(usize),
    /// An explicit conversion or independent mathematical result has its own binding.
    Independent,
}

/// A mathematical primitive validates metadata and lowers without filling values.
pub(crate) trait Primitive: Send + Sync + std::fmt::Debug {
    /// Precise operation name for diagnostics.
    fn name(&self) -> &'static str;
    /// Equality or component-width requirements, distinct from data dependencies.
    fn binding(&self) -> BindingRelation;
    /// Admissible mathematical result domains, checked even for empty objects.
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::ALL
    }
    /// Operand rules are distinct from dtype equality and explicit codomain relationships.
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainSet::ALL
    }
    /// New mathematical results default to dense storage unless their family preserves its receiver.
    fn storage(&self) -> super::StorageRule {
        super::StorageRule::Fixed(super::Storage::Dense)
    }
    /// Reports algorithm-owned arrays without filling values or reserving resources.
    fn working_storage(
        &self,
        _: &ObjectMetadata,
        _: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::WorkingStorageRequirement>> {
        Ok(None)
    }
    /// Derives complete lifetime bounds when the operation can prove them.
    fn integer_bounds(
        &self,
        _: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        None
    }
    /// Bounds required intermediate arithmetic independently of a tighter result requirement.
    fn intermediate_integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        self.integer_bounds(inputs)
    }
    /// Refines lifetime proofs using fixed storage without inspecting numerical values.
    fn integer_bounds_with_storage(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
        _: &[super::Storage],
    ) -> Option<crate::scalar::IntegerBounds> {
        self.integer_bounds(inputs)
    }
    /// Refines intermediate proofs independently of an explicit result requirement.
    fn intermediate_integer_bounds_with_storage(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
        _: &[super::Storage],
    ) -> Option<crate::scalar::IntegerBounds> {
        self.intermediate_integer_bounds(inputs)
    }
    /// Identifies regular permutation aliases for retained-state overlap proofs.
    #[cfg(feature = "tensor")]
    fn permutation_alias(&self) -> Option<&[usize]> {
        None
    }
    /// An immutable numerical dependency retained once per initialized run.
    /// Its snapshot is a canonical source accepted by this unary operation to rebuild it.
    #[cfg(feature = "algorithms")]
    fn is_run_snapshot(&self) -> bool {
        false
    }
    /// Validates mathematical domains before lowering a concrete typed controller.
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        crate::preparation::validate_primitive_domains(self, output, inputs)?;
        let cpu = self.lower(output, inputs)?;
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.cuda_lower(output, inputs)? {
            return Ok(crate::preparation::cuda_select(output, inputs, gpu, cpu));
        }
        Ok(cpu)
    }
    /// A pure local recurrence may be fused only while all intermediate results
    /// remain private and every external operand is already initialized.
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fn elementwise(&self) -> Option<super::ElementwiseMeaning> {
        None
    }
    /// Optional checked device implementation; unsupported formats retain the CPU path.
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        _: &ObjectMetadata,
        _: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        Ok(None)
    }
    /// Lowers validated metadata; never call this directly instead of `prepare`.
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive>;
}

/// One object-boundary dispatch; scalar loops inside it remain statically typed.
pub(crate) type PreparedPrimitive = Box<
    dyn Fn(
            &staged_compute::KernelContext<'_>,
            &[&ResidentValue],
        ) -> staged_compute::Result<ResidentStorage>
        + Send
        + Sync,
>;

/// Owned dependencies may have different mathematical domains and fixed widths.
#[derive(Clone)]
pub(crate) struct PrimitiveNode {
    pub(crate) operation: Arc<dyn Primitive>,
    pub(crate) inputs: Vec<CapturedObject>,
}
impl std::fmt::Debug for PrimitiveNode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrimitiveNode")
            .field("operation", &self.operation.name())
            .field("operands", &self.inputs.len())
            .finish()
    }
}
