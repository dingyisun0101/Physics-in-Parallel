use crate::{Observation, Phase, Prepared, Result, Value};

/// Independent initialized state retaining its immutable binding and executable.
///
/// There is no Clone implementation or dtype/backend setter. Observation creates
/// an owned snapshot; a prepared definition can initialize another instance.
pub struct Instance<T: Value> {
    /// Per-launch state; never shared by cloning a prepared plan.
    pub(crate) value: T,
    /// Resource and binding owner retained for the complete live instance.
    context: crate::ExecutionContext,
    bindings: crate::Bindings,
    /// Prepared roots retain their planned report; derived CPU controllers use
    /// the environment's shared immutable diagnostic on demand.
    placement: Option<crate::PlacementReport>,
    /// A primitive that corrupts immutable metadata cannot publish further data.
    valid: bool,
}

impl<T: Value> Instance<T> {
    /// Constructs a live root only after checked initialization succeeds.
    pub(crate) fn new(value: T, prepared: Prepared<T>) -> Self {
        Self {
            value,
            context: prepared.graph.context.clone(),
            bindings: prepared.graph.bindings.clone(),
            placement: Some(prepared.placement_report().clone()),
            valid: true,
        }
    }
    /// Produces an independent host observation, performing required reads.
    pub fn observe(&self) -> Result<T::Snapshot> {
        self.ensure_valid()?;
        self.context.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Observation,
            self.value.buffers(),
            |context| self.value.observe(context),
        )
    }
    /// Evaluates one typed measurement without first reading the whole value.
    pub fn observe_with<O: Observation<T>>(&self, observation: O) -> Result<O::Output> {
        self.ensure_valid()?;
        let target = match observation.execution() {
            crate::ObservationExecution::Cpu => crate::ExecutionTarget::Cpu,
            crate::ObservationExecution::Resident => self.placement_report().target,
        };
        self.context.scope_on(
            target,
            Phase::Observation,
            self.value.buffers(),
            |context| observation.observe(context, &self.value),
        )
    }
    /// Returns the immutable logical binding of this initialized owner.
    pub fn metadata(&self) -> T::Metadata {
        self.value.metadata()
    }
    /// Borrows a policy fixed during preparation; it cannot be changed in place.
    pub fn binding<P: Send + Sync + 'static>(&self) -> Option<&P> {
        self.bindings.get()
    }
    /// Explains the immutable controller placement retained by this instance.
    /// A controller may dispatch admitted suboperations; actual GPU callbacks and
    /// transfers are reported by `execution_context().report()`.
    pub fn placement_report(&self) -> &crate::PlacementReport {
        self.placement
            .as_ref()
            .unwrap_or_else(|| self.context.cpu_placement_report())
    }
    /// Borrows the admitted environment without permitting rebinding of this value.
    pub fn execution_context(&self) -> &crate::ExecutionContext {
        &self.context
    }
    /// Performs one explicitly requested edit, preserving the existing binding.
    pub fn edit_with<E: crate::Edit<T>>(&mut self, edit: E) -> Result<E::Output> {
        self.ensure_valid()?;
        let metadata = self.value.metadata();
        let result = self.context.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Execution,
            self.value.buffers(),
            |context| edit.edit(context, &mut self.value),
        );
        if self.value.metadata() != metadata {
            self.valid = false;
            return Err(crate::Error::new(
                Phase::Execution,
                "edit changed the value's fixed binding; instance is invalidated",
            ));
        }
        result
    }
    /// Derives a logical value through one immediate operation controller.
    /// The producer must preserve metadata and the owning library's aliasing contract.
    /// Independently mutable results require independent storage. A shared view must
    /// stay confined by an owner borrow and cannot escape as another mutable owner.
    pub fn derive<U: Value>(
        &self,
        metadata: U::Metadata,
        operation: impl FnOnce(&crate::KernelContext<'_>, &T) -> Result<U>,
    ) -> Result<Instance<U>> {
        self.ensure_valid()?;
        let value = self.context.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Execution,
            self.value.buffers(),
            |context| {
                let value = operation(context, &self.value)?;
                crate::definition::validate(&metadata, &value)?;
                context.retain(value.buffers())?;
                Ok(value)
            },
        )?;
        Ok(Instance {
            value,
            context: self.context.clone(),
            bindings: crate::Bindings::new(),
            placement: None,
            valid: true,
        })
    }
    /// Derives an independent value from two owners admitted by the same environment.
    pub fn derive_with<U: Value, V: Value>(
        &self,
        other: &Instance<U>,
        metadata: V::Metadata,
        operation: impl FnOnce(&crate::KernelContext<'_>, &T, &U) -> Result<V>,
    ) -> Result<Instance<V>> {
        self.ensure_valid()?;
        other.ensure_valid()?;
        if self.context.identity() != other.context.identity() {
            return Err(crate::Error::new(
                Phase::Execution,
                "operands belong to different execution environments",
            ));
        }
        let incoming = self
            .value
            .buffers()
            .into_iter()
            .chain(other.value.buffers())
            .collect();
        let value = self.context.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Execution,
            incoming,
            |context| {
                let value = operation(context, &self.value, &other.value)?;
                crate::definition::validate(&metadata, &value)?;
                context.retain(value.buffers())?;
                Ok(value)
            },
        )?;
        Ok(Instance {
            value,
            context: self.context.clone(),
            bindings: crate::Bindings::new(),
            placement: None,
            valid: true,
        })
    }
    /// Edits using another owner under the same admission and coherence scope.
    /// Implementations validate numerical failures before publishing writes.
    pub fn edit_using<U: Value, O>(
        &mut self,
        other: &Instance<U>,
        operation: impl FnOnce(&crate::KernelContext<'_>, &mut T, &U) -> Result<O>,
    ) -> Result<O> {
        self.ensure_valid()?;
        other.ensure_valid()?;
        if self.context.identity() != other.context.identity() {
            return Err(crate::Error::new(
                Phase::Execution,
                "operands belong to different execution environments",
            ));
        }
        let metadata = self.value.metadata();
        let incoming = self
            .value
            .buffers()
            .into_iter()
            .chain(other.value.buffers())
            .collect();
        let result = self.context.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Execution,
            incoming,
            |context| operation(context, &mut self.value, &other.value),
        );
        if self.value.metadata() != metadata {
            self.valid = false;
            return Err(crate::Error::new(
                Phase::Execution,
                "edit changed the value's fixed binding; instance is invalidated",
            ));
        }
        result
    }
    /// Refuses observations and edits after a primitive violates its binding.
    fn ensure_valid(&self) -> Result<()> {
        if self.valid {
            Ok(())
        } else {
            Err(crate::Error::new(
                Phase::Execution,
                "instance was invalidated by an edit that changed its fixed binding",
            ))
        }
    }
}
