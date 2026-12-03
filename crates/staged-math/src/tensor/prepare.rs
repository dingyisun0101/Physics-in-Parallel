use super::{Tensor, TensorState};
pub use crate::preparation::{BindingReport, ObjectBinding};
use crate::{Result, execution::ExecutionContext, preparation::InferredPreparedObject};

/// Reusable tensor preparation with fixed per-object numerical bindings.
pub struct PreparedTensor {
    /// Shared compiler and backend lifecycle; no tensor-specific scheduler.
    prepared: InferredPreparedObject,
}
impl PreparedTensor {
    pub(in crate::tensor) fn from_prepared(prepared: InferredPreparedObject) -> Self {
        Self { prepared }
    }
    /// Borrows selected bindings before numerical initialization.
    pub fn binding_report(&self) -> &BindingReport {
        self.prepared.binding_report()
    }
    /// Initializes an independent numerical owner using the fixed typed controller.
    pub fn initialize(&self) -> Result<TensorState> {
        Ok(TensorState {
            instance: std::sync::RwLock::new(self.prepared.initialize()?),
            metadata: self.prepared.metadata.clone(),
        })
    }
}
impl Tensor {
    /// Resolves requirements without filling data or running numerical kernels.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedTensor> {
        Ok(PreparedTensor {
            prepared: self.definition.prepare(context)?,
        })
    }
    /// Prepares and initializes one independent tensor owner.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<TensorState> {
        self.prepare(context)?.initialize()
    }
    /// Supplies an input recipe at launch; declaration and numerical filling may be far apart.
    pub fn initialize_from(
        &self,
        source: impl crate::initialization::InitializerRecipe<Self>,
        context: &ExecutionContext,
    ) -> Result<TensorState> {
        self.prepare_from(source, context)?.initialize()
    }
    /// Binds a late source and reports its requirements without filling numerical values.
    pub fn prepare_from(
        &self,
        source: impl crate::initialization::InitializerRecipe<Self>,
        context: &ExecutionContext,
    ) -> Result<PreparedTensor> {
        let source = source.define(self.axes())?;
        Ok(PreparedTensor {
            prepared: self.definition.prepare_from(source.definition, context)?,
        })
    }
}

impl crate::execution::InitializableObject for super::Tensor {
    type InitialValues = Self;
}
