use super::{Tensor, TensorState};
pub use crate::preparation::{BindingReport, ObjectBinding};
use crate::{Result, domain::Domain, execution::ExecutionContext, preparation::PreparedObject};
use std::marker::PhantomData;

/// Reusable tensor preparation with fixed per-object numerical bindings.
pub struct PreparedTensor<D: Domain> {
    /// Shared compiler and backend lifecycle; no tensor-specific scheduler.
    prepared: PreparedObject<D>,
}
impl<D: Domain> PreparedTensor<D> {
    /// Borrows selected bindings before numerical initialization.
    pub fn binding_report(&self) -> &BindingReport {
        self.prepared.binding_report()
    }
    /// Initializes an independent numerical owner using the fixed typed controller.
    pub fn initialize(&self) -> Result<TensorState<D>> {
        Ok(TensorState {
            instance: std::sync::RwLock::new(self.prepared.initialize()?),
            metadata: self.prepared.metadata.clone(),
            domain: PhantomData,
        })
    }
}
impl<D: Domain> Tensor<D> {
    /// Resolves requirements without filling data or running numerical kernels.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedTensor<D>> {
        Ok(PreparedTensor {
            prepared: self.definition.prepare(context)?,
        })
    }
    /// Prepares and initializes one independent tensor owner.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<TensorState<D>> {
        self.prepare(context)?.initialize()
    }
    /// Supplies an input recipe at launch; declaration and numerical filling may be far apart.
    pub fn initialize_from(
        &self,
        source: impl crate::initialization::InitializerRecipe<Self>,
        context: &ExecutionContext,
    ) -> Result<TensorState<D>> {
        let source = Tensor::from_initializer(self.axes().to_vec(), source)?;
        PreparedTensor {
            prepared: self.definition.prepare_from(source.definition, context)?,
        }
        .initialize()
    }
}
