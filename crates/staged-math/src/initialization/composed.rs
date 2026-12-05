//! Canonical optional sources erase recipe types, never numerical elements.
use super::{Initializer, InitializerKind};
use crate::{Result, domain::Axis, object::InferredDefinition, scalar::Scalar};
use std::sync::Arc;

/// Factory erasure ends at graph construction; it is never an element dispatch interface.
type DefinitionFactory = dyn Fn(&[Axis]) -> Result<InferredDefinition> + Send + Sync;

/// Reusable graph construction invoked once when a declaration supplies its signature.
#[derive(Clone)]
pub(crate) struct ComposedInitializer(Arc<DefinitionFactory>);
impl std::fmt::Debug for ComposedInitializer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ComposedInitializer")
    }
}
impl ComposedInitializer {
    /// Validates the returned axes without executing numerical work.
    pub(super) fn define(self, axes: &[Axis]) -> Result<InferredDefinition> {
        let definition = (self.0)(axes)?;
        crate::domain::compatible_axes(axes, definition.axes())?;
        Ok(definition)
    }
}
impl Initializer {
    /// Higher layers supply graph constructors without upward dependencies here.
    pub(crate) fn composed(
        define: impl Fn(&[Axis]) -> Result<InferredDefinition> + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind: InitializerKind::Composed(ComposedInitializer(Arc::new(define))),
        }
    }
}
impl From<Scalar> for Initializer {
    /// Wraps a mathematical expression without numeric conversion or evaluation.
    fn from(source: Scalar) -> Self {
        Self::composed(move |axes| {
            use super::InitializerRecipe;
            Ok(source.clone().define(axes)?.definition)
        })
    }
}
impl From<&Scalar> for Initializer {
    fn from(source: &Scalar) -> Self {
        source.clone().into()
    }
}
