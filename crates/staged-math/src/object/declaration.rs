//! One-time recipe attachment preserves declaration identity and preparation snapshots.
use super::{InferredDefinition, ObjectDefinition, ObjectExpression};
use crate::{Error, ErrorKind, Result, domain::Domain};
use std::{
    collections::HashSet,
    sync::{Mutex, MutexGuard, OnceLock},
};

/// Serializes recipe attachment with graph capture, never with numerical execution.
/// Poison recovery is safe: validation precedes the only transactional OnceLock write.
static CONFIGURATION: Mutex<()> = Mutex::new(());

/// A declaration's shared, write-once source; numerical storage remains elsewhere.
#[derive(Debug, Default)]
pub(crate) struct Declaration {
    source: OnceLock<InferredDefinition>,
}

/// Holds a consistent configuration while collecting a graph into immutable instructions.
pub(crate) fn configuration_snapshot() -> MutexGuard<'static, ()> {
    CONFIGURATION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Declaration {
    /// Borrows a fully published recipe; no partially configured source is observable.
    pub(crate) fn source(&self) -> Option<&InferredDefinition> {
        self.source.get()
    }
    /// Rejects duplicates and cycles before retaining a strong reference to the source graph.
    fn attach<D: Domain>(
        &self,
        owner: &ObjectDefinition<D>,
        source: InferredDefinition,
    ) -> Result<()> {
        let _configuration = configuration_snapshot();
        if let Some(materialized) = owner.node.materialized.get() {
            materialized.ensure_unmaterialized()?;
        }
        if self.source.get().is_some() {
            return Err(Error::new(
                ErrorKind::Domain,
                "declaration already has an initializer; a second initializer is not permitted",
            ));
        }
        if source.references_identity(owner.key(), &mut HashSet::new()) {
            return Err(Error::new(
                ErrorKind::Domain,
                "initializer depends on its own declaration, directly or through another recipe",
            ));
        }
        self.source
            .set(source)
            .map_err(|_| Error::new(ErrorKind::Domain, "declaration already has an initializer"))
    }
}

impl<D: Domain> ObjectDefinition<D> {
    /// Attaches once without replacing this node or selecting numerical representation.
    pub(crate) fn set_initializer(&self, source: InferredDefinition) -> Result<()> {
        crate::domain::compatible_axes(self.axes(), source.axes())?;
        match &self.node.expression {
            ObjectExpression::Input(declaration) => declaration.attach(self, source),
            _ => Err(Error::new(
                ErrorKind::Domain,
                "only an uninitialized declaration can receive an initializer; an expression already defines its values",
            )),
        }
    }
    /// Checks reachability under the configuration lock before creating a new graph edge.
    pub(crate) fn references_identity(
        &self,
        identity: usize,
        visited: &mut HashSet<usize>,
    ) -> bool {
        if self.key() == identity {
            return true;
        }
        if !visited.insert(self.key()) {
            return false;
        }
        match &self.node.expression {
            ObjectExpression::Input(declaration) => declaration
                .source()
                .is_some_and(|source| source.references_identity(identity, visited)),
            ObjectExpression::Literal(_) | ObjectExpression::Native(_) => false,
            ObjectExpression::Primitive(node) => node
                .inputs
                .iter()
                .any(|input| input.references_identity(identity, visited)),
            ObjectExpression::Addition(left, right) => {
                left.references_identity(identity, visited)
                    || right.references_identity(identity, visited)
            }
            ObjectExpression::Broadcast(source) => source.references_identity(identity, visited),
            #[cfg(feature = "tensor")]
            ObjectExpression::View(source, _) | ObjectExpression::Sum(source) => {
                source.references_identity(identity, visited)
            }
        }
    }
}
