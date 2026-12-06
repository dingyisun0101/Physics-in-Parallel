use super::instruction::{Instruction, InstructionKind};
use crate::{
    Error, ErrorKind, Result,
    domain::{Domain, validate_axes},
    object::{ObjectDefinition, ObjectExpression},
    scalar::IntegerBounds,
};
use std::{
    any::Any,
    collections::{HashMap, HashSet},
    sync::{Arc, Weak},
};

/// Keeps a definition's allocation identity unique without retaining its payload.
#[derive(Clone)]
pub(crate) struct ObjectIdentity {
    /// A weak control block prevents address reuse while a prepared/state key lives.
    _allocation: Weak<dyn Any + Send + Sync>,
    /// Internal key, never an element index or portable identifier.
    pub(crate) key: usize,
}
impl ObjectIdentity {
    fn new<D: Domain>(object: &ObjectDefinition<D>) -> Self {
        Self {
            _allocation: Arc::downgrade(&object.node) as Weak<dyn Any + Send + Sync>,
            key: object.key(),
        }
    }
}
impl<D: Domain> ObjectDefinition<D> {
    /// Pointer keys are valid only while a strong or weak identity token is retained.
    pub(crate) fn key(&self) -> usize {
        Arc::as_ptr(&self.node) as usize
    }
}

/// Heterogeneous root description, erased only at the object boundary.
#[derive(Clone)]
pub(crate) struct CapturedObject {
    /// Owned recipe retains definition identity until collection preparation ends.
    recipe: Arc<dyn RootRecipe>,
    /// Independent weak identity token survives when recipes are dropped.
    pub(crate) identity: ObjectIdentity,
    /// Per-launch bindings preserve the shared declaration without mutating it.
    sources: Arc<[(CapturedObject, CapturedObject)]>,
}
impl CapturedObject {
    /// Captures lifecycle identities before initialization; numerical buffers are not inspected.
    pub(crate) fn collect_materializations(
        &self,
        cells: &mut std::collections::BTreeMap<
            usize,
            crate::execution::Materialization<crate::execution::ReadyObject>,
        >,
    ) {
        self.recipe.collect_materializations(cells);
        for (declaration, source) in self.sources.iter() {
            declaration.recipe.collect_materializations(cells);
            source.collect_materializations(cells);
        }
    }
    /// Validates this captured alias against the eventual run's fixed binding.
    pub(crate) fn requirements(&self) -> ObjectRequirements {
        self.recipe.requirements()
    }
    /// Traverses both ordinary dependencies and explicit run-local source associations.
    pub(crate) fn references_identity(
        &self,
        identity: usize,
        visited: &mut HashSet<usize>,
    ) -> bool {
        self.recipe.references_identity(identity, visited)
            || self
                .sources
                .iter()
                .any(|(_, source)| source.references_identity(identity, visited))
    }
    /// Schema registration can reject initialized expressions without binding or filling them.
    #[cfg(feature = "serde")]
    pub(crate) fn is_uninitialized_input(&self) -> bool {
        self.recipe.is_input()
    }
    /// Borrows the declared mathematical signature without exposing its private recipe.
    pub(crate) fn axes(&self) -> &[crate::domain::Axis] {
        self.recipe.axes()
    }
    /// Captures metadata and graph identity, never numerical state.
    pub(crate) fn new<D: Domain>(object: ObjectDefinition<D>) -> Self {
        Self {
            identity: ObjectIdentity::new(&object),
            recipe: Arc::new(object),
            sources: Arc::from([]),
        }
    }
    /// Retains the actual allocation owner when an update targets a regular alias.
    pub(crate) fn owner(&self) -> Self {
        self.recipe.owner()
    }
    /// Binds an explicit input to a mathematical source, retaining the original identity.
    pub(crate) fn with_source(mut self, source: Self) -> Result<Self> {
        if !self.recipe.is_input() {
            return Err(Error::new(
                ErrorKind::Domain,
                "an initialization source requires an unbound declaration; an existing initializer cannot be overridden",
            ));
        }
        crate::domain::compatible_axes(self.recipe.axes(), source.recipe.axes())?;
        let mut bindings = self.sources.to_vec();
        let mut declaration = self.clone();
        declaration.sources = Arc::from([]);
        bindings.push((declaration, source));
        self.sources = bindings.into();
        Ok(self)
    }
    /// Install all source bindings before visiting any dependency or alias.
    pub(super) fn install_sources(&self, collector: &mut Collector) -> Result<()> {
        for (declaration, source) in self.sources.iter() {
            if let Some(previous) = collector.sources.get(&declaration.identity.key) {
                if previous.identity.key != source.identity.key {
                    return Err(Error::new(
                        ErrorKind::Domain,
                        "aliases of an input have conflicting initialization sources",
                    ));
                }
            } else {
                collector
                    .sources
                    .insert(declaration.identity.key, source.clone());
                source.install_sources(collector)?;
            }
        }
        Ok(())
    }
    pub(super) fn gather(&self, collector: &mut Collector) -> Result<usize> {
        self.recipe.gather(collector)
    }
}
trait RootRecipe: Send + Sync {
    fn collect_materializations(
        &self,
        cells: &mut std::collections::BTreeMap<
            usize,
            crate::execution::Materialization<crate::execution::ReadyObject>,
        >,
    );
    fn requirements(&self) -> ObjectRequirements;
    fn references_identity(&self, identity: usize, visited: &mut HashSet<usize>) -> bool;
    fn gather(&self, collector: &mut Collector) -> Result<usize>;
    fn axes(&self) -> &[crate::domain::Axis];
    fn is_input(&self) -> bool;
    fn owner(&self) -> CapturedObject;
}
impl<D: Domain> RootRecipe for ObjectDefinition<D> {
    fn collect_materializations(
        &self,
        cells: &mut std::collections::BTreeMap<
            usize,
            crate::execution::Materialization<crate::execution::ReadyObject>,
        >,
    ) {
        self.collect_materialization_cells(cells)
    }
    fn requirements(&self) -> ObjectRequirements {
        ObjectRequirements::of(self)
    }
    fn references_identity(&self, identity: usize, visited: &mut HashSet<usize>) -> bool {
        self.references_identity(identity, visited)
    }
    fn gather(&self, collector: &mut Collector) -> Result<usize> {
        collector.gather(self)
    }
    fn axes(&self) -> &[crate::domain::Axis] {
        self.axes()
    }
    fn is_input(&self) -> bool {
        matches!(&self.node.expression, ObjectExpression::Input(declaration) if declaration.source().is_none())
    }
    fn owner(&self) -> CapturedObject {
        match &self.node.expression {
            #[cfg(feature = "tensor")]
            ObjectExpression::View(source, _) => CapturedObject::new(source.clone()).owner(),
            #[cfg(feature = "tensor")]
            ObjectExpression::Primitive(node) if node.operation.permutation_alias().is_some() => {
                node.inputs[0].owner()
            }
            _ => CapturedObject::new(self.clone()),
        }
    }
}

impl<D: Domain> ObjectDefinition<D> {
    /// A deferred graph must be claimed before filling so two launches cannot publish one identity twice.
    fn collect_materialization_cells(
        &self,
        cells: &mut std::collections::BTreeMap<
            usize,
            crate::execution::Materialization<crate::execution::ReadyObject>,
        >,
    ) {
        if cells.contains_key(&self.key()) {
            return;
        }
        cells.insert(self.key(), self.node.materialization().clone());
        match &self.node.expression {
            ObjectExpression::Input(declaration) => {
                if let Some(source) = declaration.source() {
                    source.collect_materialization_cells(cells);
                }
            }
            ObjectExpression::Primitive(node) => {
                for input in &node.inputs {
                    input.collect_materializations(cells);
                }
            }
            ObjectExpression::Addition(left, right) => {
                left.collect_materialization_cells(cells);
                right.collect_materialization_cells(cells);
            }
            ObjectExpression::Broadcast(source) => source.collect_materialization_cells(cells),
            #[cfg(feature = "tensor")]
            ObjectExpression::View(source, _) | ObjectExpression::Sum(source) => {
                source.collect_materialization_cells(cells)
            }
            ObjectExpression::Literal(_) | ObjectExpression::Native(_) => {}
        }
    }
}

/// All roots share one identity table before any representations are selected.
#[derive(Default)]
pub(super) struct Collector {
    pub(super) instructions: Vec<Instruction>,
    pub(super) seen: HashMap<usize, usize>,
    sources: HashMap<usize, CapturedObject>,
    resolving_sources: HashSet<usize>,
}
impl Collector {
    pub(super) fn gather<D: Domain>(&mut self, object: &ObjectDefinition<D>) -> Result<usize> {
        if let Some(&index) = self.seen.get(&object.key()) {
            let instruction = &mut self.instructions[index];
            instruction.domains = instruction
                .domains
                .intersection(object.domains)?
                .intersection(object.node.domain.admissible())?;
            require(&mut instruction.required, object.representation)?;
            require_storage(&mut instruction.required_storage, object.storage)?;
            if let Some(bounds) = object.integer_bounds {
                if instruction
                    .integer_bounds
                    .is_some_and(|existing| existing != bounds)
                {
                    return Err(Error::new(
                        ErrorKind::Domain,
                        format!(
                            "aliases of object {index} declare conflicting integer lifetime bounds"
                        ),
                    ));
                }
                instruction.integer_bounds = Some(bounds);
            }
            return Ok(index);
        }
        validate_axes(object.axes())?;
        let stored_source = match &object.node.expression {
            ObjectExpression::Input(declaration) => declaration.source(),
            _ => None,
        };
        if stored_source.is_some() && self.sources.contains_key(&object.key()) {
            return Err(Error::new(
                ErrorKind::Domain,
                "declaration has both a stored initializer and a run-local initialization source",
            ));
        }
        // A fresh recipe result belongs directly to its declaration. Existing
        // objects and aliases still require an independent copying boundary.
        let direct_source = stored_source.filter(|source| {
            Arc::strong_count(&source.node) == 1
                && (source.integer_bounds.is_none()
                    || object.integer_bounds.is_none()
                    || source.integer_bounds == object.integer_bounds)
                && (source.storage.is_none()
                    || object.storage.is_none()
                    || source.storage == object.storage)
                && match &source.node.expression {
                    ObjectExpression::Input(_) => false,
                    #[cfg(feature = "tensor")]
                    ObjectExpression::View(_, _) => false,
                    #[cfg(feature = "tensor")]
                    ObjectExpression::Primitive(node) => {
                        node.operation.permutation_alias().is_none()
                    }
                    _ => true,
                }
        });
        let source = self
            .sources
            .get(&object.key())
            .cloned()
            .or_else(|| stored_source.map(|source| CapturedObject::new(source.clone())));
        let kind = if let Some(source) = source {
            if !self.resolving_sources.insert(object.key()) {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "initialization sources contain a dependency cycle",
                ));
            }
            let kind = if let Some(source) = direct_source {
                self.expression_kind(source)?
            } else {
                let source_index = source.gather(self)?;
                // Existing source objects retain independent numerical ownership.
                InstructionKind::Primitive(Arc::new(super::CopyPrimitive), vec![source_index])
            };
            self.resolving_sources.remove(&object.key());
            kind
        } else {
            self.expression_kind(object)?
        };
        let mut required = object.representation;
        let mut required_storage = object.storage;
        let mut integer_bounds = object.integer_bounds;
        let mut domain = object.node.domain;
        let mut domains = object
            .domains
            .intersection(object.node.domain.admissible())?;
        if let Some(source) = direct_source {
            require(&mut required, source.representation)?;
            required_storage = required_storage.or(source.storage);
            integer_bounds = integer_bounds.or(source.integer_bounds);
            domains = domains
                .intersection(source.domains)?
                .intersection(source.node.domain.admissible())?;
            if domain == crate::domain::DomainKind::Unresolved {
                domain = source.node.domain;
            }
        }
        if let InstructionKind::Native(values) = &kind {
            let source_domain = super::resolve::representation_domain(values.representation)?;
            domains = domains.intersection(source_domain.admissible())?;
            if domain == crate::domain::DomainKind::Unresolved {
                domain = source_domain;
            }
        }
        if let InstructionKind::Primitive(operation, inputs) = &kind {
            domains = domains
                .intersection(operation.result_domains())
                .map_err(|error| {
                    Error::new(
                        error.kind(),
                        format!("{} result: {error}", operation.name()),
                    )
                })?;
            for (position, &source) in inputs.iter().enumerate() {
                let input = &mut self.instructions[source];
                input.domains = input
                    .domains
                    .intersection(operation.operand_domains(position))
                    .map_err(|error| {
                        Error::new(
                            error.kind(),
                            format!("{} operand {}: {error}", operation.name(), position + 1),
                        )
                    })?;
            }
        }
        let index = self.instructions.len();
        self.instructions.push(Instruction {
            object: index,
            domain,
            domains,
            required,
            required_storage,
            storage: crate::object::Storage::Dense,
            axes: Arc::clone(&object.node.axes),
            kind,
            integer_bounds,
            intermediate_integer_bounds: None,
        });
        self.seen.insert(object.key(), index);
        Ok(index)
    }

    /// Lowers an expression into one owner slot; source attachment determines its identity.
    fn expression_kind<D: Domain>(
        &mut self,
        object: &ObjectDefinition<D>,
    ) -> Result<InstructionKind> {
        Ok(match &object.node.expression {
            ObjectExpression::Input(_) => {
                return Err(Error::new(
                    ErrorKind::Domain,
                    format!(
                        "missing initialization source for declared input with arguments {:?}",
                        object.axes()
                    ),
                ));
            }
            ObjectExpression::Literal(token) => InstructionKind::Constant(Arc::clone(token)),
            ObjectExpression::Native(values) => InstructionKind::Native(values.clone()),
            ObjectExpression::Primitive(node) => InstructionKind::Primitive(
                Arc::clone(&node.operation),
                node.inputs
                    .iter()
                    .map(|input| input.gather(self))
                    .collect::<Result<_>>()?,
            ),
            ObjectExpression::Broadcast(scalar) => InstructionKind::Broadcast(self.gather(scalar)?),
            ObjectExpression::Addition(left, right) => {
                InstructionKind::Addition(self.gather(left)?, self.gather(right)?)
            }
            #[cfg(feature = "tensor")]
            ObjectExpression::View(source, selection) => {
                InstructionKind::View(self.gather(source)?, selection.clone())
            }
            #[cfg(feature = "tensor")]
            ObjectExpression::Sum(source) => InstructionKind::Sum(self.gather(source)?),
        })
    }
}

/// Conflicts are checked both for aliases and for operation-connected components.
pub(super) fn require(
    selected: &mut Option<&'static str>,
    next: Option<&'static str>,
) -> Result<()> {
    if let Some(next) = next {
        if selected.is_some_and(|previous| previous != next) {
            return Err(Error::new(
                ErrorKind::Representation,
                format!(
                    "conflicting representations {} and {next}; request an explicit conversion",
                    selected.unwrap()
                ),
            ));
        }
        *selected = Some(next);
    }
    Ok(())
}

/// Physical aliases cannot select different formats for one live allocation.
pub(super) fn require_storage(
    selected: &mut Option<crate::object::Storage>,
    next: Option<crate::object::Storage>,
) -> Result<()> {
    if let Some(next) = next {
        if selected.is_some_and(|previous| previous != next) {
            return Err(Error::new(
                ErrorKind::Representation,
                "aliases of one object declare conflicting storage requirements",
            ));
        }
        *selected = Some(next);
    }
    Ok(())
}

/// Only explicitly requested bounds are checked at ready-object lookup.
#[derive(Clone, Copy)]
pub(crate) struct ObjectRequirements {
    /// Mathematical facts and operation constraints remain valid at ready lookup.
    pub(crate) domain: crate::domain::DomainKind,
    pub(crate) domains: crate::domain::DomainSet,
    /// A lookup request cannot rebind a live object.
    pub(crate) representation: Option<&'static str>,
    /// Live-object lookup cannot change its resident format.
    pub(crate) storage: Option<crate::object::Storage>,
    /// New lifetime requirements cannot silently change prepared metadata.
    pub(crate) integer_bounds: Option<IntegerBounds>,
}
impl ObjectRequirements {
    /// Reads an object's requirements without cloning numerical data.
    pub(crate) fn of<D: Domain>(object: &ObjectDefinition<D>) -> Self {
        Self {
            domain: object.node.domain,
            domains: object.domains,
            representation: object.representation,
            storage: object.storage,
            integer_bounds: object.integer_bounds,
        }
    }
}
