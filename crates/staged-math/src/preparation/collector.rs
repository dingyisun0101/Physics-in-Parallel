use super::{
    instruction::{Instruction, InstructionKind},
    resolve::DomainKind,
};
use crate::{
    Error, ErrorKind, Result,
    domain::{Domain, validate_axes},
    object::{ObjectDefinition, ObjectExpression},
    scalar::IntegerBounds,
};
use std::{
    any::Any,
    collections::HashMap,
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
}
impl CapturedObject {
    /// Captures metadata and graph identity, never numerical state.
    pub(crate) fn new<D: Domain>(object: ObjectDefinition<D>) -> Self {
        Self {
            identity: ObjectIdentity::new(&object),
            recipe: Arc::new(object),
        }
    }
    pub(super) fn gather(&self, collector: &mut Collector) -> Result<usize> {
        self.recipe.gather(collector)
    }
}
trait RootRecipe: Send + Sync {
    fn gather(&self, collector: &mut Collector) -> Result<usize>;
}
impl<D: Domain> RootRecipe for ObjectDefinition<D> {
    fn gather(&self, collector: &mut Collector) -> Result<usize> {
        collector.gather(self)
    }
}

/// All roots share one identity table before any representations are selected.
#[derive(Default)]
pub(super) struct Collector {
    pub(super) instructions: Vec<Instruction>,
    pub(super) seen: HashMap<usize, usize>,
}
impl Collector {
    pub(super) fn gather<D: Domain>(&mut self, object: &ObjectDefinition<D>) -> Result<usize> {
        if let Some(&index) = self.seen.get(&object.key()) {
            let instruction = &mut self.instructions[index];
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
        let kind = match &object.node.expression {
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
        };
        let mut required = object.representation;
        if let InstructionKind::Native(values) = &kind {
            require(&mut required, Some(values.representation))?;
        }
        let index = self.instructions.len();
        self.instructions.push(Instruction {
            object: index,
            domain: DomainKind::of::<D>()?,
            required,
            required_storage: object.storage,
            storage: crate::object::Storage::Dense,
            axes: Arc::clone(&object.node.axes),
            kind,
            integer_bounds: object.integer_bounds,
            intermediate_integer_bounds: None,
        });
        self.seen.insert(object.key(), index);
        Ok(index)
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
            representation: object.representation,
            storage: object.storage,
            integer_bounds: object.integer_bounds,
        }
    }
}
