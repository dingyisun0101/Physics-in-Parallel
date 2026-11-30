use crate::{Error, Phase, Result};
use std::{
    any::{Any, TypeId, type_name},
    collections::HashMap,
    sync::Arc,
};

/// A caller's explicitly selected typed policies, resolved once per object.
///
/// Policy types belong to their semantic owner; this crate defines no numeric
/// precision enum. Lookups occur during preparation, never inside element loops.
#[derive(Clone, Default)]
pub struct Bindings {
    /// Type identity is process-local and never a serialization identifier.
    pub(super) values: HashMap<TypeId, Arc<dyn Any + Send + Sync>>,
}

impl Bindings {
    /// Creates an empty explicit selection; operation defaults may supply policies.
    pub fn new() -> Self {
        Self::default()
    }
    /// Selects a typed policy at the final preparation boundary.
    pub fn with<T: Send + Sync + 'static>(mut self, value: T) -> Self {
        self.values.insert(TypeId::of::<T>(), Arc::new(value));
        self
    }
    /// Borrows a resolved policy without changing its value.
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.values
            .get(&TypeId::of::<T>())
            .and_then(|value| value.downcast_ref())
    }
}

/// One typed policy constraint and its equality validation function.
struct Requirement {
    /// User-facing Rust policy name used in diagnostics.
    name: &'static str,
    /// Default or required value supplied by an operation owner.
    value: Arc<dyn Any + Send + Sync>,
    /// Whether explicit selections must equal this value.
    required: bool,
    /// Type-checked equality, established when the requirement is inserted.
    equals: fn(&(dyn Any + Send + Sync), &(dyn Any + Send + Sync)) -> bool,
}

/// Constraints gathered across the complete definition before materialization.
#[derive(Default)]
pub struct Requirements {
    /// One immutable resolution per semantic policy type.
    entries: HashMap<TypeId, Requirement>,
}

impl Requirements {
    /// Supplies a default that a caller may override at preparation.
    pub fn provide_default<T: PartialEq + Send + Sync + 'static>(
        &mut self,
        value: T,
    ) -> Result<()> {
        self.insert(value, false)
    }
    /// Requires a policy value; conflicting requirements fail before execution.
    pub fn require<T: PartialEq + Send + Sync + 'static>(&mut self, value: T) -> Result<()> {
        self.insert(value, true)
    }
    /// Merges one constraint without depending on graph traversal order.
    fn insert<T: PartialEq + Send + Sync + 'static>(
        &mut self,
        value: T,
        required: bool,
    ) -> Result<()> {
        let id = TypeId::of::<T>();
        if let Some(previous) = self.entries.get(&id) {
            let matches = previous.value.downcast_ref::<T>() == Some(&value);
            if !matches && (previous.required == required) {
                return Err(Error::new(
                    Phase::Preparation,
                    format!("conflicting policy {}", type_name::<T>()),
                ));
            }
            if previous.required || (!required && matches) {
                return Ok(());
            }
        }
        self.entries.insert(
            id,
            Requirement {
                name: type_name::<T>(),
                value: Arc::new(value),
                required,
                equals: |left, right| left.downcast_ref::<T>() == right.downcast_ref::<T>(),
            },
        );
        Ok(())
    }
    /// Resolves all constraints once and rejects explicit policies nobody consumes.
    pub(super) fn resolve(self, explicit: &Bindings) -> Result<Bindings> {
        if explicit
            .values
            .keys()
            .any(|id| !self.entries.contains_key(id))
        {
            return Err(Error::new(
                Phase::Preparation,
                "explicit binding is not consumed by this definition",
            ));
        }
        let mut resolved = Bindings::new();
        for (id, requirement) in self.entries {
            let value = if let Some(explicit) = explicit.values.get(&id) {
                if requirement.required
                    && !(requirement.equals)(explicit.as_ref(), requirement.value.as_ref())
                {
                    return Err(Error::new(
                        Phase::Preparation,
                        format!("explicit binding conflicts with {}", requirement.name),
                    ));
                }
                Arc::clone(explicit)
            } else {
                requirement.value
            };
            resolved.values.insert(id, value);
        }
        Ok(resolved)
    }
}
