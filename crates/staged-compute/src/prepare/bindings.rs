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

#[cfg(test)]
mod tests {
    use super::*;

    /// Explicit policy selection resolves disagreeing soft defaults.
    #[test]
    fn explicit_selection_overrides_all_defaults() {
        let mut requirements = Requirements::default();
        requirements.provide_default(1_u8).unwrap();
        requirements.provide_default(2_u8).unwrap();
        let result = requirements.resolve(&Bindings::new().with(3_u8)).unwrap();
        assert_eq!(result.get::<u8>(), Some(&3));
    }

    /// Hard constraints override defaults independently of declaration order.
    #[test]
    fn hard_requirement_is_order_independent() {
        for hard_first in [true, false] {
            let mut requirements = Requirements::default();
            if hard_first {
                requirements.require(2_u8).unwrap();
            }
            requirements.provide_default(1_u8).unwrap();
            if !hard_first {
                requirements.require(2_u8).unwrap();
            }
            let result = requirements.resolve(&Bindings::new()).unwrap();
            assert_eq!(result.get::<u8>(), Some(&2));
        }
    }

    /// Conflicting hard constraints cannot be overridden by a caller policy.
    #[test]
    fn conflicting_hard_requirements_fail() {
        let mut requirements = Requirements::default();
        requirements.require(1_u8).unwrap();
        requirements.require(2_u8).unwrap();
        assert!(requirements.resolve(&Bindings::new().with(1_u8)).is_err());
    }

    /// An unused policy is rejected rather than silently ignored.
    #[test]
    fn unknown_policy_fails() {
        assert!(
            Requirements::default()
                .resolve(&Bindings::new().with(1_u8))
                .is_err()
        );
    }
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
    /// Soft defaults gathered before resolution; disagreement needs a selection.
    defaults: Vec<Arc<dyn Any + Send + Sync>>,
    /// Hard requirements; every value must agree with the selected policy.
    required: Vec<Arc<dyn Any + Send + Sync>>,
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
    /// Collects constraints without resolving them prematurely in traversal order.
    fn insert<T: PartialEq + Send + Sync + 'static>(
        &mut self,
        value: T,
        required: bool,
    ) -> Result<()> {
        let entry = self
            .entries
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Requirement {
                name: type_name::<T>(),
                defaults: Vec::new(),
                required: Vec::new(),
                equals: |left, right| left.downcast_ref::<T>() == right.downcast_ref::<T>(),
            });
        if required {
            entry.required.push(Arc::new(value));
        } else {
            entry.defaults.push(Arc::new(value));
        }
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
            let selected = explicit
                .values
                .get(&id)
                .or_else(|| requirement.required.first())
                .or_else(|| requirement.defaults.first())
                .expect("every entry contains a constraint");
            // An explicit choice overrides defaults, but never a hard requirement.
            // A hard requirement also overrides soft defaults regardless of order.
            let constraints =
                if explicit.values.contains_key(&id) || !requirement.required.is_empty() {
                    &requirement.required
                } else {
                    &requirement.defaults
                };
            if constraints
                .iter()
                .any(|value| !(requirement.equals)(selected.as_ref(), value.as_ref()))
            {
                return Err(Error::new(
                    Phase::Preparation,
                    format!("conflicting policy {}", requirement.name),
                ));
            }
            resolved.values.insert(id, Arc::clone(selected));
        }
        Ok(resolved)
    }
}
