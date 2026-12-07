//! Per-launch source association; declarations and model definitions remain immutable.
use super::{MathematicalObject, object::Sealed};
use crate::{
    Error, ErrorKind, Result, initialization::InitializerRecipe, preparation::CapturedObject,
};
use std::collections::HashSet;

/// A numerical object whose initial values have one mathematical argument signature.
///
/// This closed contract supports scalar/container declarations and fields. A field
/// accepts ordinary Tensor recipes while retaining its own topology in the model.
pub trait InitializableObject: MathematicalObject {
    /// Object role produced by a recipe for this declaration's numerical values.
    type InitialValues: MathematicalObject;
}

/// Advanced source association used inside a model's initialization adapter.
///
/// Ordinary task startup composes the model's `prepare_from` and the prepared plan's `instantiate`. Model authors
/// use this set to associate their complete input structure with declarations.
/// Association describes work and validates signatures; it never fills numbers.
#[derive(Clone, Default)]
pub struct Initializers {
    /// Bound input roots retain their source recipes and immutable declaration identities.
    pub(super) roots: Vec<CapturedObject>,
    /// Repeated aliases are errors even when their sources happen to match.
    identities: HashSet<usize>,
}
impl Initializers {
    /// Schema adapters use the same duplicate-source and declaration checks as ordinary recipes.
    #[cfg(feature = "serde")]
    pub(super) fn with_captured_source(
        mut self,
        declaration: CapturedObject,
        values: CapturedObject,
    ) -> Result<Self> {
        if !self.identities.insert(declaration.identity.key) {
            return Err(Error::new(
                ErrorKind::Domain,
                "an input declaration or one of its aliases has more than one initialization source",
            ));
        }
        self.roots.push(declaration.with_source(values)?);
        Ok(self)
    }
    /// Starts an empty per-launch source set without selecting any representation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Associates one uninitialized input with a deferred source of the same signature.
    /// Duplicate aliases, existing initializers and changed arguments are errors.
    pub fn with_initializer<Object: InitializableObject + ?Sized>(
        mut self,
        object: &Object,
        source: impl InitializerRecipe<Object::InitialValues>,
    ) -> Result<Self> {
        let declaration = object.capture();
        if !self.identities.insert(declaration.identity.key) {
            return Err(Error::new(
                ErrorKind::Domain,
                "an input declaration or one of its aliases has more than one initialization source",
            ));
        }
        let values = source.define(declaration.axes())?;
        self.roots.push(declaration.with_source(values.capture())?);
        Ok(self)
    }
}
