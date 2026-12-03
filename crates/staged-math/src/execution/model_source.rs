//! Static source adaptation preserves ordinary Rust input structures without a runtime number wrapper.
use super::{Initializers, MathematicalModel};
use crate::Result;

/// A complete source for one model's inputs, resolved before numerical initialization.
/// Ordinary input structures use the identity implementation. Canonical sources
/// bind through the registered model schema and never reconstruct executable code.
pub trait ModelInputSource<Inputs>: Sized {
    /// Associates this source with the model's declarations without filling numerical owners.
    fn initializers_for<Model: MathematicalModel<Inputs = Inputs> + ?Sized>(
        self,
        model: &Model,
    ) -> Result<Initializers>;
}
impl<Inputs> ModelInputSource<Inputs> for Inputs {
    fn initializers_for<Model: MathematicalModel<Inputs = Inputs> + ?Sized>(
        self,
        model: &Model,
    ) -> Result<Initializers> {
        model.initializers_from(self)
    }
}
