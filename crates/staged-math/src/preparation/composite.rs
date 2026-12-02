//! Composite owners attach parameter equality to their first input without a dummy scalar or copy.
use crate::{
    Result,
    object::{BindingRelation, PreparedPrimitive, Primitive, StorageRule},
    preparation::value::ObjectMetadata,
};
/// Read-only alias inside one exclusively owned composite; no mutable root capability escapes.
#[derive(Debug)]
pub(crate) struct CompositeBinding;
impl Primitive for CompositeBinding {
    fn name(&self) -> &'static str {
        "one representation for composite numerical inputs"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        crate::domain::compatible_axes(&output.axes, &inputs[0].axes)?;
        Ok(Box::new(|_, inputs| Ok(inputs[0].storage.alias())))
    }
}
