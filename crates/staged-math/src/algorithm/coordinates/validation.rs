//! A dependency guard preserves the computed result's exact bits after a rank-checking solve.
use crate::{
    Error, ErrorKind, Result,
    domain::FieldDomain,
    object::{BindingRelation, ObjectDefinition, PreparedPrimitive, Primitive, StorageRule},
    preparation::{CapturedObject, KernelElement, value::ObjectMetadata},
    scalar::ComplexValue,
    tensor::{Tensor, Vector},
};
pub(super) fn after_validation<D: FieldDomain>(
    result: Vector<D>,
    validation: Vector<D>,
) -> Result<Vector<D>> {
    let tensor = Tensor::<D>::from_definition(ObjectDefinition::primitive(
        result.axes().to_vec().into(),
        vec![
            CapturedObject::new(result.as_tensor().definition.clone()),
            CapturedObject::new(validation.as_tensor().definition.clone()),
        ],
        ValidatedResult,
    )?);
    Vector::from_tensor(&tensor)
}
/// Both data dependencies execute before this checked independent copy can publish.
#[derive(Debug)]
struct ValidatedResult;
impl Primitive for ValidatedResult {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }

    fn name(&self) -> &'static str {
        "basis result after numerical rank validation"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2 {
            return Err(Error::new(
                ErrorKind::Domain,
                "a basis result requires its rank-validation dependency",
            ));
        }
        crate::domain::compatible_axes(&output.axes, &inputs[0].axes)?;
        match output.representation {
            "f32" => kernel::<f32>(output),
            "f64" => kernel::<f64>(output),
            name if name == std::any::type_name::<ComplexValue<f32>>() => {
                kernel::<ComplexValue<f32>>(output)
            }
            name if name == std::any::type_name::<ComplexValue<f64>>() => {
                kernel::<ComplexValue<f64>>(output)
            }
            _ => Err(Error::new(
                ErrorKind::Domain,
                "basis arithmetic requires a Field representation",
            )),
        }
    }
}
fn kernel<R: KernelElement>(output: &ObjectMetadata) -> Result<PreparedPrimitive> {
    let output = output.clone();
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
            Ok(source.get(ordinal))
        })
    }))
}
