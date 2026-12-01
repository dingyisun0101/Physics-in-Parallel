//! One representation dispatch scatters deferred canonical entries into fixed compact support.
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PackedLayout, PreparedPrimitive, Primitive, Storage, StorageRule},
    preparation::{general::failure, value::ObjectMetadata},
    scalar::{ComplexValue, IntegerBounds, Representation},
};

/// One canonical source defines a matrix without scanning its implicit background.
#[derive(Debug)]
pub(crate) struct CanonicalEntries(pub(crate) Storage);
impl Primitive for CanonicalEntries {
    fn name(&self) -> &'static str {
        "canonical-entry initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Fixed(self.0)
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        let bounds = inputs.first().copied().flatten()?;
        let bounds = if self.0 == Storage::Antisymmetric {
            bounds.enclosing(bounds.negation()?)?
        } else {
            bounds
        };
        bounds.enclosing(IntegerBounds::inclusive(0_u8..=0).ok()?)
    }
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        let support = PackedLayout::new(self.0, &output.axes)?;
        if inputs.len() != 1
            || inputs[0].axes.len() != 1
            || inputs[0].axes[0].len() != support.stored_len()
            || inputs[0].representation != output.representation
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "canonical initializer requires exactly its declared number of same-representation entries",
            ));
        }
        macro_rules! select { ($($native:ty),*) => { $(if output.representation == std::any::type_name::<$native>() { return prepare::<$native>(output, support); })* }; }
        select!(
            i8,
            i16,
            i32,
            i64,
            i128,
            isize,
            u8,
            u16,
            u32,
            u64,
            u128,
            usize,
            f32,
            f64,
            ComplexValue<f32>,
            ComplexValue<f64>,
            bool
        );
        Err(Error::new(
            ErrorKind::Representation,
            "unregistered canonical initializer representation",
        ))
    }
}
/// Input remains typed and strided; storage selection occurs outside the numerical loop.
fn prepare<R: Representation>(
    output: &ObjectMetadata,
    support: PackedLayout,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        produce_generated!(R, context, storage, &axes, |values| {
            values.resize_checked(support.logical_len(), R::storage_default())?;
            for (position, value) in support.positions().zip(source.iter()) {
                value.validate().map_err(|error| {
                    failure(crate::preparation::diagnostic::at_local_entry::<R>(
                        error,
                        "canonical-entry initialization",
                        position,
                        &axes,
                    ))
                })?;
                values.set_checked(position, value)?;
            }
            Ok(())
        })
    }))
}
