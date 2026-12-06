//! Monomorphized user host callbacks; type checks occur once per object.
use super::{general::failure, value::ObjectMetadata};
use crate::{
    Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::Representation,
};
use std::sync::Arc;

/// A custom generator explicitly requires its native source representation.
pub(crate) struct GeneratedNative<R, F> {
    pub(crate) function: Arc<F>,
    pub(crate) representation: std::marker::PhantomData<R>,
}
impl<R: Representation, F> std::fmt::Debug for GeneratedNative<R, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeneratedNative")
            .field("representation", &std::any::type_name::<R>())
            .finish_non_exhaustive()
    }
}
impl<R: Representation, F> Primitive for GeneratedNative<R, F>
where
    F: Fn(&[crate::domain::Index]) -> Result<R> + Send + Sync + 'static,
{
    fn name(&self) -> &'static str {
        "custom indexed native initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::of::<R::Domain>()
            .expect("registered representation domain")
            .admissible()
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        require::<R>(output)?;
        let axes = output.axes.clone();
        let storage = output.storage;
        let length = crate::domain::validate_axes(&axes)?;
        let function = Arc::clone(&self.function);
        Ok(Box::new(move |context, _| {
            produce_generated!(R, context, storage, &axes, |values| {
                let mut indices = Vec::with_capacity(axes.len());
                for entry in 0..length {
                    indices.clear();
                    let mut ordinal = entry;
                    for axis in axes.iter().rev() {
                        indices.push(
                            axis.index_set()
                                .at_position(ordinal % axis.len())
                                .map_err(failure)?,
                        );
                        ordinal /= axis.len();
                    }
                    indices.reverse();
                    values.push_checked(
                        function(&indices)
                            .and_then(|value| {
                                value.validate()?;
                                Ok(value)
                            })
                            .map_err(|error| {
                                failure(super::diagnostic::at_local_entry::<R>(
                                    error,
                                    "custom initialization",
                                    entry,
                                    &axes,
                                ))
                            })?,
                    )?;
                }
                Ok(())
            })
        }))
    }
}
/// Same-representation unary callback; scalar validation cannot be bypassed by users.
pub(crate) struct UnaryMapping<R, F> {
    pub(crate) function: Arc<F>,
    pub(crate) representation: std::marker::PhantomData<R>,
}
impl<R: Representation, F> std::fmt::Debug for UnaryMapping<R, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnaryMapping")
            .field("representation", &std::any::type_name::<R>())
            .finish_non_exhaustive()
    }
}
impl<R: Representation, F> Primitive for UnaryMapping<R, F>
where
    F: Fn(R) -> Result<R> + Send + Sync + 'static,
{
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "custom entrywise mapping"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        require::<R>(output)?;
        require::<R>(&inputs[0])?;
        let axes = output.axes.clone();
        let storage = output.storage;
        let function = Arc::clone(&self.function);
        Ok(Box::new(move |context, inputs| {
            let source = inputs[0].storage.read::<R>(context)?;
            produce_generated!(R, context, storage, &axes, |values| {
                let mut evaluate = |entry, value| {
                    values.push_checked(
                        function(value)
                            .and_then(|value| {
                                value.validate()?;
                                Ok(value)
                            })
                            .map_err(|error| {
                                failure(super::diagnostic::at_local_entry::<R>(
                                    error,
                                    "custom mapping",
                                    entry,
                                    &axes,
                                ))
                            })?,
                    )?;
                    Ok::<(), staged_compute::Error>(())
                };
                if let Some(source) = source.contiguous() {
                    for (entry, value) in source.iter().copied().enumerate() {
                        evaluate(entry, value)?;
                    }
                } else {
                    for (entry, value) in source.iter().enumerate() {
                        evaluate(entry, value)?;
                    }
                }
                Ok(())
            })
        }))
    }
}
/// Two explicit same-index inputs and one statically typed callback.
pub(crate) struct BinaryMapping<R, F> {
    pub(crate) function: Arc<F>,
    pub(crate) representation: std::marker::PhantomData<R>,
}
impl<R: Representation, F> std::fmt::Debug for BinaryMapping<R, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BinaryMapping")
            .field("representation", &std::any::type_name::<R>())
            .finish_non_exhaustive()
    }
}
impl<R: Representation, F> Primitive for BinaryMapping<R, F>
where
    F: Fn(R, R) -> Result<R> + Send + Sync + 'static,
{
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "custom binary entrywise mapping"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        require::<R>(output)?;
        for input in inputs {
            require::<R>(input)?;
        }
        crate::domain::compatible_axes(&inputs[0].axes, &inputs[1].axes)?;
        let axes = output.axes.clone();
        let storage = output.storage;
        let function = Arc::clone(&self.function);
        Ok(Box::new(move |context, inputs| {
            let left = inputs[0].storage.read::<R>(context)?;
            let right = inputs[1].storage.read::<R>(context)?;
            produce_generated!(R, context, storage, &axes, |values| {
                let mut evaluate = |entry, left, right| {
                    values.push_checked(
                        function(left, right)
                            .and_then(|value| {
                                value.validate()?;
                                Ok(value)
                            })
                            .map_err(|error| {
                                failure(super::diagnostic::at_local_entry::<R>(
                                    error,
                                    "custom binary mapping",
                                    entry,
                                    &axes,
                                ))
                            })?,
                    )?;
                    Ok::<(), staged_compute::Error>(())
                };
                if let (Some(left), Some(right)) = (left.contiguous(), right.contiguous()) {
                    for (entry, (left, right)) in left.iter().zip(right).enumerate() {
                        evaluate(entry, *left, *right)?;
                    }
                } else {
                    for (entry, (left, right)) in left.iter().zip(right.iter()).enumerate() {
                        evaluate(entry, left, right)?;
                    }
                }
                Ok(())
            })
        }))
    }
}
/// A callback's concrete native contract is checked before it can read or fill values.
fn require<R: Representation>(metadata: &ObjectMetadata) -> Result<()> {
    if metadata.representation != std::any::type_name::<R>() {
        return Err(crate::Error::new(
            crate::ErrorKind::Representation,
            "custom host callback requires a different native representation; convert explicitly",
        ));
    }
    Ok(())
}
