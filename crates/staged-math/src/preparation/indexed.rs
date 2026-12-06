//! Typed sparse source filling; metadata checks precede any numerical validation.
use super::{general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive, Storage, StorageRule},
    scalar::Representation,
};
use std::sync::Arc;

/// Sorted unique logical ordinals, established by the object's input adapter.
#[derive(Debug)]
pub(crate) struct IndexedNative<R: Representation> {
    pub(crate) entries: Arc<[(usize, R)]>,
}
impl<R: Representation> Primitive for IndexedNative<R> {
    fn name(&self) -> &'static str {
        "indexed native initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::of::<R::Domain>()
            .expect("registered representation domain")
            .admissible()
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Fixed(Storage::Sparse)
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        if output.representation != std::any::type_name::<R>() {
            return Err(Error::new(
                ErrorKind::Representation,
                "indexed input requires its native source representation; request an explicit conversion",
            ));
        }
        let axes = output.axes.clone();
        let storage = output.storage;
        let entries = Arc::clone(&self.entries);
        let length = crate::domain::validate_axes(&axes)?;
        Ok(Box::new(move |context, _| {
            produce_generated!(R, context, storage, &axes, |values| {
                values.resize_checked(length, R::storage_default())?;
                for (ordinal, value) in entries.iter().copied() {
                    value.validate().map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "indexed native initialization",
                            ordinal,
                            &axes,
                        ))
                    })?;
                    values.set_checked(ordinal, value)?;
                }
                Ok(())
            })
        }))
    }
}

/// Encoded indexed input retains raw bytes until each initialized launch.
#[derive(Debug)]
pub(crate) struct IndexedEncoded<R: crate::input::EncodedRepresentation> {
    bytes: Arc<[u8]>,
    representation: std::marker::PhantomData<R>,
}
impl<R: crate::input::EncodedRepresentation> IndexedEncoded<R> {
    pub(crate) fn new(bytes: Arc<[u8]>) -> Self {
        Self {
            bytes,
            representation: std::marker::PhantomData,
        }
    }
}
impl<R: crate::input::EncodedRepresentation> Primitive for IndexedEncoded<R> {
    fn name(&self) -> &'static str {
        "compressed encoded initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::of::<R::Domain>()
            .expect("registered representation domain")
            .admissible()
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Fixed(Storage::Sparse)
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        if output.representation != std::any::type_name::<R>() {
            return Err(Error::new(
                ErrorKind::Representation,
                "compressed source requires its recorded representation; convert explicitly",
            ));
        }
        let axes = output.axes.clone();
        let storage = output.storage;
        let bytes = Arc::clone(&self.bytes);
        let length = crate::domain::validate_axes(&axes)?;
        Ok(Box::new(move |context, _| {
            produce_generated!(R, context, storage, &axes, |values| {
                values.resize_checked(length, R::storage_default())?;
                for record in bytes.chunks_exact(R::ELEMENT_BYTES + 8) {
                    let ordinal = usize::try_from(
                        <u64 as crate::input::EncodedRepresentation>::decode_element(&record[..8])
                            .map_err(failure)?,
                    )
                    .map_err(|_| {
                        failure(Error::new(
                            ErrorKind::Indices,
                            "compressed ordinal exceeds this host address width",
                        ))
                    })?;
                    let value = R::decode_element(&record[8..]).map_err(failure)?;
                    value.validate().map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "compressed encoded initialization",
                            ordinal,
                            &axes,
                        ))
                    })?;
                    if value.is_storage_default() {
                        return Err(failure(Error::new(
                            ErrorKind::Domain,
                            "compressed records must omit canonical positive-zero or false values",
                        )));
                    }
                    values.set_checked(ordinal, value)?;
                }
                Ok(())
            })
        }))
    }
}
