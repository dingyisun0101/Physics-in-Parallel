//! One admitted native transpose; backend types remain inside the tensor layer.
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive, StorageRule},
    preparation::{KernelElement as Element, runtime::ResidentStorage, value::ObjectMetadata},
    scalar::ComplexValue,
    tensor::Storage,
};

/// Independent matrix ownership and optional mathematical conjugation are fused.
#[derive(Debug)]
pub(super) struct Transpose {
    pub(super) conjugate: bool,
}
impl Primitive for Transpose {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        crate::preparation::cuda_transpose(output, inputs, self.conjugate)
    }

    fn name(&self) -> &'static str {
        if self.conjugate {
            "Hermitian transpose"
        } else {
            "matrix transpose"
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        inputs[0]
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        if self.conjugate {
            crate::domain::DomainSet::NUMERIC
        } else {
            crate::domain::DomainSet::ALL
        }
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 1
            || inputs[0].axes.len() != 2
            || output.axes.len() != 2
            || inputs[0].axes[0].index_set() != output.axes[1].index_set()
            || inputs[0].axes[1].index_set() != output.axes[0].index_set()
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "transpose requires exchanged row and column index sets",
            ));
        }
        // Keep the existing physical support treatment for compact matrices.
        if inputs[0].storage.is_packed() || output.storage.is_packed() {
            let mut alias_metadata = inputs[0].clone();
            alias_metadata.axes = output.axes.clone();
            let permute = crate::preparation::PermutationPrimitive(vec![1, 0])
                .prepare(&alias_metadata, inputs)?;
            let copy = crate::preparation::CopyPrimitive
                .prepare(output, std::slice::from_ref(&alias_metadata))?;
            let conjugate = if self.conjugate {
                Some(
                    crate::preparation::UnaryPrimitive(crate::object::UnaryArithmetic::Conjugation)
                        .prepare(output, std::slice::from_ref(output))?,
                )
            } else {
                None
            };
            let metadata = output.clone();
            return Ok(Box::new(move |context, inputs| {
                let alias = crate::preparation::value::ResidentValue {
                    metadata: alias_metadata.clone(),
                    storage: permute(context, inputs)?,
                };
                let storage = copy(context, &[&alias])?;
                if let Some(conjugate) = &conjugate {
                    conjugate(
                        context,
                        &[&crate::preparation::value::ResidentValue {
                            metadata: metadata.clone(),
                            storage,
                        }],
                    )
                } else {
                    Ok(storage)
                }
            }));
        }
        macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return if self.conjugate {lower::<$r,true>(output)} else {lower::<$r,false>(output)};})*};}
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
            "unregistered transpose representation",
        ))
    }
}
#[inline]
fn conjugate<R: Element, const CONJUGATE: bool>(value: R) -> staged_compute::Result<R> {
    if CONJUGATE {
        Ok(value.conjugation_of_validated())
    } else {
        Ok(value)
    }
}
fn lower<R: Element, const CONJUGATE: bool>(output: &ObjectMetadata) -> Result<PreparedPrimitive> {
    let metadata = output.clone();
    let rows = output.axes[1].len();
    let columns = output.axes[0].len();
    let length = crate::domain::validate_axes(&output.axes)?;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        let background = conjugate::<R, CONJUGATE>(R::storage_default())?;
        #[cfg(feature = "cpu")]
        if metadata.storage == Storage::Dense
            && let Some(source) = source.contiguous()
        {
            return ResidentStorage::native_owned::<R>(context, &metadata.axes, || {
                if length == 0 {
                    return Ok(Vec::new());
                }
                // A row-major owner is a column-major view of its transpose.
                // nalgebra initializes one independent allocation without zero-filling.
                let source = nalgebra::DMatrixView::from_slice(source, columns, rows);
                let mut values: Vec<R> = source.transpose().data.into();
                if CONJUGATE {
                    for value in &mut values {
                        *value = value.conjugation_of_validated();
                    }
                }
                Ok(values)
            });
        }
        if metadata.storage == Storage::Dense {
            return ResidentStorage::native::<R>(context, &metadata.axes, |values| {
                if length == 0 {
                    return Ok(());
                }
                values.resize(length, background);
                #[cfg(feature = "sparse")]
                if let Some(entries) = source.sparse_full() {
                    for (ordinal, value) in entries {
                        values[(ordinal % columns) * rows + ordinal / columns] =
                            conjugate::<R, CONJUGATE>(*value)?;
                    }
                    return Ok(());
                }
                for (ordinal, value) in values.iter_mut().enumerate() {
                    *value = conjugate::<R, CONJUGATE>(
                        source.get((ordinal % rows) * columns + ordinal / rows),
                    )?;
                }
                Ok(())
            });
        }
        #[cfg(all(feature = "sparse", feature = "cpu"))]
        if metadata.storage == Storage::Sparse
            && background.is_storage_default()
            && let Some(entries) = source.sparse_full()
        {
            return crate::preparation::produce_sparse_canonical::<R>(
                context,
                &metadata.axes,
                entries.len(),
                |values| {
                    for (ordinal, value) in entries {
                        let value = conjugate::<R, CONJUGATE>(*value)?;
                        if !value.is_storage_default() {
                            values.push(((ordinal % columns) * rows + ordinal / columns, value));
                        }
                    }
                    values.sort_unstable_by_key(|(ordinal, _)| *ordinal);
                    Ok(())
                },
            );
        }
        // Conjugating an implicit complex +0+0i produces explicit +0-0i.
        // Such a background cannot be omitted under the canonical sparse format.
        crate::preparation::produce_values::<R>(
            context,
            metadata.storage,
            &metadata.axes,
            |ordinal| {
                conjugate::<R, CONJUGATE>(source.get((ordinal % rows) * columns + ordinal / rows))
            },
        )
    }))
}
