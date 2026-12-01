//! Tensor adaptation of typed sparse sources; input owns no upward tensor dependency.
use crate::{Error, ErrorKind, Result, domain::Axis, input::NativeEntries, scalar::Representation};
impl<R: Representation> crate::initialization::InitializerRecipe<super::Tensor<R::Domain>>
    for NativeEntries<R>
{
    fn define(self, axes: &[Axis]) -> Result<super::Tensor<R::Domain>> {
        let mut entries = Vec::with_capacity(self.entries.len());
        for (coordinates, value) in self.entries {
            if coordinates.len() != axes.len() {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "indexed input must specify one mathematical index for every axis",
                ));
            }
            let mut ordinal = 0;
            for (coordinate, axis) in coordinates.iter().zip(axes) {
                ordinal = ordinal * axis.len() + axis.index_set().position(coordinate)?;
            }
            entries.push((ordinal, value));
        }
        entries.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::new(
                ErrorKind::Indices,
                "indexed input contains a repeated mathematical coordinate",
            ));
        }
        Ok(super::Tensor::from_definition(
            crate::object::ObjectDefinition::primitive(
                axes.to_vec().into(),
                vec![],
                crate::preparation::IndexedNative {
                    entries: entries.into(),
                },
            )?
            .with_representation::<R>()?,
        ))
    }
}
