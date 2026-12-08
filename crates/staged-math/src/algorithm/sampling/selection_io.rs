//! Persist a realized mathematical selection and its item set, independently of RNG and ordinal storage.
use super::{SampledIndex, SampledIndexState};
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SelectionDescriptor {
    items: Axis,
    selected_position: u64,
}
impl SampledIndex {
    /// Prepares this materialized mathematical selection without exposing or rebinding its ordinal carrier.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            snapshot(self.item_axis(), self.observe()?)
        })
    }
    /// Prepares reading a realized mathematical index; its private ordinal is rebound minimally at initialization.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            let (descriptor, _): (SelectionDescriptor, _) =
                record.into_described("sampled-index", 0)?;
            let position = usize::try_from(descriptor.selected_position).map_err(|_| {
                Error::new(
                    ErrorKind::Overflow,
                    "saved mathematical selection exceeds this platform's item capacity",
                )
            })?;
            descriptor.items.index_set().at_position(position)?;
            Self::from_ordinal(
                crate::scalar::scalar_operand(
                    crate::initialization::Initializer::from_integer_decimal(
                        descriptor.selected_position.to_string(),
                    )?,
                )?,
                descriptor.items,
            )
        })
    }
}
impl SampledIndexState {
    /// Prepares saving the realized selection and mathematical item set, without RNG or backend state.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            snapshot(self.item_axis(), self.observe()?)
        })
    }
}

/// The facade and independent owner share exactly one canonical selection record.
fn snapshot(items: &Axis, selected: crate::domain::Index) -> Result<Record> {
    let selected_position =
        u64::try_from(items.index_set().position(&selected)?).map_err(|_| {
            Error::new(
                ErrorKind::Overflow,
                "mathematical selection exceeds the canonical item capacity",
            )
        })?;
    Record::described(
        "sampled-index",
        &SelectionDescriptor {
            items: items.clone(),
            selected_position,
        },
        vec![],
    )
}
