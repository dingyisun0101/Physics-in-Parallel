//! Pure structural objects use canonical metadata with no numerical payload or type selection.
use super::{CartesianLattice, CoordinateSpace};
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
macro_rules! descriptor {
    ($object:ty,$name:literal) => {
        impl $object {
            /// Prepares canonical structural output without writing bytes.
            pub fn prepare_serialization_to<'a>(
                &'a self,
                destination: impl Into<SerializationDestination<'a>>,
            ) -> Result<PreparedSerialization<'a>> {
                PreparedSerialization::new(destination, move || {
                    Record::described($name, self, Vec::new())
                })
            }
            /// Prepares a structural read; its descriptor needs no numerical manifestation.
            pub fn prepare_deserialization_from<'a>(
                source: impl Into<SerializationSource<'a>>,
            ) -> Result<PreparedDeserialization<'a, Self>> {
                PreparedDeserialization::new(source, |record| {
                    Ok(record.into_described($name, 0)?.0)
                })
            }
        }
    };
}
descriptor!(CartesianLattice, "cartesian_lattice");
descriptor!(CoordinateSpace, "coordinate_space");
