//! Coordinate roles preserve both ordered space descriptors and native coefficient bits.
use super::{Basis, BasisState, LinearMap, LinearMapState};
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
    structure::CoordinateSpace,
};
fn snapshot(map: &LinearMapState, kind: &str) -> Result<Record> {
    Record::described(
        kind,
        &[map.source_space(), map.target_space()],
        vec![map.coefficients().encoded_object()?],
    )
}
fn restore(
    record: Record,
    kind: &str,
    convert: fn(&crate::input::EncodedObject) -> Result<crate::tensor::Matrix>,
) -> Result<LinearMap> {
    let ([source, target], mut objects): ([CoordinateSpace; 2], _) =
        record.into_described(kind, 1)?;
    LinearMap::new(
        source,
        target,
        &convert(&objects.pop().expect("checked map payload"))?,
    )
}
impl LinearMap {
    /// Prepares the coordinate roles and current materialized coefficients without a public owner conversion.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Record::described(
                "linear_map",
                &[self.source_space(), self.target_space()],
                vec![self.observe()?.encoded_object()?],
            )
        })
    }
    /// Prepares loading the source/target spaces and encoded coefficients without filling numbers.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(
                record,
                "linear_map",
                crate::input::EncodedObject::matrix_definition,
            )
        })
    }
}
impl LinearMapState {
    /// Prepares saving both coordinate-space roles with one coherent coefficient payload.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || snapshot(self, "linear_map"))
    }
}
impl Basis {
    /// Prepares current generating vectors and their coordinate roles; recomputable factors are omitted.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            let map = self.generating_map();
            Record::described(
                "basis",
                &[map.source_space(), map.target_space()],
                vec![self.observe()?.encoded_object()?],
            )
        })
    }
    /// Prepares loading a candidate basis; numerical independence is revalidated at initialization.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            Self::from_linear_map(&restore(
                record,
                "basis",
                crate::input::EncodedObject::matrix_definition,
            )?)
        })
    }
}
impl BasisState {
    /// Prepares saving generating vectors and their coordinate roles, excluding recomputable factors.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            snapshot(self.generating_map(), "basis")
        })
    }
}
impl PreparedDeserialization<'_, LinearMap> {
    /// Converts new coefficients while retaining both ordered coordinate-space descriptors.
    pub fn with_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                "linear_map",
                crate::input::EncodedObject::converted_matrix_definition::<R>,
            )
        })
    }
    /// Requires exact numerical coefficient round trips at the explicitly requested representation.
    pub fn with_exact_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                "linear_map",
                crate::input::EncodedObject::exactly_converted_matrix_definition::<R>,
            )
        })
    }
}
impl PreparedDeserialization<'_, Basis> {
    /// Converts new generating vectors; independence is revalidated at initialization.
    pub fn with_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            Basis::from_linear_map(&restore(
                record,
                "basis",
                crate::input::EncodedObject::converted_matrix_definition::<R>,
            )?)
        })
    }
    /// Requires exact numerical vector round trips and a valid basis at the requested representation.
    pub fn with_exact_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            Basis::from_linear_map(&restore(
                record,
                "basis",
                crate::input::EncodedObject::exactly_converted_matrix_definition::<R>,
            )?)
        })
    }
}
