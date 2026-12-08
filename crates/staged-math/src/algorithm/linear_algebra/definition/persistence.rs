//! Persist canonical operator snapshots and mathematical algorithms, never backend objects.
use super::*;
use crate::{
    input::EncodedObject,
    preparation::RunSnapshot,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    algorithm: u8,
    maximum_iterations: u64,
}
/// Wire identifiers are independent of human-readable diagnostic names.
fn algorithm_code(method: Method) -> u8 {
    match method {
        Method::Lu => 0,
        Method::Qr => 1,
        Method::Cholesky => 2,
        Method::Svd => 3,
        Method::HermitianEigen => 4,
        Method::Schur => 5,
        Method::Eigen => 6,
    }
}
struct SourceObservation;
impl staged_compute::Observation<FactorValue> for SourceObservation {
    type Output = EncodedObject;
    fn observe(
        &self,
        context: &staged_compute::KernelContext<'_>,
        value: &FactorValue,
    ) -> staged_compute::Result<EncodedObject> {
        let source = value.source_snapshot(context)?;
        crate::input::encode_object(&source, &value.metadata.source)
            .map_err(crate::preparation::kernel_failure)
    }
}
fn restore<A: FactorizationAlgorithm>(
    record: Record,
    convert: fn(&EncodedObject) -> Result<Matrix>,
) -> Result<Factorization<A>> {
    let (descriptor, mut objects): (Descriptor, _) = record.into_described("factorization", 1)?;
    if descriptor.algorithm != algorithm_code(method::<A>()) {
        return Err(Error::new(
            ErrorKind::Domain,
            format!(
                "saved factorization algorithm differs from requested {}",
                method::<A>().name()
            ),
        ));
    }
    let maximum_iterations = usize::try_from(descriptor.maximum_iterations).map_err(|_| {
        Error::new(
            ErrorKind::Overflow,
            "saved factorization iteration limit exceeds this platform's capacity",
        )
    })?;
    Factorization::new(&convert(
        &objects.pop().expect("checked factor operator payload"),
    )?)?
    .with_maximum_iterations(maximum_iterations)
}
impl<A: FactorizationAlgorithm> Factorization<A> {
    /// Prepares the materialized operator snapshot and algorithm without serializing backend factors.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            crate::execution::with_object_state(self, snapshot::<A>)
        })
    }
    /// Prepares reading an operator snapshot and this mathematical algorithm; decomposition waits for initialization.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(record, EncodedObject::matrix_definition)
        })
    }
}
impl<A: FactorizationAlgorithm> FactorizationState<A> {
    /// Prepares saving the original operator and algorithm, excluding backend factor arrays and executable state.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || snapshot(self))
    }
}

/// Both public ownership paths encode the original operator and the same algorithm descriptor.
fn snapshot<A: FactorizationAlgorithm>(state: &FactorizationState<A>) -> Result<Record> {
    let descriptor = Descriptor {
        algorithm: algorithm_code(state.metadata.method),
        maximum_iterations: u64::try_from(state.metadata.maximum_iterations).map_err(|_| {
            Error::new(
                ErrorKind::Overflow,
                "factorization iteration limit exceeds the canonical format",
            )
        })?,
    };
    let source = state
        .instance
        .observe_with(SourceObservation)
        .map_err(execution_error)?;
    Record::described("factorization", &descriptor, vec![source])
}
impl<A: FactorizationAlgorithm> PreparedDeserialization<'_, Factorization<A>> {
    /// Selects one explicit new-operator conversion; the algorithm is reapplied at initialization.
    pub fn with_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(record, EncodedObject::converted_matrix_definition::<R>)
        })
    }
    /// Requires exact coefficient round trips before factoring the converted operator.
    pub fn with_exact_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                EncodedObject::exactly_converted_matrix_definition::<R>,
            )
        })
    }
}
