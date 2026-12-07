#![cfg(all(feature = "cpu", feature = "algorithms", feature = "serde"))]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    algorithm::{Factorization, FactorizationAlgorithm, HouseholderQr, PivotedLu},
    execution::ExecutionContext,
    initialization,
    scalar::{ComplexValue, Representation},
    serialization::{reader, writer},
    tensor::{Axis, Matrix},
};
use std::{
    io::{Cursor, Read},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
fn identity<R: Representation>() -> Matrix {
    Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
        .and_then(|mut declaration| {
            declaration.with_initializer(initialization::identity_matrix())?;
            Ok(declaration)
        })
        .unwrap()
        .with_representation::<R>()
        .unwrap()
}
fn round_trip<A: FactorizationAlgorithm, R: Representation>(
    factors: Factorization<A>,
    context: &ExecutionContext,
    representation: &str,
) {
    let state = factors
        .with_maximum_iterations(1234)
        .unwrap()
        .prepare(context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let diagnostics = state.diagnostics().unwrap();
    let resident = context.resident_bytes();
    let mut bytes = Vec::new();
    let save = state.prepare_serialization_to(writer(&mut bytes)).unwrap();
    assert_eq!(context.resident_bytes(), resident);
    save.execute().unwrap();
    assert_eq!(&bytes[..8], b"STGMATH4");
    let restored =
        Factorization::<A>::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), resident);
    let prepared = restored
        .with_representation::<R>()
        .unwrap()
        .prepare(context)
        .unwrap();
    assert_eq!(context.resident_bytes(), resident);
    let restored = prepared.instantiate().unwrap();
    assert_eq!(restored.representation_name(), representation);
    let actual = restored.diagnostics().unwrap();
    assert_eq!(actual.algorithm, diagnostics.algorithm);
    assert_eq!(actual.numerical_rank, diagnostics.numerical_rank);
    assert_eq!((actual.rows, actual.columns), (2, 2));
    let mut rewritten = Vec::new();
    restored
        .prepare_serialization_to(writer(&mut rewritten))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(
        rewritten, bytes,
        "canonical original coefficients and iteration limit must survive recomputation"
    );
}
macro_rules! algorithm {
    ($matrix:ident,$context:ident,$representation:ty;$($operation:ident),+) => {$(
        round_trip::<_, $representation>((&$matrix).$operation().write_result_to(NewObject).unwrap(), &$context, std::any::type_name::<$representation>());
    )+};
}
#[test]
fn every_algorithm_and_field_precision_round_trips_through_one_canonical_format() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! precision { ($representation:ty) => {{
        let matrix = identity::<$representation>();
        algorithm!(matrix,context,$representation;lu_factorization,qr_factorization,cholesky_factorization,singular_value_decomposition,hermitian_eigendecomposition,schur_decomposition);
    }}; }
    precision!(f32);
    precision!(f64);
    precision!(ComplexValue<f32>);
    precision!(ComplexValue<f64>);
    macro_rules! eigen {
        ($component:ty) => {{
            let matrix = identity::<ComplexValue<$component>>();
            round_trip::<_, ComplexValue<$component>>(
                (&matrix)
                    .eigendecomposition()
                    .write_result_to(NewObject.codomain::<staged_math::domain::Complex>())
                    .unwrap(),
                &context,
                std::any::type_name::<ComplexValue<$component>>(),
            );
        }};
    }
    eigen!(f32);
    eigen!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
struct CountedReader {
    source: Cursor<Vec<u8>>,
    calls: Arc<AtomicUsize>,
}
impl Read for CountedReader {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.source.read(output)
    }
}
fn saved_operator(context: &ExecutionContext) -> Vec<u8> {
    let mut operator =
        Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
    operator
        .with_initializer(vec![0.1_f64, 0., 0., 2.])
        .unwrap();
    let state = operator
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    bytes
}
#[test]
fn loading_defers_io_then_numerical_fill_and_accepts_exactly_one_conversion_target() {
    let context = ExecutionContext::cpu().unwrap();
    let bytes = saved_operator(&context);
    let calls = Arc::new(AtomicUsize::new(0));
    let source = CountedReader {
        source: Cursor::new(bytes.clone()),
        calls: Arc::clone(&calls),
    };
    let plan = Factorization::<PivotedLu>::prepare_deserialization_from(reader(source))
        .unwrap()
        .with_conversion_to::<f32>()
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let definition = plan.execute().unwrap();
    assert!(calls.load(Ordering::SeqCst) > 0);
    assert_eq!(context.resident_bytes(), 0);
    let state = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(state.representation_name(), "f32");
    drop(state);
    let plan = Factorization::<PivotedLu>::prepare_deserialization_from(reader(Cursor::new(
        bytes.clone(),
    )))
    .unwrap()
    .with_exact_conversion_to::<f32>()
    .unwrap();
    let prepared = plan.execute().unwrap().prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        prepared.instantiate().err().unwrap().kind(),
        ErrorKind::Inexact
    );
    assert_eq!(context.resident_bytes(), 0);
    let source = CountedReader {
        source: Cursor::new(bytes),
        calls: Arc::clone(&calls),
    };
    let before = calls.load(Ordering::SeqCst);
    assert_eq!(
        Factorization::<PivotedLu>::prepare_deserialization_from(reader(source))
            .unwrap()
            .with_conversion_to::<f32>()
            .unwrap()
            .with_conversion_to::<f64>()
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(calls.load(Ordering::SeqCst), before);
}
fn rewrite_metadata(bytes: &[u8], key: &str, value: serde_json::Value) -> Vec<u8> {
    let length = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().unwrap())).unwrap();
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[16..16 + length]).unwrap();
    header["metadata"][key] = value;
    let header = serde_json::to_vec(&header).unwrap();
    let mut output = bytes[..8].to_vec();
    output.extend_from_slice(&u64::try_from(header.len()).unwrap().to_le_bytes());
    output.extend(header);
    output.extend_from_slice(&bytes[16 + length..]);
    output
}
#[test]
fn invalid_algorithms_and_limits_fail_structurally_but_invalid_numbers_wait_for_initialization() {
    let context = ExecutionContext::cpu().unwrap();
    let bytes = saved_operator(&context);
    assert_eq!(
        Factorization::<HouseholderQr>::prepare_deserialization_from(reader(Cursor::new(
            bytes.clone()
        )))
        .unwrap()
        .execute()
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Domain
    );
    for (key, value) in [
        ("algorithm", serde_json::json!(255)),
        ("maximum_iterations", serde_json::json!(0)),
    ] {
        let invalid = rewrite_metadata(&bytes, key, value);
        assert_eq!(
            Factorization::<PivotedLu>::prepare_deserialization_from(reader(Cursor::new(invalid)))
                .unwrap()
                .execute()
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Domain
        );
    }
    let real_eigen = rewrite_metadata(&bytes, "algorithm", serde_json::json!(6));
    let definition = Factorization::<staged_math::algorithm::GeneralEigendecomposition>::prepare_deserialization_from(reader(Cursor::new(real_eigen.clone()))).unwrap().execute().unwrap();
    assert_eq!(
        definition.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    let converted = Factorization::<staged_math::algorithm::GeneralEigendecomposition>::prepare_deserialization_from(reader(Cursor::new(real_eigen))).unwrap().with_conversion_to::<ComplexValue<f64>>().unwrap().execute().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
    assert_eq!(
        converted.representation_name(),
        std::any::type_name::<ComplexValue<f64>>()
    );
    drop(converted);
    let mut invalid = bytes;
    let end = invalid.len();
    invalid[end - 8..].copy_from_slice(&f64::NAN.to_le_bytes());
    let definition =
        Factorization::<PivotedLu>::prepare_deserialization_from(reader(Cursor::new(invalid)))
            .unwrap()
            .execute()
            .unwrap();
    let prepared = definition
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert!(prepared.instantiate().is_err());
    assert_eq!(context.resident_bytes(), 0);
}
