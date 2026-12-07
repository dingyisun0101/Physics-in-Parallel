#![cfg(all(feature = "cpu", feature = "serde"))]
use staged_math::{
    ErrorKind,
    execution::ExecutionContext,
    scalar::{ComplexValue, Scalar},
    serialization::{self, SerializationSource},
};
use std::{
    io::{self, Cursor, Read, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

struct CountedReader {
    data: Cursor<Vec<u8>>,
    reads: Arc<AtomicUsize>,
}
impl Read for CountedReader {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.data.read(bytes)
    }
}
struct CountedWriter {
    data: Arc<Mutex<Vec<u8>>>,
    maximum: usize,
}
impl Write for CountedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut output = self.data.lock().unwrap();
        let length = bytes.len().min(self.maximum.saturating_sub(output.len()));
        if length == 0 {
            return Err(io::Error::other("intentional canonical writer failure"));
        }
        output.extend_from_slice(&bytes[..length]);
        Ok(length)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "staged-math-io-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create task-owned test directory: {error}"),
            }
        }
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn stream_preparation_does_no_io_and_numbers_decode_only_at_initialization() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(1.5_f32).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let output = Arc::new(Mutex::new(Vec::new()));
    let save = source
        .prepare_serialization_to(serialization::writer(CountedWriter {
            data: output.clone(),
            maximum: usize::MAX,
        }))
        .unwrap();
    assert!(output.lock().unwrap().is_empty());
    save.execute().unwrap();
    let bytes = output.lock().unwrap().clone();
    assert_eq!(&bytes[..8], b"STGMATH4");
    assert_eq!(&bytes[bytes.len() - 4..], &1.5_f32.to_le_bytes());
    let reads = Arc::new(AtomicUsize::new(0));
    let load = Scalar::prepare_deserialization_from(serialization::reader(CountedReader {
        data: Cursor::new(bytes.clone()),
        reads: reads.clone(),
    }))
    .unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    let definition = load.execute().unwrap();
    assert!(reads.load(Ordering::Relaxed) > 0);
    drop(source);
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        1.5
    );
    let mut invalid = bytes;
    let length = invalid.len();
    invalid[length - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    let definition =
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(invalid)))
            .unwrap()
            .execute()
            .unwrap();
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        prepared.instantiate().err().unwrap().kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn every_native_representation_round_trips_without_an_extra_type_choice() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($value:expr) => {{
            fn round_trip<R: staged_math::scalar::Representation>(
                original: R,
                context: &ExecutionContext,
            ) {
                let mut state = Scalar::declare()
                    .unwrap()
                    .with_representation::<R>()
                    .unwrap();
                state.with_initializer(original).unwrap();
                let state = state
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut bytes = Vec::new();
                state
                    .prepare_serialization_to(serialization::writer(&mut bytes))
                    .unwrap()
                    .execute()
                    .unwrap();
                let definition =
                    Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(bytes)))
                        .unwrap()
                        .execute()
                        .unwrap();
                let restored = definition
                    .with_representation::<R>()
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                assert_eq!(
                    restored.encoded_object().unwrap().encoded_bytes(),
                    state.encoded_object().unwrap().encoded_bytes()
                );
                assert_eq!(restored.representation_name(), state.representation_name());
            }
            round_trip($value, &context);
        }};
    }
    check!(i8::MIN);
    check!(i16::MIN);
    check!(i32::MIN);
    check!(i64::MIN);
    check!(i128::MIN);
    check!(isize::MIN);
    check!(u8::MAX);
    check!(u16::MAX);
    check!(u32::MAX);
    check!(u64::MAX);
    check!(u128::MAX);
    check!(usize::MAX);
    check!(-0_f32);
    check!(f64::from_bits(1));
    check!(true);
    check!(ComplexValue::new(-0_f32, f32::from_bits(1)));
    check!(ComplexValue::new(-0_f64, f64::from_bits(1)));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn malformed_records_and_byte_limits_fail_without_numerical_owners() {
    let context = ExecutionContext::cpu().unwrap();
    let mut state = Scalar::declare()
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    state.with_initializer(7_u128).unwrap();
    let state = state
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(state);
    for length in 0..bytes.len() {
        let source = serialization::reader(Cursor::new(bytes[..length].to_vec()));
        assert!(
            Scalar::prepare_deserialization_from(source)
                .unwrap()
                .execute()
                .is_err(),
            "truncation at byte {length}"
        );
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(trailing)))
            .unwrap()
            .execute()
            .is_err()
    );
    let limited = serialization::reader(Cursor::new(bytes.clone()))
        .with_maximum_bytes(bytes.len() as u64 - 1);
    assert!(
        Scalar::prepare_deserialization_from(limited)
            .unwrap()
            .execute()
            .is_err()
    );
    let mut oversized = b"STGMATH4".to_vec();
    oversized.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(oversized)))
            .unwrap()
            .execute()
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn a_prepared_file_source_initializes_a_remote_declaration_in_one_call() {
    let directory = Directory::new();
    let path = directory.0.join("initial-amplitude.staged");
    let declaration = Scalar::declare().unwrap();
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    source.with_initializer(0.125_f64).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    source
        .prepare_serialization_to(&path)
        .unwrap()
        .execute()
        .unwrap();
    drop(source);
    let ready = declaration
        .with_representation::<f64>()
        .unwrap()
        .prepare_from(
            Scalar::prepare_deserialization_from(&path).unwrap(),
            &context,
        )
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.representation_name(), "f64");
    assert_eq!(
        ready.observe().unwrap().native_value::<f64>().unwrap(),
        0.125
    );
    drop(ready);
    let incompatible = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    assert!(
        incompatible
            .prepare_from(
                Scalar::prepare_deserialization_from(&path).unwrap(),
                &context
            )
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn load_conversion_is_explicit_deferred_and_chosen_once() {
    let context = ExecutionContext::cpu().unwrap();
    let mut state = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    state.with_initializer(0.1_f64).unwrap();
    let state = state
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(state);
    let definition =
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(bytes.clone())))
            .unwrap()
            .with_conversion_to::<f32>()
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let ready = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.representation_name(), "f32");
    assert_eq!(
        ready.observe().unwrap().native_value::<f32>().unwrap(),
        0.1_f32
    );
    drop(ready);
    let definition =
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(bytes.clone())))
            .unwrap()
            .with_exact_conversion_to::<f32>()
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Inexact
    );
    assert_eq!(context.resident_bytes(), 0);
    let reads = Arc::new(AtomicUsize::new(0));
    let source = serialization::reader(CountedReader {
        data: Cursor::new(bytes),
        reads: reads.clone(),
    });
    let prepared = Scalar::prepare_deserialization_from(source)
        .unwrap()
        .with_conversion_to::<f32>()
        .unwrap();
    assert_eq!(
        prepared.with_conversion_to::<f64>().err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);
}

#[test]
fn foreign_pointer_width_requires_an_explicit_load_conversion() {
    let context = ExecutionContext::cpu().unwrap();
    let mut state = Scalar::declare()
        .unwrap()
        .with_representation::<usize>()
        .unwrap();
    state.with_initializer(7_usize).unwrap();
    let state = state
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(state);
    let header_length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[16..16 + header_length]).unwrap();
    let width = if size_of::<usize>() == 8 { 4 } else { 8 };
    header["objects"][0]["source_representation"] = serde_json::json!({"Usize":{"bytes":width}});
    header["objects"][0]["byte_count"] = serde_json::json!(width);
    let metadata = serde_json::to_vec(&header).unwrap();
    let mut foreign = b"STGMATH4".to_vec();
    foreign.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    foreign.extend_from_slice(&metadata);
    foreign.extend_from_slice(&7_u64.to_le_bytes()[..width]);
    assert_eq!(
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(foreign.clone())))
            .unwrap()
            .execute()
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let restored =
        Scalar::prepare_deserialization_from(serialization::reader(Cursor::new(foreign)))
            .unwrap()
            .with_exact_conversion_to::<u16>()
            .unwrap()
            .execute()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
    assert_eq!(restored.representation_name(), "u16");
    assert_eq!(
        restored.observe().unwrap().native_value::<u16>().unwrap(),
        7
    );
}

#[test]
fn file_endpoints_are_deferred_and_match_the_canonical_stream_bytes() {
    let directory = Directory::new();
    let path = directory.0.join("temperature.staged");
    let load = Scalar::prepare_deserialization_from(&path).unwrap();
    assert!(!path.exists());
    let context = ExecutionContext::cpu().unwrap();
    let mut state = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    state.with_initializer(-0_f64).unwrap();
    let state = state
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let save = state.prepare_serialization_to(&path).unwrap();
    assert!(!path.exists());
    save.execute().unwrap();
    let mut streamed = Vec::new();
    state
        .prepare_serialization_to(serialization::writer(&mut streamed))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), streamed);
    let restored = load
        .execute()
        .unwrap()
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        restored
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (-0_f64).to_bits()
    );
    let limited = SerializationSource::from(&path).with_maximum_bytes(1);
    assert!(
        Scalar::prepare_deserialization_from(limited)
            .unwrap()
            .execute()
            .is_err()
    );
    std::fs::write(&path, b"previous contents").unwrap();
    let save = state.prepare_serialization_to(&path).unwrap();
    drop(save);
    assert_eq!(std::fs::read(&path).unwrap(), b"previous contents");
    state
        .prepare_serialization_to(&path)
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), streamed);
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 1);
}

#[test]
fn failed_writes_preserve_the_source_and_clean_unpublished_temporary_files() {
    let context = ExecutionContext::cpu().unwrap();
    let mut state = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    state.with_initializer(1.25_f32).unwrap();
    let state = state
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let output = Arc::new(Mutex::new(Vec::new()));
    let destination = serialization::writer(CountedWriter {
        data: output.clone(),
        maximum: 24,
    });
    assert!(
        state
            .prepare_serialization_to(destination)
            .unwrap()
            .execute()
            .is_err()
    );
    assert_eq!(output.lock().unwrap().len(), 24);
    assert_eq!(
        state.observe().unwrap().native_value::<f32>().unwrap(),
        1.25
    );
    let directory = Directory::new();
    let destination = directory.0.join("existing-directory");
    std::fs::create_dir(&destination).unwrap();
    let marker = destination.join("preserve");
    std::fs::write(&marker, b"unchanged").unwrap();
    assert!(
        state
            .prepare_serialization_to(&destination)
            .unwrap()
            .execute()
            .is_err()
    );
    assert_eq!(std::fs::read(&marker).unwrap(), b"unchanged");
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 1);
    assert_eq!(
        state.observe().unwrap().native_value::<f32>().unwrap(),
        1.25
    );
}

#[cfg(feature = "sparse")]
#[test]
fn container_roles_and_storage_survive_the_same_file_grammar() {
    use staged_math::tensor::{Axis, Matrix, Storage, Tensor, Vector};
    let context = ExecutionContext::cpu().unwrap();
    for storage in [Storage::Dense, Storage::Sparse, Storage::Diagonal] {
        let mut state =
            Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
                .unwrap()
                .with_representation::<f64>()
                .unwrap();
        state.with_initializer(vec![1.5_f64, 0., 0., -0.]).unwrap();
        let state = state
            .with_storage(storage)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut bytes = Vec::new();
        state
            .prepare_serialization_to(serialization::writer(&mut bytes))
            .unwrap()
            .execute()
            .unwrap();
        assert!(
            Tensor::prepare_deserialization_from(serialization::reader(Cursor::new(bytes.clone())))
                .unwrap()
                .execute()
                .is_err()
        );
        let restored =
            Matrix::prepare_deserialization_from(serialization::reader(Cursor::new(bytes)))
                .unwrap()
                .execute()
                .unwrap()
                .with_representation::<f64>()
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
        assert_eq!(restored.storage(), storage);
        assert_eq!(restored.representation_name(), "f64");
        assert_eq!(
            restored.encoded_object().unwrap().encoded_bytes(),
            state.encoded_object().unwrap().encoded_bytes()
        );
    }
    let mut state = Vector::declare(Axis::with_labels(["x", "y"]).unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    state.with_initializer(vec![3_i16, 5]).unwrap();
    let state = state
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .observe()
        .unwrap()
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let restored = Vector::prepare_deserialization_from(serialization::reader(Cursor::new(bytes)))
        .unwrap()
        .execute()
        .unwrap()
        .with_representation::<i16>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(restored.component_axis(), state.component_axis());
    assert_eq!(
        restored.observe().unwrap().native_values::<i16>().unwrap(),
        &[3, 5]
    );
}

#[cfg(all(feature = "formulations", feature = "algorithms"))]
#[test]
fn structural_roles_fields_maps_and_bases_restore_without_early_filling() {
    use staged_math::{
        algorithm::coordinates::{Basis, LinearMap},
        formulation::Field,
        structure::{CartesianLattice, CoordinateSpace},
        tensor::{Axis, Matrix, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let topology =
        CartesianLattice::new([Axis::with_integer_indices(-1..=0).unwrap()], [true]).unwrap();
    let mut values = Tensor::declare([
        topology.axes()[0].clone(),
        Axis::with_labels(["x", "y"]).unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    values.with_initializer(vec![1_f64, 2., 3., 4.]).unwrap();
    let field = Field::from_tensor(topology.clone(), &values)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut field_bytes = Vec::new();
    field
        .prepare_serialization_to(serialization::writer(&mut field_bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(field);
    let restored =
        Field::prepare_deserialization_from(serialization::reader(Cursor::new(field_bytes)))
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(restored.topology().axes(), topology.axes());
    assert_eq!(
        restored.topology().periodic_axes(),
        topology.periodic_axes()
    );
    let restored = restored
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        restored
            .values()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2., 3., 4.]
    );
    drop(restored);
    let mut topology_bytes = Vec::new();
    topology
        .prepare_serialization_to(serialization::writer(&mut topology_bytes))
        .unwrap()
        .execute()
        .unwrap();
    let recovered = CartesianLattice::prepare_deserialization_from(serialization::reader(
        Cursor::new(topology_bytes),
    ))
    .unwrap()
    .execute()
    .unwrap();
    assert_eq!(recovered.axes(), topology.axes());
    assert_eq!(recovered.periodic_axes(), topology.periodic_axes());
    let source = CoordinateSpace::new(
        Axis::with_labels(["x", "y"])
            .unwrap()
            .with_name("source_coordinates")
            .unwrap(),
    );
    let target = CoordinateSpace::new(
        source
            .coordinate_axis()
            .with_name("target_coordinates")
            .unwrap(),
    );
    let mut space_bytes = Vec::new();
    source
        .prepare_serialization_to(serialization::writer(&mut space_bytes))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(
        CoordinateSpace::prepare_deserialization_from(serialization::reader(Cursor::new(
            space_bytes
        )))
        .unwrap()
        .execute()
        .unwrap(),
        source
    );
    let mut coefficients = Matrix::declare(
        target.coordinate_axis().with_name("row").unwrap(),
        source.coordinate_axis().with_name("column").unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    coefficients
        .with_initializer(vec![1_f64, 0., 0., 1.])
        .unwrap();
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(source.clone(), target.clone())
                .unwrap();
        coordinate_map.with_initializer(&coefficients).unwrap();
        coordinate_map
    };
    let ready = map
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut map_bytes = Vec::new();
    ready
        .prepare_serialization_to(serialization::writer(&mut map_bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(ready);
    let restored =
        LinearMap::prepare_deserialization_from(serialization::reader(Cursor::new(map_bytes)))
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(restored.source_space(), &source);
    assert_eq!(restored.target_space(), &target);
    assert_eq!(context.resident_bytes(), 0);
    let ready = (|| -> staged_math::Result<staged_math::algorithm::coordinates::Basis> {
        let map = &map;
        let mut result = staged_math::algorithm::coordinates::Basis::declare(
            map.source_space().clone(),
            map.target_space().clone(),
        )?;
        result.with_initializer(map.coefficients())?;
        Ok(result)
    })()
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    let mut basis_bytes = Vec::new();
    ready
        .prepare_serialization_to(serialization::writer(&mut basis_bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(ready);
    let restored = Basis::prepare_deserialization_from(serialization::reader(Cursor::new(
        basis_bytes.clone(),
    )))
    .unwrap()
    .execute()
    .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        restored
            .with_representation::<f64>()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .diagnostics()
            .unwrap()
            .numerical_rank,
        Some(2)
    );
    let length = basis_bytes.len();
    basis_bytes[length - 32..].fill(0);
    let dependent =
        Basis::prepare_deserialization_from(serialization::reader(Cursor::new(basis_bytes)))
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        dependent
            .with_representation::<f64>()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Inexact
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn canonical_checkpoint_io_restores_the_retained_program_state() {
    use staged_math::{
        MathematicalOperations, ThisObject,
        execution::{StateCheckpoint, UpdatePlan},
        real,
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut counter = staged_math::scalar::Scalar::declare().unwrap();
    counter.with_initializer(real!(1)).unwrap();
    let step = (&mut counter)
        .scalar_addition(&real!(2))
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = UpdatePlan::ordered((step,)).prepare(&context).unwrap();
    let mut run = prepared.instantiate().unwrap();
    run.execute().unwrap();
    let checkpoint = run.checkpoint("canonical-counter:v1").unwrap();
    let mut bytes = Vec::new();
    checkpoint
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(run);
    let checkpoint =
        StateCheckpoint::prepare_deserialization_from(serialization::reader(Cursor::new(bytes)))
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(checkpoint.completed_steps(), 1);
    let mut restored = prepared
        .instantiate_from_checkpoint(&checkpoint, "canonical-counter:v1")
        .unwrap();
    restored.execute().unwrap();
    assert_eq!(restored.completed_steps(), 2);
    assert_eq!(
        restored
            .observe(&counter)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        5.
    );
}

#[cfg(all(feature = "formulations", feature = "algorithms", feature = "sparse"))]
#[test]
fn explicit_load_conversion_preserves_every_numeric_role_and_storage_contract() {
    use staged_math::{
        algorithm::coordinates::{Basis, LinearMap},
        formulation::Field,
        structure::{CartesianLattice, CoordinateSpace},
        tensor::{Axis, Matrix, Storage, Tensor, Vector},
    };
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! converted {
        ($object:ty,$state:expr,$converted:ident,$checks:block) => {{
            let mut bytes = Vec::new();
            $state
                .prepare_serialization_to(serialization::writer(&mut bytes))
                .unwrap()
                .execute()
                .unwrap();
            for exact in [false, true] {
                let plan = <$object>::prepare_deserialization_from(serialization::reader(
                    Cursor::new(bytes.clone()),
                ))
                .unwrap();
                let plan = if exact {
                    plan.with_exact_conversion_to::<f32>().unwrap()
                } else {
                    plan.with_conversion_to::<f32>().unwrap()
                };
                let $converted = plan
                    .execute()
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                $checks
            }
        }};
    }
    let components = Axis::with_labels(["x", "y"]).unwrap();
    let mut tensor = Tensor::declare([components.clone()])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    tensor.with_initializer(vec![0.5_f64, -0.]).unwrap();
    let tensor = tensor
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    converted!(Tensor, tensor, restored, {
        assert_eq!(restored.representation_name(), "f32");
        assert_eq!(restored.axes(), tensor.axes());
        assert_eq!(
            restored.observe().unwrap().native_values::<f32>().unwrap()[1].to_bits(),
            (-0_f32).to_bits()
        );
    });
    let mut vector = Vector::declare(components.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    vector.with_initializer(vec![1_f64, 2.]).unwrap();
    let vector = vector
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    converted!(Vector, vector, restored, {
        assert_eq!(restored.representation_name(), "f32");
        assert_eq!(restored.component_axis(), &components);
    });
    for storage in [Storage::Dense, Storage::Sparse, Storage::Diagonal] {
        let mut matrix = Matrix::declare(components.clone(), components.clone())
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
        matrix.with_initializer(vec![1_f64, 0., 0., 2.]).unwrap();
        let matrix = matrix
            .with_storage(storage)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        converted!(Matrix, matrix, restored, {
            assert_eq!(restored.representation_name(), "f32");
            assert_eq!(restored.storage(), storage);
            assert_eq!(
                restored.observe().unwrap().native_values::<f32>().unwrap(),
                &[1., 0., 0., 2.]
            );
        });
    }
    let topology = CartesianLattice::periodic([components.clone()]).unwrap();
    let field = Field::from_tensor(
        topology.clone(),
        &Tensor::declare([components.clone()])
            .and_then(|declaration| declaration.with_representation::<f64>())
            .and_then(|mut declaration| {
                declaration.with_initializer(vec![1_f64, 2.])?;
                Ok(declaration)
            })
            .unwrap(),
    )
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    converted!(Field, field, restored, {
        assert_eq!(restored.values().representation_name(), "f32");
        assert_eq!(
            restored.topology().periodic_axes(),
            topology.periodic_axes()
        );
        assert_eq!(restored.topology().axes(), topology.axes());
    });
    let space = CoordinateSpace::new(components.clone());
    let map = (|| -> staged_math::Result<staged_math::algorithm::coordinates::LinearMap> {
        let mut result =
            staged_math::algorithm::coordinates::LinearMap::declare(space.clone(), space.clone())?;
        result.with_initializer(
            Matrix::declare(components.clone(), components)
                .and_then(|declaration| declaration.with_representation::<f64>())
                .and_then(|mut declaration| {
                    declaration.with_initializer(vec![1_f64, 0., 0., 1.])?;
                    Ok(declaration)
                })
                .unwrap(),
        )?;
        Ok(result)
    })()
    .unwrap();
    let ready_map = map
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    converted!(LinearMap, ready_map, restored, {
        assert_eq!(restored.coefficients().representation_name(), "f32");
        assert_eq!(restored.source_space(), &space);
        assert_eq!(restored.target_space(), &space);
    });
    let basis = (|| -> staged_math::Result<staged_math::algorithm::coordinates::Basis> {
        let map = &map;
        let mut result = staged_math::algorithm::coordinates::Basis::declare(
            map.source_space().clone(),
            map.target_space().clone(),
        )?;
        result.with_initializer(map.coefficients())?;
        Ok(result)
    })()
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    converted!(Basis, basis, restored, {
        assert_eq!(
            restored
                .generating_map()
                .coefficients()
                .representation_name(),
            "f32"
        );
        assert_eq!(restored.diagnostics().unwrap().numerical_rank, Some(2));
    });
}

#[cfg(all(feature = "structures", feature = "algorithms"))]
#[test]
fn known_nonfield_basis_and_factor_domains_fail_before_source_callbacks() {
    use staged_math::{
        MathematicalOperations, NewObject,
        initialization::generated_native,
        structure::CoordinateSpace,
        tensor::{Axis, Matrix},
    };
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = calls.clone();
    let components = Axis::with_labels(["x", "y"]).unwrap();
    let mut coefficients = Matrix::declare(components.clone(), components.clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    coefficients
        .with_initializer(generated_native::<i16, _>(move |_| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
            Ok(1)
        }))
        .unwrap();
    let factorization = (&coefficients)
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        factorization.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    let space = CoordinateSpace::new(components);
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(space.clone(), space).unwrap();
        coordinate_map.with_initializer(&coefficients).unwrap();
        coordinate_map
    };
    let basis = {
        let map = &map;
        let mut basis = staged_math::algorithm::coordinates::Basis::declare(
            map.source_space().clone(),
            map.target_space().clone(),
        )
        .unwrap();
        basis.with_initializer(map.coefficients()).unwrap();
        basis
    };
    assert_eq!(
        basis.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(context.resident_bytes(), 0);
}
