#![cfg(all(feature = "cpu", feature = "serde", feature = "sparse"))]
use staged_math::{
    execution::ExecutionContext,
    input::{ENCODED_OBJECT_SCHEMA_VERSION, EncodedObject},
    tensor::{Axis, Matrix, Storage},
};

#[test]
fn one_envelope_preserves_native_bits_and_declared_storage() {
    let context = ExecutionContext::cpu().unwrap();
    let values = [1.5_f64, 0., 0., -0.];
    for storage in [Storage::Dense, Storage::Sparse, Storage::Diagonal] {
        let mut source =
            Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
                .unwrap()
                .with_representation::<f64>()
                .unwrap();
        source.with_initializer(values.to_vec()).unwrap();
        let source = source
            .with_storage(storage)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let encoded = source.encoded_object().unwrap();
        assert_eq!(encoded.schema_version(), ENCODED_OBJECT_SCHEMA_VERSION);
        let first_value = if storage == Storage::Sparse { 8 } else { 0 };
        assert_eq!(
            &encoded.encoded_bytes()[first_value..first_value + 8],
            &1.5_f64.to_le_bytes()
        );
        let wire = serde_json::to_value(&encoded).unwrap();
        assert!(wire.get("byte_order").is_none());
        let decoded: EncodedObject = serde_json::from_value(wire).unwrap();
        assert_eq!(decoded.encoded_bytes(), encoded.encoded_bytes());
        let restored = (|| -> staged_math::Result<staged_math::tensor::Matrix> {
            let source = &decoded;
            let declaration = {
                let axes: [staged_math::domain::Axis; 2] =
                    source.axes().to_vec().try_into().map_err(|_| {
                        staged_math::Error::new(
                            staged_math::ErrorKind::Indices,
                            "encoded matrix has the wrong number of axes",
                        )
                    })?;
                staged_math::tensor::Matrix::declare(axes[0].clone(), axes[1].clone())?
            };
            let mut declaration = declaration.with_representation::<f64>()?;
            declaration.with_initializer(source.clone())?;
            Ok(declaration)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
        assert_eq!(restored.storage(), storage);
        assert_eq!(restored.representation_name(), "f64");
        assert_eq!(
            restored
                .observe()
                .unwrap()
                .native_values::<f64>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            values.map(f64::to_bits)
        );
    }
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn experimental_versions_and_byte_order_overrides_are_rejected_before_filling() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Matrix::declare(Axis::with_length(1).unwrap(), Axis::with_length(1).unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(vec![7_f32]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let wire = serde_json::to_value(source.encoded_object().unwrap()).unwrap();
    drop(source);
    for version in [0, 1, 2, 3, u32::MAX] {
        let mut invalid = wire.clone();
        invalid["schema_version"] = serde_json::json!(version);
        assert!(serde_json::from_value::<EncodedObject>(invalid).is_err());
    }
    for override_value in ["LittleEndian", "BigEndian"] {
        let mut invalid = wire.clone();
        invalid["byte_order"] = serde_json::json!(override_value);
        assert!(serde_json::from_value::<EncodedObject>(invalid).is_err());
    }
    assert_eq!(context.resident_bytes(), 0);
}
