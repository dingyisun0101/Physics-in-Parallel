#![cfg(all(feature = "cpu", feature = "serde"))]
use staged_math::{
    execution::ExecutionContext,
    input::{EncodedObject, SourceRepresentation},
    tensor::{Axis, Storage},
};

#[test]
fn compact_sources_validate_metadata_before_launch_and_numerical_values_at_launch() {
    let axes = [
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ];
    assert!(
        EncodedObject::from_compact_parts(
            Storage::Dense,
            SourceRepresentation::F32,
            axes.clone(),
            None,
            vec![0_u8; 16]
        )
        .is_err()
    );
    assert!(
        EncodedObject::from_compact_parts(
            Storage::Diagonal,
            SourceRepresentation::F32,
            axes.clone(),
            None,
            vec![0_u8; 16]
        )
        .is_err()
    );
    let malformed = EncodedObject::from_compact_parts(
        Storage::Diagonal,
        SourceRepresentation::Boolean,
        axes.clone(),
        None,
        vec![0_u8, 2],
    )
    .unwrap();
    let context = ExecutionContext::cpu().unwrap();
    let prepared = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
        let source = &malformed;
        let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
        declaration.with_initializer(source.clone())?;
        Ok(declaration)
    })()
    .unwrap()
    .prepare(&context)
    .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert!(prepared.instantiate().is_err());
    assert_eq!(context.resident_bytes(), 0);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(-0_f64).to_le_bytes());
    bytes.extend_from_slice(&(7_f64).to_le_bytes());
    let encoded = EncodedObject::from_compact_parts(
        Storage::Diagonal,
        SourceRepresentation::F64,
        axes.clone(),
        None,
        bytes.clone(),
    )
    .unwrap();
    let serialized = serde_json::to_value(&encoded).unwrap();
    assert_eq!(serialized["compact"], "diagonal");
    assert_eq!(
        serialized["schema_version"],
        staged_math::input::ENCODED_OBJECT_SCHEMA_VERSION
    );
    let decoded: EncodedObject = serde_json::from_value(serialized.clone()).unwrap();
    assert_eq!(decoded.encoded_bytes(), bytes);
    assert_eq!(decoded.axes(), axes);
    let prepared = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
        let source = &decoded;
        let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?
            .with_representation::<f64>()?;
        declaration.with_initializer(source.clone())?;
        Ok(declaration)
    })()
    .unwrap()
    .prepare(&context)
    .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(first.storage(), Storage::Diagonal);
    assert_eq!(context.resident_bytes(), 32);
    assert_eq!(
        first.observe().unwrap().native_values::<f64>().unwrap()[0].to_bits(),
        (-0_f64).to_bits()
    );
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
    for (field, value) in [
        ("compact", serde_json::json!("unknown")),
        ("sparse", serde_json::json!(true)),
        ("schema_version", serde_json::json!(1)),
    ] {
        let mut invalid = serialized.clone();
        invalid[field] = value;
        assert!(serde_json::from_value::<EncodedObject>(invalid).is_err());
    }
}
