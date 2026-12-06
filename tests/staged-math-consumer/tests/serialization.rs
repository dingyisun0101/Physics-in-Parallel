#![cfg(feature = "serde")]
use staged_math::{
    ErrorKind,
    domain::Real,
    execution::ExecutionContext,
    input::{self, EncodedObject, SourceRepresentation},
    scalar::{IntegerBounds, Scalar},
    tensor::{Axis, Tensor},
};

/// JSON can round-trip complete u128 values and bounds without an intermediate JSON float.
#[test]
fn serialized_raw_sources_preserve_exact_width_labels_bounds_and_signed_zero() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_integer_indices(-1..=0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    source
        .with_initializer(input::native_values(vec![u128::MAX - 1, u128::MAX]))
        .unwrap();
    let source = source
        .with_integer_bounds(IntegerBounds::inclusive((u128::MAX - 1)..=u128::MAX).unwrap())
        .unwrap()
        .materialize(&context)
        .unwrap();
    let encoded = source.encoded_object().unwrap();
    let text = serde_json::to_string(&encoded).unwrap();
    assert!(text.contains(&format!("\"{}\"", u128::MAX)));
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let raw: EncodedObject = serde_json::from_value(value).unwrap();
    assert_eq!(raw.source_representation(), SourceRepresentation::U128);
    let definition = raw.tensor_definition().unwrap();
    let before = context.resident_bytes();
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), before);
    let restored = prepared.materialize().unwrap();
    assert_eq!(restored.axes(), source.axes());
    assert_eq!(restored.integer_bounds(), source.integer_bounds());
    assert_eq!(
        restored.observe().unwrap().native_values::<u128>().unwrap(),
        &[u128::MAX - 1, u128::MAX]
    );
    assert_eq!(
        raw.exactly_converted_tensor_definition::<f64>()
            .unwrap()
            .materialize(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Inexact
    );
    assert_eq!(
        raw.tensor_definition()
            .unwrap()
            .with_domain::<Real>()
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    assert!(
        raw.tensor_definition()
            .unwrap()
            .with_representation::<u64>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    let mut zero = Scalar::declare().unwrap();
    zero.with_initializer(input::native_value(-0_f64)).unwrap();
    let zero = zero.materialize(&context).unwrap();
    let bytes = serde_json::to_vec(&zero.encoded_object().unwrap()).unwrap();
    let raw: EncodedObject = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        raw.scalar_definition()
            .unwrap()
            .materialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (-0_f64).to_bits()
    );
}

/// Header validity is established while decoding; numerical values stay deferred until launch.
#[test]
fn malformed_headers_fail_early_and_invalid_values_fail_at_initialization() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = [Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()];
    let encoded = EncodedObject::from_parts(
        input::ENCODED_OBJECT_SCHEMA_VERSION,
        SourceRepresentation::F32,
        axes,
        None,
        f32::NAN.to_le_bytes().to_vec(),
    )
    .unwrap();
    let json = serde_json::to_value(&encoded).unwrap();
    let source: EncodedObject = serde_json::from_value(json.clone()).unwrap();
    let plan = source
        .tensor_definition()
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        plan.materialize().err().unwrap().kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(context.resident_bytes(), 0);
    let mut wrong_version = json.clone();
    wrong_version["schema_version"] = serde_json::json!(999);
    assert!(serde_json::from_value::<EncodedObject>(wrong_version).is_err());
    let mut missing_bytes = json.clone();
    missing_bytes["bytes"] = serde_json::json!([]);
    assert!(serde_json::from_value::<EncodedObject>(missing_bytes).is_err());
    let mut unknown = json.clone();
    unknown["typo"] = serde_json::json!(0);
    assert!(serde_json::from_value::<EncodedObject>(unknown).is_err());
    let mut duplicate_axes = json.clone();
    duplicate_axes["axes"] = serde_json::json!([json["axes"][0], json["axes"][0]]);
    assert!(serde_json::from_value::<EncodedObject>(duplicate_axes).is_err());
    let mut labels = Tensor::declare([Axis::with_labels(["x", "y"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap()])
    .unwrap();
    labels
        .with_initializer(input::native_values(vec![1_f32, 2.]))
        .unwrap();
    let labels = labels
        .materialize(&context)
        .unwrap()
        .encoded_object()
        .unwrap();
    let mut labels = serde_json::to_value(labels).unwrap();
    labels["axes"][0]["indices"] = serde_json::json!({"Labels":["x","x"]});
    assert!(serde_json::from_value::<EncodedObject>(labels).is_err());
    let boolean = EncodedObject::from_parts(
        input::ENCODED_OBJECT_SCHEMA_VERSION,
        SourceRepresentation::Boolean,
        [Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()],
        None,
        vec![2_u8],
    )
    .unwrap();
    assert_eq!(
        boolean
            .tensor_definition()
            .unwrap()
            .materialize(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}

/// Platform integer widths are source metadata; a changed width requires explicit conversion.
#[test]
fn pointer_width_sources_and_all_registered_representations_have_portable_explicit_encodings() {
    let context = ExecutionContext::cpu().unwrap();
    let different = if size_of::<isize>() == 8 { 4 } else { 8 };
    let bytes = if different == 4 {
        7_i32.to_le_bytes().to_vec()
    } else {
        7_i64.to_le_bytes().to_vec()
    };
    let source = EncodedObject::from_parts(
        input::ENCODED_OBJECT_SCHEMA_VERSION,
        SourceRepresentation::Isize { bytes: different },
        [],
        None,
        bytes,
    )
    .unwrap();
    assert_eq!(
        source.scalar_definition().err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        source
            .converted_scalar_definition::<i16>()
            .unwrap()
            .materialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        7
    );
    macro_rules! check {
        ($kind:ty,$value:expr) => {{
            let original = $value as $kind;
            let mut source = Scalar::declare().unwrap();
            source
                .with_initializer(input::native_value(original))
                .unwrap();
            let source = source.materialize(&context).unwrap();
            let raw: EncodedObject = serde_json::from_slice(
                &serde_json::to_vec(&source.encoded_object().unwrap()).unwrap(),
            )
            .unwrap();
            assert_eq!(
                raw.scalar_definition()
                    .unwrap()
                    .materialize(&context)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_value::<$kind>()
                    .unwrap(),
                original
            );
        }};
    }
    check!(i8, -1);
    check!(i16, -1);
    check!(i32, -1);
    check!(i64, -1);
    check!(i128, i128::MIN);
    check!(isize, -1);
    check!(u8, 1);
    check!(u16, 1);
    check!(u32, 1);
    check!(u64, u64::MAX);
    check!(u128, u128::MAX);
    check!(usize, usize::MAX);
    check!(f32, 1.25);
    check!(f64, 1.25);
    check!(bool, true);
    macro_rules! complex {
        ($component:ty) => {{
            type Native = staged_math::scalar::ComplexValue<$component>;
            let original = Native::new(-0., 1.25);
            let mut source = Scalar::declare().unwrap();
            source
                .with_initializer(input::native_value(original))
                .unwrap();
            let source = source.materialize(&context).unwrap();
            let raw: EncodedObject = serde_json::from_slice(
                &serde_json::to_vec(&source.encoded_object().unwrap()).unwrap(),
            )
            .unwrap();
            let value = raw
                .scalar_definition()
                .unwrap()
                .materialize(&context)
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<Native>()
                .unwrap();
            assert_eq!(value.im, original.im);
            assert_eq!(value.re.to_bits(), original.re.to_bits());
        }};
    }
    complex!(f32);
    complex!(f64);
}

/// Large mathematical index labels remain exact through JSON Value intermediates.
#[test]
fn full_width_integer_axis_origins_do_not_pass_through_json_numbers() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([Axis::with_integer_indices(i128::MAX..=i128::MAX)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    values
        .with_initializer(input::native_values(vec![1_f32]))
        .unwrap();
    let values = values.materialize(&context).unwrap();
    let encoded = values.encoded_object().unwrap();
    let value = serde_json::to_value(encoded).unwrap();
    assert_eq!(
        value["axes"][0]["indices"]["Integers"]["first"],
        i128::MAX.to_string()
    );
    let encoded: EncodedObject = serde_json::from_value(value).unwrap();
    assert_eq!(
        encoded
            .tensor_definition()
            .unwrap()
            .materialize(&context)
            .unwrap()
            .axes(),
        values.axes()
    );
}
