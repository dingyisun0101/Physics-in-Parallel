use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::{Complex, Real},
    scalar::{ComplexValue, native::ScalarValue},
};

#[test]
fn integer_conversion_matrix_checks_exact_fit_without_float_intermediates() {
    let largest = ScalarValue::try_from_native(u128::MAX).unwrap();
    assert_eq!(
        largest.try_clone_as::<u128>().unwrap().native_value(),
        u128::MAX
    );
    assert_eq!(
        largest.try_clone_as::<i128>().unwrap_err().kind(),
        ErrorKind::Overflow
    );
    macro_rules! signed { ($($representation:ty),*) => {$(
        let minimum = ScalarValue::try_from_native(<$representation>::MIN).unwrap();
        let maximum = ScalarValue::try_from_native(<$representation>::MAX).unwrap();
        assert_eq!(minimum.try_clone_as::<i128>().unwrap().native_value(), <$representation>::MIN as i128);
        assert_eq!(maximum.try_clone_as::<i128>().unwrap().native_value(), <$representation>::MAX as i128);
        assert!(minimum.try_clone_as::<u128>().is_err());
    )*}; }
    signed!(i8, i16, i32, i64, i128, isize);
    let failed = largest.try_into_representation::<u8>().unwrap_err();
    assert_eq!(failed.error().kind(), ErrorKind::Overflow);
    assert_eq!(failed.into_source().native_value(), u128::MAX);
}

#[test]
fn real_to_integer_requires_integrality_and_precise_exclusive_upper_bound() {
    assert_eq!(
        ScalarValue::try_from_native(127_f64)
            .unwrap()
            .try_clone_as::<i8>()
            .unwrap()
            .native_value(),
        127
    );
    for value in [-129.0_f64, 128.0] {
        assert_eq!(
            ScalarValue::try_from_native(value)
                .unwrap()
                .try_clone_as::<i8>()
                .unwrap_err()
                .kind(),
            ErrorKind::Overflow
        );
    }
    assert_eq!(
        ScalarValue::try_from_native(1.5_f64)
            .unwrap()
            .try_clone_as::<i64>()
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert!(
        ScalarValue::try_from_native(2_f64.powi(127))
            .unwrap()
            .try_clone_as::<i128>()
            .is_err()
    );
    assert_eq!(
        ScalarValue::try_from_native(-2_f64.powi(127))
            .unwrap()
            .try_clone_as::<i128>()
            .unwrap()
            .native_value(),
        i128::MIN
    );
    assert!(
        ScalarValue::try_from_native(2_f64.powi(128))
            .unwrap()
            .try_clone_as::<u128>()
            .is_err()
    );
    assert_eq!(
        ScalarValue::try_from_native(f32::MAX)
            .unwrap()
            .try_clone_as::<u128>()
            .unwrap()
            .native_value(),
        340282346638528859811704183484516925440_u128
    );
}

#[test]
fn floating_cast_rounding_underflow_and_overflow_are_explicit() {
    let midpoint_even_down = ScalarValue::try_from_native(1_f64 + 2_f64.powi(-24)).unwrap();
    assert_eq!(
        midpoint_even_down
            .try_clone_as::<f32>()
            .unwrap()
            .native_value(),
        1_f32
    );
    let midpoint_even_up = ScalarValue::try_from_native(1_f64 + 3_f64 * 2_f64.powi(-24)).unwrap();
    assert_eq!(
        midpoint_even_up
            .try_clone_as::<f32>()
            .unwrap()
            .native_value()
            .to_bits(),
        1_f32.to_bits() + 2
    );
    assert_eq!(
        ScalarValue::try_from_native(-f64::MIN_POSITIVE)
            .unwrap()
            .try_clone_as::<f32>()
            .unwrap()
            .native_value()
            .to_bits(),
        (-0_f32).to_bits()
    );
    assert_eq!(
        ScalarValue::try_from_native(f64::MAX)
            .unwrap()
            .try_clone_as::<f32>()
            .unwrap_err()
            .kind(),
        ErrorKind::Overflow
    );
    assert!(
        ScalarValue::try_from_native(u128::MAX)
            .unwrap()
            .try_clone_as::<f32>()
            .is_err()
    );
}

#[test]
fn complex_components_and_explicit_domain_operations_keep_mathematical_meaning() {
    let value = ScalarValue::try_from_native(ComplexValue::new(1_f32, 1_f32)).unwrap();
    assert_eq!(
        (&value)
            .write_result_to(NewObject)
            .scalar_multiplication(&value)
            .unwrap()
            .native_value(),
        ComplexValue::new(0_f32, 2_f32)
    );
    assert!(value.try_clone_as::<f32>().is_err());
    assert_eq!(
        value
            .try_clone_as::<ComplexValue<f64>>()
            .unwrap()
            .native_value(),
        ComplexValue::new(1_f64, 1_f64)
    );
    let count = ScalarValue::try_from_native(3_i8).unwrap();
    let denominator = ScalarValue::try_from_native(2_i8).unwrap();
    assert_eq!(
        (&count)
            .write_result_to(NewObject.codomain::<Real>())
            .scalar_division(&denominator)
            .unwrap()
            .native_value(),
        1.5_f32
    );
    let real = ScalarValue::try_from_native(0.5_f32).unwrap();
    assert_eq!(
        (&real)
            .write_result_to(NewObject.codomain::<Complex>())
            .scalar_addition(&value)
            .unwrap()
            .native_value(),
        ComplexValue::new(1.5_f32, 1_f32)
    );
}

#[test]
fn exact_conversion_and_explicit_rounding_are_different_requests() {
    let inexact = ScalarValue::try_from_native(16_777_217_u64).unwrap();
    assert_eq!(
        inexact.try_clone_as::<f32>().unwrap().native_value(),
        16_777_216_f32
    );
    assert_eq!(
        inexact.try_clone_exact_as::<f32>().unwrap_err().kind(),
        ErrorKind::Inexact
    );
    let exact = ScalarValue::try_from_native(16_777_216_u64).unwrap();
    assert_eq!(
        exact.try_clone_exact_as::<f32>().unwrap().native_value(),
        16_777_216_f32
    );
    let fractional = ScalarValue::try_from_native(-1.5_f64).unwrap();
    let lower = (&fractional).write_result_to(NewObject).floor().unwrap();
    assert_eq!(lower.try_clone_as::<i16>().unwrap().native_value(), -2);
    let toward_zero = (&fractional)
        .write_result_to(NewObject)
        .truncation()
        .unwrap();
    assert_eq!(
        toward_zero.try_clone_as::<i16>().unwrap().native_value(),
        -1
    );
    let tie = ScalarValue::try_from_native(2.5_f32).unwrap();
    assert_eq!(
        (&tie)
            .write_result_to(NewObject)
            .nearest_integer()
            .unwrap()
            .native_value(),
        2_f32
    );
    let numerator = ScalarValue::try_from_native(7_i8).unwrap();
    let denominator = ScalarValue::try_from_native(-3_i8).unwrap();
    assert_eq!(
        (&numerator)
            .write_result_to(NewObject)
            .floor_division(&denominator)
            .unwrap()
            .native_value(),
        -3
    );
    let flag = ScalarValue::try_from_native(true).unwrap();
    let complement = (&flag)
        .write_result_to(NewObject)
        .logical_negation()
        .unwrap();
    assert!(
        !(&flag)
            .write_result_to(NewObject)
            .logical_conjunction(&complement)
            .unwrap()
            .native_value()
    );
}
