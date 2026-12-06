use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    scalar::{Ieee754Propagation, native::ScalarValue},
};

#[test]
fn explicit_ieee_propagation_has_no_stored_mode_and_does_not_relax_integer_overflow() {
    let one = ScalarValue::try_from_native_with_policy(1_f32, Ieee754Propagation).unwrap();
    let zero = ScalarValue::try_from_native_with_policy(0_f32, Ieee754Propagation).unwrap();
    let infinity = (&one)
        .write_result_to(NewObject)
        .scalar_division(&zero)
        .unwrap();
    assert_eq!(infinity.native_value(), f32::INFINITY);
    let nan = (&zero)
        .write_result_to(NewObject)
        .scalar_division(&zero)
        .unwrap();
    assert!(nan.native_value().is_nan());
    assert_eq!(std::mem::size_of_val(&infinity), std::mem::size_of::<f32>());
    let maximum = ScalarValue::try_from_native_with_policy(127_i8, Ieee754Propagation).unwrap();
    assert_eq!(
        (&maximum)
            .write_result_to(NewObject)
            .scalar_addition(&maximum)
            .unwrap_err()
            .kind(),
        ErrorKind::Overflow
    );
}
