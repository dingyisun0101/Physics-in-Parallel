use staged_math::{
    ErrorKind, NewObject, ThisObject, WriteResultTo,
    scalar::{ScalarArithmetic, native::ScalarValue},
};

/// One generic algorithm has the same meaning at every supported numeric width.
fn square_sum<R: ScalarArithmetic>(left: R, right: R) -> R {
    let left = ScalarValue::try_from_native(left).unwrap();
    let right = ScalarValue::try_from_native(right).unwrap();
    let sum = (&left)
        .write_result_to(NewObject)
        .scalar_addition(&right)
        .unwrap();
    (&sum)
        .write_result_to(NewObject)
        .scalar_multiplication(&sum)
        .unwrap()
        .native_value()
}

#[test]
fn one_native_algorithm_across_all_primitive_widths() {
    macro_rules! check { ($($representation:ty),*) => {$(
        assert_eq!(square_sum(2 as $representation, 3 as $representation), 25 as $representation);
        assert_eq!(std::mem::size_of::<ScalarValue<$representation>>(), std::mem::size_of::<$representation>());
    )*}; }
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    use staged_math::scalar::ComplexValue;
    assert_eq!(
        square_sum(
            ComplexValue::new(1_f32, 1_f32),
            ComplexValue::new(1_f32, -1_f32)
        ),
        ComplexValue::new(4_f32, 0_f32)
    );
    assert_eq!(
        square_sum(
            ComplexValue::new(1_f64, 1_f64),
            ComplexValue::new(1_f64, -1_f64)
        ),
        ComplexValue::new(4_f64, 0_f64)
    );
}

#[test]
fn destination_modes_and_integer_errors_preserve_values() {
    let left = ScalarValue::try_from_native(120_i8).unwrap();
    let right = ScalarValue::try_from_native(8_i8).unwrap();
    let mut destination = ScalarValue::try_from_native(-17_i8).unwrap();
    assert_eq!(
        (&left)
            .write_result_to(&mut destination)
            .scalar_addition(&right)
            .unwrap_err()
            .kind(),
        ErrorKind::Overflow
    );
    assert_eq!(destination.native_value(), -17);
    let mut state = ScalarValue::try_from_native(127_i8).unwrap();
    assert_eq!(
        (&mut state)
            .write_result_to(ThisObject)
            .scalar_addition(&right)
            .unwrap_err()
            .kind(),
        ErrorKind::Overflow
    );
    assert_eq!(state.native_value(), 127);
    (&mut state)
        .write_result_to(ThisObject)
        .scalar_subtraction(&right)
        .unwrap();
    assert_eq!(state.native_value(), 119);
}

#[test]
fn real_boundaries_signed_zero_and_domain_failures() {
    assert_eq!(
        ScalarValue::try_from_native(f32::NAN).unwrap_err().kind(),
        ErrorKind::NonFinite
    );
    let maximum = ScalarValue::try_from_native(f32::MAX).unwrap();
    let twice = ScalarValue::try_from_native(2_f32).unwrap();
    assert_eq!(
        (&maximum)
            .write_result_to(NewObject)
            .scalar_multiplication(&twice)
            .unwrap_err()
            .kind(),
        ErrorKind::Overflow
    );
    let zero = ScalarValue::try_from_native(-0.0_f64).unwrap();
    assert_eq!(zero.native_value().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(
        (&zero)
            .write_result_to(NewObject)
            .scalar_division(&zero)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    let numerator = ScalarValue::try_from_native(-7_i16).unwrap();
    let denominator = ScalarValue::try_from_native(3_i16).unwrap();
    assert_eq!(
        (&numerator)
            .write_result_to(NewObject)
            .euclidean_division(&denominator)
            .unwrap()
            .native_value(),
        -3
    );
    assert_eq!(
        (&numerator)
            .write_result_to(NewObject)
            .euclidean_remainder(&denominator)
            .unwrap()
            .native_value(),
        2
    );
}
