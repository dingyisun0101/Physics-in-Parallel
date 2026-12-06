use staged_math::{
    ErrorKind, NewObject, ThisObject, WriteResultTo,
    scalar::{
        ComplexValue, Ieee754Propagation, IntegerArithmetic, ScalarArithmetic, ScalarDivision,
        native::ScalarValue,
    },
};

#[test]
fn all_eight_bit_pairs_agree_with_wider_integer_arithmetic_and_quotient_laws() {
    macro_rules! exhaustive {
        ($kind:ty) => {
            for left in <$kind>::MIN..=<$kind>::MAX {
                for right in <$kind>::MIN..=<$kind>::MAX {
                    let a = i32::from(left);
                    let b = i32::from(right);
                    for (actual, expected) in [
                        (left.addition(right), a + b),
                        (left.subtraction(right), a - b),
                        (left.multiplication(right), a * b),
                    ] {
                        match <$kind>::try_from(expected) {
                            Ok(value) => assert_eq!(actual.unwrap(), value),
                            Err(_) => assert_eq!(actual.unwrap_err().kind(), ErrorKind::Overflow),
                        }
                    }
                    if b == 0 {
                        for result in [
                            left.floor_division(right),
                            left.euclidean_division(right),
                            left.euclidean_remainder(right),
                        ] {
                            assert_eq!(result.unwrap_err().kind(), ErrorKind::Domain);
                        }
                        continue;
                    }
                    let remainder = a.rem_euclid(b);
                    let quotient = (a - remainder) / b;
                    let floor = a.div_euclid(b) - i32::from(b < 0 && remainder != 0);
                    for (actual, expected) in [
                        (left.floor_division(right), floor),
                        (left.euclidean_division(right), quotient),
                    ] {
                        match <$kind>::try_from(expected) {
                            Ok(value) => assert_eq!(actual.unwrap(), value),
                            Err(_) => assert_eq!(actual.unwrap_err().kind(), ErrorKind::Overflow),
                        }
                    }
                    // MIN % -1 is explicitly rejected together with its overflowing quotient.
                    match left.euclidean_remainder(right) {
                        Ok(actual) => {
                            assert_eq!(i32::from(actual), remainder);
                            assert_eq!(a, b * quotient + i32::from(actual));
                            assert!(0 <= i32::from(actual) && i32::from(actual) < b.abs());
                        }
                        Err(error) => {
                            assert!(<$kind>::try_from(quotient).is_err());
                            assert_eq!(error.kind(), ErrorKind::Overflow);
                        }
                    }
                }
            }
        };
    }
    exhaustive!(i8);
    exhaustive!(u8);
}

#[test]
fn every_integer_width_rejects_boundary_overflow_without_changing_destinations() {
    macro_rules! widths { ($($kind:ty),*) => {$(
        let maximum = ScalarValue::try_from_native(<$kind>::MAX).unwrap();
        let one = ScalarValue::try_from_native(1 as $kind).unwrap();
        let two = ScalarValue::try_from_native(2 as $kind).unwrap();
        let minimum = ScalarValue::try_from_native(<$kind>::MIN).unwrap();
        let mut destination = one;
        for error in [
            (&maximum).write_result_to(&mut destination).scalar_addition(&one).unwrap_err(),
            (&maximum).write_result_to(&mut destination).scalar_multiplication(&two).unwrap_err(),
            (&minimum).write_result_to(&mut destination).scalar_subtraction(&one).unwrap_err(),
        ] { assert_eq!(error.kind(), ErrorKind::Overflow); }
        assert_eq!(destination, one);
        let mut original = maximum;
        assert!((&mut original).write_result_to(ThisObject).scalar_addition(&one).is_err());
        assert_eq!(original, maximum);
    )*}; }
    widths!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
}

#[test]
fn real_primitives_reject_invalid_inputs_and_match_native_finite_arithmetic() {
    macro_rules! real { ($($kind:ty),*) => {$(
        let values: &[$kind] = &[
            -<$kind>::MAX, -1.0, -0.0, 0.0, 1.0, <$kind>::MAX,
            <$kind>::MIN_POSITIVE, <$kind>::from_bits(1),
            <$kind>::MIN_POSITIVE.next_down(), <$kind>::MAX.next_down(),
        ];
        for &left in values {
            for &right in values {
                for (actual, expected) in [
                    (left.addition(right), left + right),
                    (left.subtraction(right), left - right),
                    (left.multiplication(right), left * right),
                ] {
                    if expected.is_finite() { assert_eq!(actual.unwrap().to_bits(), expected.to_bits()); }
                    else { assert_eq!(actual.unwrap_err().kind(), ErrorKind::Overflow); }
                }
                if right == 0.0 { assert_eq!(left.division(right).unwrap_err().kind(), ErrorKind::Domain); }
                else {
                    let expected = left / right;
                    if expected.is_finite() { assert_eq!(left.division(right).unwrap().to_bits(), expected.to_bits()); }
                    else { assert_eq!(left.division(right).unwrap_err().kind(), ErrorKind::Overflow); }
                }
            }
        }
        for invalid in [<$kind>::NAN, <$kind>::INFINITY, <$kind>::NEG_INFINITY] {
            for result in [invalid.addition(1.0), (1.0 as $kind).addition(invalid),
                invalid.subtraction(1.0), (1.0 as $kind).subtraction(invalid),
                invalid.multiplication(1.0), (1.0 as $kind).multiplication(invalid),
                invalid.division(1.0), (1.0 as $kind).division(invalid)] {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::NonFinite);
            }
        }
    )*}; }
    real!(f32, f64);
}

#[test]
fn rounding_and_boolean_operations_follow_their_complete_small_domains() {
    use staged_math::scalar::{BooleanLogic, RealRounding};
    macro_rules! rounding { ($($kind:ty),*) => {$(
        for (source, floor, ceiling, truncation, nearest) in [
            (-2.5, -3.0, -2.0, -2.0, -2.0), (-1.5, -2.0, -1.0, -1.0, -2.0),
            (1.5, 1.0, 2.0, 1.0, 2.0), (2.5, 2.0, 3.0, 2.0, 2.0),
        ] {
            let source = ScalarValue::try_from_native(source as $kind).unwrap();
            assert_eq!((&source).write_result_to(NewObject).floor().unwrap().native_value(), floor as $kind);
            assert_eq!((&source).write_result_to(NewObject).ceiling().unwrap().native_value(), ceiling as $kind);
            assert_eq!((&source).write_result_to(NewObject).truncation().unwrap().native_value(), truncation as $kind);
            assert_eq!((&source).write_result_to(NewObject).nearest_integer().unwrap().native_value(), nearest as $kind);
        }
        let zero = ScalarValue::try_from_native(-0.0 as $kind).unwrap();
        for rounded in [(&zero).write_result_to(NewObject).floor(), (&zero).write_result_to(NewObject).ceiling(), (&zero).write_result_to(NewObject).truncation(), (&zero).write_result_to(NewObject).nearest_integer()] {
            assert_eq!(rounded.unwrap().native_value().to_bits(), (-0.0 as $kind).to_bits());
        }
        for invalid in [<$kind>::INFINITY, <$kind>::NEG_INFINITY, <$kind>::NAN] {
            for rounded in [RealRounding::floor(invalid), invalid.ceiling(), invalid.truncation(), invalid.nearest_integer()] {
                assert_eq!(rounded.unwrap_err().kind(), ErrorKind::NonFinite);
            }
            let ieee = ScalarValue::try_from_native_with_policy(invalid, Ieee754Propagation).unwrap();
            let rounded = (&ieee).write_result_to(NewObject).floor().unwrap().native_value();
            assert!(rounded == invalid || (rounded.is_nan() && invalid.is_nan()));
        }
    )*}; }
    rounding!(f32, f64);
    for left in [false, true] {
        assert_eq!(left.negation().unwrap(), !left);
        for right in [false, true] {
            assert_eq!(left.conjunction(right).unwrap(), left && right);
            assert_eq!(left.disjunction(right).unwrap(), left || right);
        }
    }
}

#[test]
fn complex_division_matches_exact_dyadic_answers_or_reports_unsafe_intermediates() {
    macro_rules! complex { ($($kind:ty),*) => {$(
        for real in -8..=8 {
            for imaginary in -8..=8 {
                let left = ComplexValue::new(real as $kind, imaginary as $kind);
                for (c, d) in [(1,0),(0,1),(1,1),(1,-1),(2,0),(0,2)] {
                    let divisor = ComplexValue::new(c as $kind, d as $kind);
                    let denominator = (c*c + d*d) as $kind;
                    let expected = ComplexValue::new((real*c + imaginary*d) as $kind / denominator, (imaginary*c - real*d) as $kind / denominator);
                    assert_eq!(left.division(divisor).unwrap(), expected);
                }
            }
        }
        let one = ComplexValue::new(1.0 as $kind, 0.0);
        let huge = ComplexValue::new(<$kind>::MAX, <$kind>::MAX);
        let error = one.division(huge).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Overflow);
        assert!(error.to_string().contains("denominator real square overflow"));
        assert!(error.to_string().contains(stringify!($kind)));
        let tiny = ComplexValue::new(<$kind>::MIN_POSITIVE, 0.0);
        let error = one.division(tiny).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Inexact);
        assert!(error.to_string().contains("underflow"));
        // An underflowed numerator product can otherwise become a false zero
        // even when the quotient should be normal.
        let small_numerator = ComplexValue::new(<$kind>::MIN_POSITIVE, 0.0);
        let small_denominator = ComplexValue::new(<$kind>::EPSILON, 0.0);
        assert_eq!(small_numerator.division(small_denominator).unwrap_err().kind(), ErrorKind::Inexact);
        let bad = ComplexValue::new(<$kind>::INFINITY, 0.0);
        for error in [one.addition(bad).unwrap_err(), one.subtraction(bad).unwrap_err(), one.multiplication(bad).unwrap_err(), one.division(bad).unwrap_err()] {
            assert_eq!(error.kind(), ErrorKind::NonFinite);
        }
        let original = ScalarValue::try_from_native(one).unwrap();
        let divisor = ScalarValue::try_from_native(huge).unwrap();
        let mut destination = original;
        assert!((&original).write_result_to(&mut destination).scalar_division(&divisor).is_err());
        assert_eq!(destination, original);
        let mut inplace = original;
        assert!((&mut inplace).write_result_to(ThisObject).scalar_division(&divisor).is_err());
        assert_eq!(inplace, original);
        let ieee = ScalarValue::try_from_native_with_policy(one, Ieee754Propagation).unwrap();
        let ieee_huge = ScalarValue::try_from_native_with_policy(huge, Ieee754Propagation).unwrap();
        assert!((&ieee).write_result_to(NewObject).scalar_division(&ieee_huge).is_err());
        assert_eq!(one.division(ComplexValue::new(0.0, -0.0)).unwrap_err().kind(), ErrorKind::Domain);
    )*}; }
    complex!(f32, f64);
}
