use staged_math::{
    ErrorKind, NewObject, ThisObject, WriteResultTo,
    scalar::{
        ComplexValue, Ieee754Propagation, ScalarAbsoluteValue, ScalarArithmetic, ScalarSquareRoot,
        native::ScalarValue,
    },
};

#[test]
fn integer_unary_operations_cover_every_width_and_preserve_failed_destinations() {
    macro_rules! signed {($($kind:ty),*)=>{$(
        let value=ScalarValue::try_from_native(-7 as $kind).unwrap();
        assert_eq!((&value).write_result_to(NewObject).absolute_value().unwrap().native_value(),7 as $kind);
        assert_eq!((&value).write_result_to(NewObject).negation().unwrap().native_value(),7 as $kind);
        assert_eq!((&value).write_result_to(NewObject).conjugation().unwrap(),value);
        let minimum=ScalarValue::try_from_native(<$kind>::MIN).unwrap();
        let mut destination=ScalarValue::try_from_native(11 as $kind).unwrap();
        assert_eq!((&minimum).write_result_to(&mut destination).absolute_value().unwrap_err().kind(),ErrorKind::Overflow);
        assert_eq!(destination.native_value(),11 as $kind);
        let failure=minimum.write_result_to(NewObject).negation().unwrap_err();
        assert_eq!(failure.error().kind(),ErrorKind::Overflow);
        assert_eq!(failure.into_source().native_value(),<$kind>::MIN);
    )*};}
    signed!(i8, i16, i32, i64, i128, isize);
    macro_rules! unsigned {($($kind:ty),*)=>{$(
        let mut value=ScalarValue::try_from_native(<$kind>::MAX).unwrap();
        (&mut value).write_result_to(ThisObject).absolute_value().unwrap();
        assert_eq!(value.native_value(),<$kind>::MAX);
        assert_eq!((&mut value).write_result_to(ThisObject).negation().unwrap_err().kind(),ErrorKind::Overflow);
        assert_eq!(value.native_value(),<$kind>::MAX);
        let zero=ScalarValue::<$kind>::additive_identity();
        assert_eq!(zero.write_result_to(NewObject).negation().unwrap().native_value(),0);
        assert_eq!(ScalarValue::<$kind>::multiplicative_identity().native_value(),1);
    )*};}
    unsigned!(u8, u16, u32, u64, u128, usize);
}

#[test]
fn real_unary_operations_retain_precision_signed_zero_and_explicit_exception_policy() {
    macro_rules! real {($($kind:ty),*)=>{$(
        let mut square=ScalarValue::try_from_native(9 as $kind).unwrap();
        (&mut square).write_result_to(ThisObject).square_root().unwrap();
        assert_eq!(square.native_value(),3 as $kind);
        let negative_zero=ScalarValue::try_from_native(-0.0 as $kind).unwrap();
        assert!((&negative_zero).write_result_to(NewObject).square_root().unwrap().native_value().is_sign_negative());
        assert!(!(&negative_zero).write_result_to(NewObject).absolute_value().unwrap().native_value().is_sign_negative());
        assert!(!negative_zero.write_result_to(NewObject).negation().unwrap().native_value().is_sign_negative());
        let negative=ScalarValue::try_from_native(-1 as $kind).unwrap();
        let failure=negative.write_result_to(NewObject).square_root().unwrap_err();
        assert_eq!(failure.error().kind(),ErrorKind::Domain);
        assert_eq!(failure.into_source().native_value(),-1 as $kind);
        assert_eq!(<$kind as ScalarArithmetic>::negation(<$kind>::NAN).unwrap_err().kind(),ErrorKind::NonFinite);
        assert_eq!(<$kind as ScalarAbsoluteValue>::absolute_value(<$kind>::INFINITY).unwrap_err().kind(),ErrorKind::NonFinite);
        assert_eq!(<$kind as ScalarSquareRoot>::square_root(<$kind>::INFINITY).unwrap_err().kind(),ErrorKind::NonFinite);
        let exceptional=ScalarValue::try_from_native_with_policy(-1 as $kind,Ieee754Propagation).unwrap();
        assert!(exceptional.write_result_to(NewObject).square_root().unwrap().native_value().is_nan());
        let infinite=ScalarValue::try_from_native_with_policy(<$kind>::NEG_INFINITY,Ieee754Propagation).unwrap();
        assert_eq!(infinite.write_result_to(NewObject).absolute_value().unwrap().native_value(),<$kind>::INFINITY);
    )*};}
    real!(f32, f64);
}

#[test]
fn complex_principal_square_root_handles_branch_cuts_and_extreme_scales() {
    macro_rules! complex {($($component:ty),*)=>{$(
        let value=ScalarValue::try_from_native(ComplexValue::new(3 as $component,4 as $component)).unwrap();
        assert_eq!((&value).write_result_to(NewObject).square_root().unwrap().native_value(),ComplexValue::new(2 as $component,1 as $component));
        assert_eq!(value.write_result_to(NewObject).conjugation().unwrap().native_value(),ComplexValue::new(3 as $component,-4 as $component));
        for imaginary in [0.0 as $component,-0.0 as $component] {
            let value=ScalarValue::try_from_native(ComplexValue::new(-4 as $component,imaginary)).unwrap();
            let root=value.write_result_to(NewObject).square_root().unwrap().native_value();
            assert_eq!(root.re,0.0);
            assert_eq!(root.im.abs(),2.0);
            assert_eq!(root.im.is_sign_negative(),imaginary.is_sign_negative());
        }
        // Scale before reconstructing: directly squaring a maximum-size result
        // can overflow even when the mathematically reconstructed input is finite.
        for scale in [<$component>::MAX,<$component>::MIN_POSITIVE,<$component>::from_bits(1)] {
            for sign in [-1.0 as $component,1.0 as $component] {
                let value=ScalarValue::try_from_native(ComplexValue::new(sign*scale,scale)).unwrap();
                let root=value.write_result_to(NewObject).square_root().unwrap().native_value();
                assert!(root.re.is_finite() && root.im.is_finite());
                let real=root.re/scale.sqrt();let imaginary=root.im/scale.sqrt();
                let tolerance=16.0*<$component>::EPSILON;
                assert!((real*real-imaginary*imaginary-sign).abs()<tolerance);
                assert!((2.0*real*imaginary-1.0).abs()<tolerance);
            }
        }
    )*};}
    complex!(f32, f64);
}

#[test]
fn explicit_native_codomain_operations_keep_the_component_precision() {
    use staged_math::domain::{Complex, Real};
    macro_rules! integers {($($kind:ty),*)=>{$(
        let value=ScalarValue::try_from_native(9 as $kind).unwrap();
        assert_eq!((&value).write_result_to(NewObject.codomain::<Real>()).square_root().unwrap().native_value(),3_f32);
        assert_eq!((&value).write_result_to(NewObject.codomain::<Real>()).squared_magnitude().unwrap().native_value(),81_f32);
        assert_eq!(value.write_result_to(NewObject.codomain::<Complex>()).domain_embedding().unwrap().native_value(),ComplexValue::new(9_f32,0.0));
    )*};}
    integers!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    let negative = ScalarValue::try_from_native(-4_i8).unwrap();
    assert_eq!(
        negative
            .write_result_to(NewObject.codomain::<Complex>())
            .square_root()
            .unwrap()
            .native_value(),
        ComplexValue::new(0_f32, 2.0)
    );
    let real = ScalarValue::try_from_native(9_f64).unwrap();
    assert_eq!(
        real.write_result_to(NewObject.codomain::<Complex>())
            .square_root()
            .unwrap()
            .native_value(),
        ComplexValue::new(3_f64, 0.0)
    );
    let value = ScalarValue::try_from_native(ComplexValue::new(3_f64, 4.0)).unwrap();
    assert_eq!(
        (&value)
            .write_result_to(NewObject.codomain::<Real>())
            .absolute_value()
            .unwrap()
            .native_value(),
        5_f64
    );
    assert_eq!(
        value
            .write_result_to(NewObject.codomain::<Real>())
            .squared_magnitude()
            .unwrap()
            .native_value(),
        25_f64
    );
    let largest = ScalarValue::try_from_native(ComplexValue::new(f32::MAX, f32::MAX)).unwrap();
    let failure = largest
        .write_result_to(NewObject.codomain::<Real>())
        .absolute_value()
        .unwrap_err();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    assert_eq!(failure.into_source(), largest);
}

#[test]
fn unchanged_domain_squared_magnitude_checks_every_ordered_native_width() {
    macro_rules! check {($($kind:ty),*)=>{$(
        let mut value=ScalarValue::try_from_native(3 as $kind).unwrap();
        let mut supplied=ScalarValue::try_from_native(0 as $kind).unwrap();
        (&value).write_result_to(&mut supplied).squared_magnitude().unwrap();
        assert_eq!(supplied.native_value(),9 as $kind);
        (&mut value).write_result_to(ThisObject).squared_magnitude().unwrap();
        assert_eq!(value.native_value(),9 as $kind);
        assert_eq!(value.write_result_to(NewObject).squared_magnitude().unwrap().native_value(),81 as $kind);
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    let maximum = ScalarValue::try_from_native(255_u8).unwrap();
    let failure = maximum
        .write_result_to(NewObject)
        .squared_magnitude()
        .unwrap_err();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    assert_eq!(failure.into_source().native_value(), 255);
}

#[test]
fn native_real_metric_destinations_select_integer_field_width_without_an_intermediate() {
    use staged_math::{WriteResultTo, scalar::native::ScalarValue};
    let source = ScalarValue::try_from_native(u128::MAX).unwrap();
    let mut double = ScalarValue::try_from_native(0_f64).unwrap();
    (&source)
        .write_result_to(&mut double)
        .absolute_value()
        .unwrap();
    assert_eq!(double.native_value(), u128::MAX as f64);
    let mut single = ScalarValue::try_from_native(7_f32).unwrap();
    assert!(
        (&source)
            .write_result_to(&mut single)
            .absolute_value()
            .is_err()
    );
    assert_eq!(single.native_value(), 7_f32);
    let complex =
        ScalarValue::try_from_native(staged_math::scalar::ComplexValue::new(3_f64, 4.)).unwrap();
    (&complex)
        .write_result_to(&mut double)
        .absolute_value()
        .unwrap();
    assert_eq!(double.native_value(), 5.);
    (&complex)
        .write_result_to(&mut double)
        .squared_magnitude()
        .unwrap();
    assert_eq!(double.native_value(), 25.);
}
