//! Actual-device checks for registered domains, Fourier contracts and native bits.
use super::elementwise_tests::device;
use crate::{
    domain::Axis,
    input,
    object::{BinaryArithmetic, UnaryArithmetic},
    scalar::ComplexValue,
};
use staged_compute::{ExecutionContext, ExecutionMode};
use std::sync::Arc;
fn axis(n: usize) -> Axis {
    Axis::with_length(n).unwrap()
}
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn integer_and_boolean_operations_keep_native_widths() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! signed {($($r:ty),*)=>{$({
        let values:Vec<$r>=vec![-7,-1,0,1,7];let axes=Arc::from([axis(values.len())]);
        let source=input::fixed_width_values(values.clone()).into_definition(Arc::clone(&axes)).unwrap();let right=input::fixed_width_values(vec![3 as $r;values.len()]).into_definition(axes).unwrap();
        for operation in [BinaryArithmetic::Addition,BinaryArithmetic::Subtraction,BinaryArithmetic::Multiplication,BinaryArithmetic::FloorDivision,BinaryArithmetic::EuclideanDivision,BinaryArithmetic::EuclideanRemainder] {
            let state=device(source.binary(&right,operation,false).unwrap(),&context).unwrap();let observed=state.observe().unwrap();
            for (&actual,&value) in observed.values.native_values::<$r>().unwrap().iter().zip(&values) {let expected=match operation {BinaryArithmetic::Addition=>value+3,BinaryArithmetic::Subtraction=>value-3,BinaryArithmetic::Multiplication=>value*3,BinaryArithmetic::EuclideanDivision=>value.div_euclid(3),BinaryArithmetic::EuclideanRemainder=>value.rem_euclid(3),_=>{let q=value/3;let r=value%3;q-if r<0 {1}else{0}}};assert_eq!(actual,expected,"{operation:?}");}
        }
    })*};}
    signed!(i8, i16, i32, i64, isize);
    macro_rules! unsigned {($($r:ty),*)=>{$({
        let values:Vec<$r>=vec![3,4,5,6];let axes=Arc::from([axis(4)]);let source=input::fixed_width_values(values.clone()).into_definition(Arc::clone(&axes)).unwrap();let right=input::fixed_width_values(vec![2 as $r;4]).into_definition(axes).unwrap();
        for operation in [BinaryArithmetic::Addition,BinaryArithmetic::Subtraction,BinaryArithmetic::Multiplication,BinaryArithmetic::EuclideanDivision,BinaryArithmetic::EuclideanRemainder] {let state=device(source.binary(&right,operation,false).unwrap(),&context).unwrap();let observed=state.observe().unwrap();for (&actual,&value) in observed.values.native_values::<$r>().unwrap().iter().zip(&values) {assert_eq!(actual,match operation {BinaryArithmetic::Addition=>value+2,BinaryArithmetic::Subtraction=>value-2,BinaryArithmetic::Multiplication=>value*2,BinaryArithmetic::EuclideanDivision=>value/2,_=>value%2});}}
    })*};}
    unsigned!(u8, u16, u32, u64, usize);
    let values = input::fixed_width_values(vec![false, true])
        .into_definition(Arc::from([axis(2)]))
        .unwrap();
    let state = device(
        values.unary(UnaryArithmetic::LogicalNegation).unwrap(),
        &context,
    )
    .unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<bool>()
            .unwrap(),
        &[true, false]
    );
    drop(state);
    let left = input::fixed_width_values(vec![false, false, true, true])
        .into_definition(Arc::from([axis(4)]))
        .unwrap();
    let right = input::fixed_width_values(vec![false, true, false, true])
        .into_definition(Arc::from([axis(4)]))
        .unwrap();
    for (operation, expected) in [
        (BinaryArithmetic::Conjunction, [false, false, false, true]),
        (BinaryArithmetic::Disjunction, [false, true, true, true]),
    ] {
        let state = device(left.binary(&right, operation, false).unwrap(), &context).unwrap();
        assert_eq!(
            state
                .observe()
                .unwrap()
                .values
                .native_values::<bool>()
                .unwrap(),
            &expected
        );
    }
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn complex_arithmetic_and_conjugation_keep_component_precision() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let values = vec![
                ComplexValue::new(1 as $r, 2 as $r),
                ComplexValue::new(-3 as $r, -0.0 as $r),
                ComplexValue::new(0 as $r, 1 as $r),
            ];
            let axes = Arc::from([axis(3)]);
            let source = input::fixed_width_values(values.clone())
                .into_definition(Arc::clone(&axes))
                .unwrap();
            let right = input::fixed_width_values(vec![ComplexValue::new(2 as $r, 1 as $r); 3])
                .into_definition(axes)
                .unwrap();
            for operation in [
                BinaryArithmetic::Addition,
                BinaryArithmetic::Subtraction,
                BinaryArithmetic::Multiplication,
                BinaryArithmetic::Division,
            ] {
                let state =
                    device(source.binary(&right, operation, false).unwrap(), &context).unwrap();
                let observed = state.observe().unwrap();
                for (&actual, &a) in observed
                    .values
                    .native_values::<ComplexValue<$r>>()
                    .unwrap()
                    .iter()
                    .zip(&values)
                {
                    let b = ComplexValue::new(2 as $r, 1 as $r);
                    let expected = match operation {
                        BinaryArithmetic::Addition => a + b,
                        BinaryArithmetic::Subtraction => a - b,
                        BinaryArithmetic::Multiplication => a * b,
                        _ => a / b,
                    };
                    assert_eq!(actual, expected, "{operation:?}");
                }
            }
            let state = device(
                source.unary(UnaryArithmetic::Conjugation).unwrap(),
                &context,
            )
            .unwrap();
            let observed = state.observe().unwrap();
            for (&a, &b) in observed
                .values
                .native_values::<ComplexValue<$r>>()
                .unwrap()
                .iter()
                .zip(&values)
            {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), (-b.im).to_bits());
            }
            drop(observed);
            drop(state);
            for operation in [UnaryArithmetic::Negation, UnaryArithmetic::SquareRoot] {
                let state = device(source.unary(operation).unwrap(), &context).unwrap();
                let observed = state.observe().unwrap();
                for (&actual, &value) in observed
                    .values
                    .native_values::<ComplexValue<$r>>()
                    .unwrap()
                    .iter()
                    .zip(&values)
                {
                    let expected = if matches!(operation, UnaryArithmetic::Negation) {
                        -value
                    } else {
                        value.sqrt()
                    };
                    let tolerance = 128 as $r * <$r>::EPSILON;
                    assert!(
                        (actual.re - expected.re).abs()
                            <= tolerance * (1 as $r + expected.re.abs())
                            && (actual.im - expected.im).abs()
                                <= tolerance * (1 as $r + expected.im.abs()),
                        "{operation:?}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn integer_edges_and_lifetime_constraints_fail_before_publication() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! signed {($($r:ty),*)=>{$({
        for (a,b,operation) in [(<$r>::MAX,1 as $r,BinaryArithmetic::Addition),(<$r>::MIN,-1 as $r,BinaryArithmetic::EuclideanDivision),(<$r>::MAX,2 as $r,BinaryArithmetic::Multiplication)] {
            let left=input::fixed_width_values(vec![a]).into_definition(Arc::from([])).unwrap();let right=input::fixed_width_values(vec![b]).into_definition(Arc::from([])).unwrap();let error=device(left.binary(&right,operation,false).unwrap(),&context).err().unwrap();assert!(error.to_string().contains("exceeds"),"{error}");
        }
        let source=input::fixed_width_values(vec![<$r>::MIN]).into_definition(Arc::from([])).unwrap();assert!(device(source.unary(UnaryArithmetic::Negation).unwrap(),&context).is_err());
    })*};}
    signed!(i8, i16, i32, i64, isize);
    macro_rules! unsigned {($($r:ty),*)=>{$({
        for (a,b,operation) in [(<$r>::MAX,1 as $r,BinaryArithmetic::Addition),(0 as $r,1 as $r,BinaryArithmetic::Subtraction),(<$r>::MAX,2 as $r,BinaryArithmetic::Multiplication)] {
            let left=input::fixed_width_values(vec![a]).into_definition(Arc::from([])).unwrap();let right=input::fixed_width_values(vec![b]).into_definition(Arc::from([])).unwrap();assert!(device(left.binary(&right,operation,false).unwrap(),&context).is_err());
        }
    })*};}
    unsigned!(u8, u16, u32, u64, usize);
    let source = input::fixed_width_values(vec![-2i16, -1, 0])
        .into_definition(Arc::from([axis(3)]))
        .unwrap();
    let bounds = crate::scalar::IntegerBounds::inclusive(0i16..=2).unwrap();
    let valid = source
        .unary(UnaryArithmetic::Negation)
        .unwrap()
        .with_integer_bounds(bounds)
        .unwrap();
    let before = context.report().transfers.download_bytes;
    let state = device(valid, &context).unwrap();
    assert_eq!(
        context.report().transfers.download_bytes - before,
        8,
        "only arithmetic and lifetime status words may be observed"
    );
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<i16>()
            .unwrap(),
        &[2, 1, 0]
    );
    drop(state);
    let invalid = source
        .unary(UnaryArithmetic::Conjugation)
        .unwrap()
        .with_integer_bounds(bounds)
        .unwrap();
    let error = device(invalid, &context).err().unwrap();
    assert!(error.to_string().contains("lifetime bounds"), "{error}");
    assert!(error.to_string().contains("argument 1=1"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
}
