//! Native scalar operation coverage; fixed homogeneous representations, no execution context.
use staged_math::{
    NewObject, WriteResultTo,
    scalar::{
        ComplexValue, ScalarArithmetic, ScalarDivision, ScalarSquareRoot, native::ScalarValue,
    },
};
use std::hint::black_box;
#[path = "support/measurement.rs"]
mod measurement;
use measurement::native_pair;
macro_rules! binary {
    ($kind:ty,$name:ident,$raw:expr) => {{
        let left = ScalarValue::try_from_native(6 as $kind).unwrap();
        let right = ScalarValue::try_from_native(2 as $kind).unwrap();
        let reference = $raw;
        assert_eq!(
            (&left)
                .write_result_to(NewObject)
                .$name(&right)
                .unwrap()
                .native_value(),
            reference(6 as $kind, 2 as $kind)
        );
        native_pair(
            stringify!($name),
            stringify!($kind),
            || {
                black_box(
                    black_box(&left)
                        .write_result_to(NewObject)
                        .$name(black_box(&right))
                        .unwrap(),
                );
            },
            || {
                black_box(reference(black_box(6 as $kind), black_box(2 as $kind)));
            },
        );
    }};
}
macro_rules! unary {
    ($kind:ty,$name:ident,$raw:expr) => {{
        let value = ScalarValue::try_from_native(6 as $kind).unwrap();
        let reference = $raw;
        assert_eq!(
            (&value)
                .write_result_to(NewObject)
                .$name()
                .unwrap()
                .native_value(),
            reference(6 as $kind)
        );
        native_pair(
            stringify!($name),
            stringify!($kind),
            || {
                black_box(
                    black_box(&value)
                        .write_result_to(NewObject)
                        .$name()
                        .unwrap(),
                );
            },
            || {
                black_box(reference(black_box(6 as $kind)));
            },
        );
    }};
}
macro_rules! integer {
    ($kind:ty) => {{
        binary!($kind, scalar_addition, |left: $kind, right: $kind| left
            .checked_add(right)
            .unwrap());
        binary!($kind, scalar_subtraction, |left: $kind, right: $kind| left
            .checked_sub(right)
            .unwrap());
        binary!($kind, scalar_multiplication, |left: $kind, right: $kind| {
            left.checked_mul(right).unwrap()
        });
        binary!($kind, floor_division, |left: $kind, right: $kind| {
            let quotient = left.checked_div(right).unwrap();
            let remainder = left.checked_rem(right).unwrap();
            // Signed floor division rounds toward negative infinity; unsigned
            // inputs make the sign predicate a compile-time false condition.
            #[allow(unused_comparisons)]
            if remainder != 0 && ((remainder < 0) != (right < 0)) {
                quotient.checked_sub(1).unwrap()
            } else {
                quotient
            }
        });
        binary!($kind, euclidean_division, |left: $kind, right: $kind| left
            .checked_div_euclid(right)
            .unwrap());
        binary!($kind, euclidean_remainder, |left: $kind, right: $kind| left
            .checked_rem_euclid(right)
            .unwrap());
        unary!($kind, conjugation, |value: $kind| value);
        unary!($kind, squared_magnitude, |value: $kind| value
            .checked_mul(value)
            .unwrap());
    }};
}
macro_rules! floating {
    ($kind:ty) => {{
        binary!($kind, scalar_addition, |left: $kind, right: $kind| {
            let result = left + right;
            assert!(result.is_finite());
            result
        });
        binary!($kind, scalar_subtraction, |left: $kind, right: $kind| {
            let result = left - right;
            assert!(result.is_finite());
            result
        });
        binary!($kind, scalar_multiplication, |left: $kind, right: $kind| {
            let result = left * right;
            assert!(result.is_finite());
            result
        });
        binary!($kind, scalar_division, |left: $kind, right: $kind| {
            assert!(right != 0.);
            let result = left / right;
            assert!(result.is_finite());
            result
        });
        unary!($kind, negation, |value: $kind| -value);
        unary!($kind, conjugation, |value: $kind| value);
        unary!($kind, absolute_value, |value: $kind| value.abs());
        unary!($kind, squared_magnitude, |value: $kind| {
            let result = value * value;
            assert!(result.is_finite());
            result
        });
        unary!($kind, square_root, |value: $kind| {
            assert!(value >= 0.);
            let result = value.sqrt();
            assert!(result.is_finite());
            result
        });
        unary!($kind, floor, |value: $kind| value.floor());
        unary!($kind, ceiling, |value: $kind| value.ceil());
        unary!($kind, truncation, |value: $kind| value.trunc());
        unary!($kind, nearest_integer, |value: $kind| value
            .round_ties_even());
    }};
}
/// Checked primitive capabilities isolate wrapper overhead; independent complex
/// arithmetic/root oracles live in arithmetic_contract and native_unary.
macro_rules! complex {
    ($component:ty) => {{
        type Native = ComplexValue<$component>;
        assert_eq!(
            std::mem::size_of::<ScalarValue<Native>>(),
            std::mem::size_of::<Native>()
        );
        let left_value = Native::new(3., 4.);
        let right_value = Native::new(2., 1.);
        let left = ScalarValue::try_from_native(left_value).unwrap();
        let right = ScalarValue::try_from_native(right_value).unwrap();
        macro_rules! operation {
            ($method:ident,$trait:ident,$native:ident) => {{
                native_pair(
                    stringify!($method),
                    std::any::type_name::<Native>(),
                    || {
                        black_box(
                            black_box(&left)
                                .write_result_to(NewObject)
                                .$method(black_box(&right))
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(
                            <Native as $trait>::$native(
                                black_box(left_value),
                                black_box(right_value),
                            )
                            .unwrap(),
                        );
                    },
                );
            }};
        }
        operation!(scalar_addition, ScalarArithmetic, addition);
        operation!(scalar_subtraction, ScalarArithmetic, subtraction);
        operation!(scalar_multiplication, ScalarArithmetic, multiplication);
        operation!(scalar_division, ScalarDivision, division);
        native_pair(
            "negation",
            std::any::type_name::<Native>(),
            || {
                black_box(
                    black_box(&left)
                        .write_result_to(NewObject)
                        .negation()
                        .unwrap(),
                );
            },
            || {
                black_box(<Native as ScalarArithmetic>::negation(black_box(left_value)).unwrap());
            },
        );
        native_pair(
            "conjugation",
            std::any::type_name::<Native>(),
            || {
                black_box(
                    black_box(&left)
                        .write_result_to(NewObject)
                        .conjugation()
                        .unwrap(),
                );
            },
            || {
                black_box(
                    <Native as ScalarArithmetic>::conjugation(black_box(left_value)).unwrap(),
                );
            },
        );
        native_pair(
            "square_root",
            std::any::type_name::<Native>(),
            || {
                black_box(
                    black_box(&left)
                        .write_result_to(NewObject)
                        .square_root()
                        .unwrap(),
                );
            },
            || {
                black_box(
                    <Native as ScalarSquareRoot>::square_root(black_box(left_value)).unwrap(),
                );
            },
        );
    }};
}
fn main() {
    integer!(i8);
    unary!(i8, negation, |value: i8| value.checked_neg().unwrap());
    unary!(i8, absolute_value, |value: i8| value.checked_abs().unwrap());
    integer!(i16);
    unary!(i16, negation, |value: i16| value.checked_neg().unwrap());
    unary!(i16, absolute_value, |value: i16| value
        .checked_abs()
        .unwrap());
    integer!(i32);
    unary!(i32, negation, |value: i32| value.checked_neg().unwrap());
    unary!(i32, absolute_value, |value: i32| value
        .checked_abs()
        .unwrap());
    integer!(i64);
    unary!(i64, negation, |value: i64| value.checked_neg().unwrap());
    unary!(i64, absolute_value, |value: i64| value
        .checked_abs()
        .unwrap());
    integer!(i128);
    unary!(i128, negation, |value: i128| value.checked_neg().unwrap());
    unary!(i128, absolute_value, |value: i128| value
        .checked_abs()
        .unwrap());
    integer!(isize);
    unary!(isize, negation, |value: isize| value.checked_neg().unwrap());
    unary!(isize, absolute_value, |value: isize| value
        .checked_abs()
        .unwrap());
    integer!(u8);
    unary!(u8, absolute_value, |value: u8| value);
    integer!(u16);
    unary!(u16, absolute_value, |value: u16| value);
    integer!(u32);
    unary!(u32, absolute_value, |value: u32| value);
    integer!(u64);
    unary!(u64, absolute_value, |value: u64| value);
    integer!(u128);
    unary!(u128, absolute_value, |value: u128| value);
    integer!(usize);
    unary!(usize, absolute_value, |value: usize| value);
    complex!(f32);
    complex!(f64);
    floating!(f32);
    floating!(f64);

    let left = ScalarValue::try_from_native(true).unwrap();
    let right = ScalarValue::try_from_native(false).unwrap();
    native_pair(
        "logical_conjunction",
        "bool",
        || {
            black_box(
                black_box(&left)
                    .write_result_to(NewObject)
                    .logical_conjunction(black_box(&right))
                    .unwrap(),
            );
        },
        || {
            black_box(black_box(true) & black_box(false));
        },
    );
    native_pair(
        "logical_disjunction",
        "bool",
        || {
            black_box(
                black_box(&left)
                    .write_result_to(NewObject)
                    .logical_disjunction(black_box(&right))
                    .unwrap(),
            );
        },
        || {
            black_box(black_box(true) | black_box(false));
        },
    );
    native_pair(
        "logical_negation",
        "bool",
        || {
            black_box(
                black_box(&left)
                    .write_result_to(NewObject)
                    .logical_negation()
                    .unwrap(),
            );
        },
        || {
            black_box(!black_box(true));
        },
    );
}
