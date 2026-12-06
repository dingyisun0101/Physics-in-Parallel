//! Native scalar operation coverage; fixed homogeneous representations, no execution context.
use staged_math::scalar::{
    ComplexValue, IntegerArithmetic, RealRounding, ScalarAbsoluteValue, ScalarArithmetic,
    ScalarDivision, ScalarSquareRoot,
};
use std::hint::black_box;
#[path = "support/measurement.rs"]
mod measurement;
use measurement::native_pair;

macro_rules! native_binary {
    ($kind:ty,scalar_addition,$a:expr,$b:expr) => {
        <$kind as ScalarArithmetic>::addition($a, $b)
    };
    ($kind:ty,scalar_subtraction,$a:expr,$b:expr) => {
        <$kind as ScalarArithmetic>::subtraction($a, $b)
    };
    ($kind:ty,scalar_multiplication,$a:expr,$b:expr) => {
        <$kind as ScalarArithmetic>::multiplication($a, $b)
    };
    ($kind:ty,scalar_division,$a:expr,$b:expr) => {
        <$kind as ScalarDivision>::division($a, $b)
    };
    ($kind:ty,floor_division,$a:expr,$b:expr) => {
        <$kind as IntegerArithmetic>::floor_division($a, $b)
    };
    ($kind:ty,euclidean_division,$a:expr,$b:expr) => {
        <$kind as IntegerArithmetic>::euclidean_division($a, $b)
    };
    ($kind:ty,euclidean_remainder,$a:expr,$b:expr) => {
        <$kind as IntegerArithmetic>::euclidean_remainder($a, $b)
    };
}
macro_rules! native_unary {
    ($kind:ty,negation,$a:expr) => {
        <$kind as ScalarArithmetic>::negation($a)
    };
    ($kind:ty,conjugation,$a:expr) => {
        <$kind as ScalarArithmetic>::conjugation($a)
    };
    ($kind:ty,absolute_value,$a:expr) => {
        <$kind as ScalarAbsoluteValue>::absolute_value($a)
    };
    ($kind:ty,squared_magnitude,$a:expr) => {
        <$kind as ScalarAbsoluteValue>::squared_magnitude($a)
    };
    ($kind:ty,square_root,$a:expr) => {
        <$kind as ScalarSquareRoot>::square_root($a)
    };
    ($kind:ty,floor,$a:expr) => {
        <$kind as RealRounding>::floor($a)
    };
    ($kind:ty,ceiling,$a:expr) => {
        <$kind as RealRounding>::ceiling($a)
    };
    ($kind:ty,truncation,$a:expr) => {
        <$kind as RealRounding>::truncation($a)
    };
    ($kind:ty,nearest_integer,$a:expr) => {
        <$kind as RealRounding>::nearest_integer($a)
    };
}

macro_rules! binary {
    ($kind:ty,$name:ident,$raw:expr) => {{
        let left = 6 as $kind;
        let right = 2 as $kind;
        let reference = $raw;
        assert_eq!(
            native_binary!($kind, $name, left, right).unwrap(),
            reference(6 as $kind, 2 as $kind)
        );
        native_pair(
            stringify!($name),
            stringify!($kind),
            || {
                black_box(native_binary!($kind, $name, black_box(left), black_box(right)).unwrap());
            },
            || {
                black_box(reference(black_box(6 as $kind), black_box(2 as $kind)));
            },
        );
    }};
}
macro_rules! unary {
    ($kind:ty,$name:ident,$raw:expr) => {{
        let value = 6 as $kind;
        let reference = $raw;
        assert_eq!(
            native_unary!($kind, $name, value).unwrap(),
            reference(6 as $kind)
        );
        native_pair(
            stringify!($name),
            stringify!($kind),
            || {
                black_box(native_unary!($kind, $name, black_box(value)).unwrap());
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
/// Complex native capabilities share the same checked numerical kernels.
macro_rules! complex {
    ($component:ty) => {{
        type Native = ComplexValue<$component>;
        let left = Native::new(3., 4.);
        let right = Native::new(2., 1.);
        macro_rules! operation {
            ($name:ident,$trait:ident,$method:ident) => {{
                native_pair(
                    stringify!($name),
                    std::any::type_name::<Native>(),
                    || {
                        black_box(
                            <Native as $trait>::$method(black_box(left), black_box(right)).unwrap(),
                        );
                    },
                    || {
                        black_box(
                            <Native as $trait>::$method(black_box(left), black_box(right)).unwrap(),
                        );
                    },
                );
            }};
        }
        operation!(scalar_addition, ScalarArithmetic, addition);
        operation!(scalar_subtraction, ScalarArithmetic, subtraction);
        operation!(scalar_multiplication, ScalarArithmetic, multiplication);
        operation!(scalar_division, ScalarDivision, division);
        macro_rules! unary_operation {
            ($name:ident,$trait:ident,$method:ident) => {{
                native_pair(
                    stringify!($name),
                    std::any::type_name::<Native>(),
                    || {
                        black_box(<Native as $trait>::$method(black_box(left)).unwrap());
                    },
                    || {
                        black_box(<Native as $trait>::$method(black_box(left)).unwrap());
                    },
                );
            }};
        }
        unary_operation!(negation, ScalarArithmetic, negation);
        unary_operation!(conjugation, ScalarArithmetic, conjugation);
        unary_operation!(square_root, ScalarSquareRoot, square_root);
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

    let left = true;
    let right = false;
    native_pair(
        "logical_conjunction",
        "bool",
        || {
            black_box(
                <bool as staged_math::scalar::BooleanLogic>::conjunction(
                    black_box(left),
                    black_box(right),
                )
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
                <bool as staged_math::scalar::BooleanLogic>::disjunction(
                    black_box(left),
                    black_box(right),
                )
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
                <bool as staged_math::scalar::BooleanLogic>::negation(black_box(left)).unwrap(),
            );
        },
        || {
            black_box(!black_box(true));
        },
    );
}
