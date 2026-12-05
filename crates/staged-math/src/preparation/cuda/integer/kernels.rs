//! Bounds are checked before any operation which could overflow a native integer.
#![allow(
    clippy::collapsible_if,
    reason = "Compile-time guards must enclose runtime expressions in the staged kernel grammar."
)]
use super::super::addressing::position;
use cubecl::prelude::*;
#[cube]
fn calculate<I: Int + CubePrimitive<WithScalar<bool> = bool>>(
    a: I,
    b: I,
    status: &mut [Atomic<u32>],
    entry: u32,
    minimum: I,
    maximum: I,
    #[comptime] operation: u32,
    #[comptime] signed: bool,
) -> I {
    let zero = I::new(0);
    let one = I::new(1);
    let mut valid = true;
    let mut value = zero;
    if comptime!(operation == 0) {
        if b > zero {
            valid = a <= maximum - b;
        } else if comptime!(signed) {
            if b < zero {
                valid = a >= minimum - b;
            }
        }
        if valid {
            value = a + b;
        }
    }
    if comptime!(operation == 1) {
        if b > zero {
            valid = a >= minimum + b;
        } else if comptime!(signed) {
            if b < zero {
                valid = a <= maximum + b;
            }
        }
        if valid {
            value = a - b;
        }
    }
    if comptime!(operation == 2) {
        if comptime!(signed) {
            if a > zero {
                if b > zero {
                    valid = a <= maximum / b;
                } else if b < zero {
                    valid = b >= minimum / a;
                }
            } else if a < zero {
                if b > zero {
                    valid = a >= minimum / b;
                } else if b < zero {
                    valid = a >= maximum / b;
                }
            }
        } else {
            if b != zero {
                valid = a <= maximum / b;
            }
        }
        if valid {
            value = a * b;
        }
    }
    if comptime!((4..=6).contains(&operation)) {
        if b == zero {
            status[0].fetch_min(entry * 16 + 3);
            valid = false;
        }
        if comptime!(signed) {
            if a == minimum && b == I::new(-1) {
                valid = false;
            }
        }
        if valid {
            let quotient = a / b;
            let remainder = a % b;
            value = quotient;
            if comptime!(operation == 4) {
                if remainder != zero && (a < zero) != (b < zero) {
                    value -= one;
                }
            }
            if comptime!(operation == 5) {
                if remainder < zero {
                    if b > zero {
                        value -= one;
                    } else {
                        value += one;
                    }
                }
            }
            if comptime!(operation == 6) {
                value = remainder;
                if remainder < zero {
                    if b > zero {
                        value += b;
                    } else {
                        value -= b;
                    }
                }
            }
        }
    }
    if comptime!(operation == 7) {
        value = a & b;
    }
    if comptime!(operation == 8) {
        value = a | b;
    }
    if !valid {
        status[0].fetch_min(entry * 16 + 4);
    }
    value
}
#[cube(launch)]
pub(super) fn binary<I: Int + CubePrimitive<WithScalar<bool> = bool>>(
    left: &[I],
    right: &[I],
    left_map: &[u32],
    right_map: &[u32],
    output: &mut [I],
    status: &mut [Atomic<u32>],
    minimum: InputScalar,
    maximum: InputScalar,
    #[comptime] operation: u32,
    #[comptime] scalar: bool,
    #[comptime] signed: bool,
) {
    if ABSOLUTE_POS < output.len() {
        let mut other = ABSOLUTE_POS;
        if comptime!(scalar) {
            other = 0;
        }
        output[ABSOLUTE_POS] = calculate::<I>(
            left[position(left_map, ABSOLUTE_POS)],
            right[position(right_map, other)],
            status,
            ABSOLUTE_POS as u32,
            minimum.get::<I>(),
            maximum.get::<I>(),
            operation,
            signed,
        );
    }
}
#[cube(launch)]
pub(super) fn unary<I: Int + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[I],
    mapping: &[u32],
    output: &mut [I],
    status: &mut [Atomic<u32>],
    minimum: InputScalar,
    maximum: InputScalar,
    #[comptime] operation: u32,
    #[comptime] signed: bool,
) {
    if ABSOLUTE_POS < output.len() {
        let a = source[position(mapping, ABSOLUTE_POS)];
        let mut value = a;
        let zero = I::new(0);
        if comptime!(operation == 0) {
            value = calculate::<I>(
                zero,
                a,
                status,
                ABSOLUTE_POS as u32,
                minimum.get::<I>(),
                maximum.get::<I>(),
                1_u32,
                signed,
            );
        }
        if comptime!(operation == 2) {
            if a < zero {
                value = calculate::<I>(
                    zero,
                    a,
                    status,
                    ABSOLUTE_POS as u32,
                    minimum.get::<I>(),
                    maximum.get::<I>(),
                    1_u32,
                    signed,
                );
            }
        }
        if comptime!(operation == 8) {
            value = I::new(1) - a;
        }
        if comptime!(operation == 9) {
            value = calculate::<I>(
                a,
                a,
                status,
                ABSOLUTE_POS as u32,
                minimum.get::<I>(),
                maximum.get::<I>(),
                2_u32,
                signed,
            );
        }
        output[ABSOLUTE_POS] = value;
    }
}
