//! Statically typed mathematical expressions without numeric execution or storage.

use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Sub};

use crate::plan::{Addition, Division, Multiplication, Subtraction};

use super::Field;
use super::Number;

/// A scalar expression whose structure is known to the Rust compiler.
#[derive(Clone, Copy, Debug)]
pub struct Expression<E>(pub(super) E);

/// Conversion into mathematical expressions, normally supplied by inference.
pub trait IntoExpression {
    /// Static expression structure, independent of execution representation.
    type Node;
    /// Builds construction metadata; no numerical field is evaluated here.
    fn expression(self) -> Expression<Self::Node>;
}

impl<E> IntoExpression for Expression<E> {
    type Node = E;
    fn expression(self) -> Self {
        self
    }
}
impl<D> IntoExpression for Field<D> {
    type Node = Self;
    fn expression(self) -> Expression<Self> {
        Expression(self)
    }
}

/// A constant stored before numeric representation is selected.
#[derive(Clone, Copy, Debug)]
pub struct Constant(pub(super) Number);

impl<N: Into<Number>> IntoExpression for N {
    type Node = Constant;
    fn expression(self) -> Expression<Constant> {
        Expression(Constant(self.into()))
    }
}

/// Static binary-expression node. Operation marker types carry no runtime tag.
#[derive(Clone, Copy, Debug)]
pub struct Binary<L, R, O>(pub(super) L, pub(super) R, pub(super) PhantomData<O>);

macro_rules! expression_operator {
    ($trait:ident, $method:ident, $op:ty) => {
        impl<L, R: IntoExpression> $trait<R> for Expression<L> {
            type Output = Expression<Binary<L, R::Node, $op>>;
            fn $method(self, rhs: R) -> Self::Output {
                Expression(Binary(self.0, rhs.expression().0, PhantomData))
            }
        }
        impl<D, R: IntoExpression> $trait<R> for Field<D> {
            type Output = Expression<Binary<Self, R::Node, $op>>;
            fn $method(self, rhs: R) -> Self::Output {
                Expression(Binary(self, rhs.expression().0, PhantomData))
            }
        }
    };
}
expression_operator!(Add, add, Addition);
expression_operator!(Sub, sub, Subtraction);
expression_operator!(Mul, mul, Multiplication);
expression_operator!(Div, div, Division);

macro_rules! literal_operator {
    ($ty:ty, $trait:ident, $method:ident, $op:ty) => {
        impl<D> $trait<Field<D>> for $ty {
            type Output = Expression<Binary<Constant, Field<D>, $op>>;
            fn $method(self, rhs: Field<D>) -> Self::Output {
                self.expression().$method(rhs)
            }
        }
        impl<E> $trait<Expression<E>> for $ty {
            type Output = Expression<Binary<Constant, E, $op>>;
            fn $method(self, rhs: Expression<E>) -> Self::Output {
                self.expression().$method(rhs)
            }
        }
    };
}
macro_rules! literal_operators {
    ($($ty:ty),* $(,)?) => {$ (
        literal_operator!($ty, Add, add, Addition);
        literal_operator!($ty, Sub, sub, Subtraction);
        literal_operator!($ty, Mul, mul, Multiplication);
        literal_operator!($ty, Div, div, Division);
    )*};
}
literal_operators!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64, Number
);
