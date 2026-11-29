//! Statically typed mathematical expressions and their borrowed execution kernels.

use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Sub};

use crate::math::Scalar;
use crate::threading::for_each_chunk_mut;

use super::Number;
use super::model::{DomainStorage, ModelError, State};
use super::representation::{Profile, Real};

/// A mathematical field identity. Its width is selected only at preparation.
#[derive(Debug)]
pub struct Field<D = Real> {
    pub(crate) owner: u64,
    pub(crate) identity: u64,
    pub(crate) index: usize,
    pub(crate) domain: PhantomData<D>,
}

impl<D> Copy for Field<D> {}
impl<D> Clone for Field<D> {
    fn clone(&self) -> Self {
        *self
    }
}

/// A scalar expression whose structure is known to the Rust compiler.
#[derive(Clone, Copy, Debug)]
pub struct Expression<E>(pub(crate) E);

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
pub struct Constant(pub(crate) Number);

impl<N: Into<Number>> IntoExpression for N {
    type Node = Constant;
    fn expression(self) -> Expression<Constant> {
        Expression(Constant(self.into()))
    }
}

/// Static binary-expression node. Operation marker types carry no runtime tag.
#[derive(Clone, Copy, Debug)]
pub struct Binary<L, R, O>(L, R, PhantomData<O>);

/// Addition operation marker.
#[derive(Clone, Copy, Debug)]
pub struct Addition;
/// Subtraction operation marker.
#[derive(Clone, Copy, Debug)]
pub struct Subtraction;
/// Multiplication operation marker.
#[derive(Clone, Copy, Debug)]
pub struct Multiplication;
/// Division operation marker.
#[derive(Clone, Copy, Debug)]
pub struct Division;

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

/// Borrowed primitive kernel, specialized through monomorphization.
pub(crate) trait Evaluate<T: Scalar>: Sync {
    fn value(&self, index: usize) -> T;

    fn write(&self, output: &mut [T]) {
        self.write_map(output, |_, value| value);
    }

    /// Fuses pointwise parents around a bulk nonlocal kernel without scratch arrays.
    fn write_map<F: Fn(usize, T) -> T + Sync>(&self, output: &mut [T], map: F) {
        for_each_chunk_mut(output, 1, |start, chunk| {
            for (offset, value) in chunk.iter_mut().enumerate() {
                let index = start + offset;
                *value = map(index, self.value(index));
            }
        });
    }

    fn slice(&self) -> Option<&[T]> {
        None
    }
    fn pointwise_input(&self) -> bool {
        false
    }
}

/// Binding converts constants and resolves field storage once per operation.
pub(crate) trait Node<P: Profile, D: DomainStorage<P>> {
    type Prepared: PreparedNode<P, D>;
    fn prepare(
        &self,
        state: &State<P>,
        owner: u64,
        shape: &[usize],
    ) -> Result<Self::Prepared, ModelError>;
}

/// Fully validated expression with constants already converted to primitives.
pub(crate) trait PreparedNode<P: Profile, D: DomainStorage<P>> {
    type Bound<'a>: Evaluate<D::Element>
    where
        Self: 'a,
        P: 'a;
    fn bind<'a>(&'a self, state: &'a State<P>) -> Self::Bound<'a>;
}

/// A concrete borrowed field. Bounds are validated before the numerical loop.
pub(crate) struct FieldKernel<'a, T> {
    values: &'a [T],
}

impl<T: Scalar> Evaluate<T> for FieldKernel<'_, T> {
    #[inline(always)]
    fn value(&self, index: usize) -> T {
        self.values[index]
    }
    fn slice(&self) -> Option<&[T]> {
        Some(self.values)
    }
    fn pointwise_input(&self) -> bool {
        true
    }
}

impl<P: Profile, D: DomainStorage<P>> Node<P, D> for Field<D> {
    type Prepared = Self;
    fn prepare(
        &self,
        state: &State<P>,
        owner: u64,
        shape: &[usize],
    ) -> Result<Self::Prepared, ModelError> {
        if self.owner != owner {
            return Err(ModelError::ForeignField);
        }
        let field = D::fields(state)
            .get(self.index)
            .ok_or(ModelError::UnknownField)?;
        if field.identity != self.identity {
            return Err(ModelError::ForeignField);
        }
        if field.values.shape() != shape {
            return Err(ModelError::ExpressionShape {
                expected: shape.to_vec(),
                actual: field.values.shape().to_vec(),
            });
        }
        Ok(*self)
    }
}

impl<P: Profile, D: DomainStorage<P>> PreparedNode<P, D> for Field<D> {
    type Bound<'a>
        = FieldKernel<'a, D::Element>
    where
        Self: 'a,
        P: 'a;
    #[inline]
    fn bind<'a>(&'a self, state: &'a State<P>) -> Self::Bound<'a> {
        FieldKernel {
            values: D::fields(state)[self.index]
                .values
                .dense_values()
                .expect("prepared dense field"),
        }
    }
}

/// Primitive constant prepared once, outside element loops.
#[derive(Clone, Copy)]
pub(crate) struct ConstantKernel<T>(T);
impl<T: Scalar> Evaluate<T> for ConstantKernel<T> {
    #[inline(always)]
    fn value(&self, _: usize) -> T {
        self.0
    }
    fn pointwise_input(&self) -> bool {
        true
    }
}

impl<P: Profile, D: DomainStorage<P>> Node<P, D> for Constant {
    type Prepared = ConstantKernel<D::Element>;
    fn prepare(&self, _: &State<P>, _: u64, _: &[usize]) -> Result<Self::Prepared, ModelError> {
        D::validate_number(self.0)?;
        Ok(ConstantKernel(self.0.bind()?))
    }
}

impl<P: Profile, D: DomainStorage<P>> PreparedNode<P, D> for ConstantKernel<D::Element> {
    type Bound<'a>
        = Self
    where
        Self: 'a,
        P: 'a;
    #[inline]
    fn bind<'a>(&'a self, _: &'a State<P>) -> Self {
        *self
    }
}

/// Statically selected scalar operation.
pub(crate) trait Operation<T: Scalar>: Sync {
    const BULK: crate::math::kernels::BinaryOp;
    fn apply(left: T, right: T) -> T;
}
macro_rules! scalar_operation {
    ($op:ty, $symbol:tt, $bulk:ident) => {
        impl<T: Scalar> Operation<T> for $op {
            const BULK: crate::math::kernels::BinaryOp = crate::math::kernels::BinaryOp::$bulk;
            #[inline(always)]
            fn apply(left: T, right: T) -> T { left $symbol right }
        }
    };
}
scalar_operation!(Addition, +, Add);
scalar_operation!(Subtraction, -, Subtract);
scalar_operation!(Multiplication, *, Multiply);
scalar_operation!(Division, /, Divide);

/// Borrowed expression composition; inlining exposes ordinary primitive loops.
pub(crate) struct BinaryKernel<L, R, O>(L, R, PhantomData<O>);
impl<T, L, R, O> Evaluate<T> for BinaryKernel<L, R, O>
where
    T: Scalar,
    L: Evaluate<T>,
    R: Evaluate<T>,
    O: Operation<T>,
{
    #[inline(always)]
    fn value(&self, index: usize) -> T {
        O::apply(self.0.value(index), self.1.value(index))
    }

    fn write(&self, output: &mut [T]) {
        if let (Some(left), Some(right)) = (self.0.slice(), self.1.slice()) {
            // Same SIMD dispatch, scalar tails and caller pool as concrete tensors.
            for_each_chunk_mut(output, 1, |start, chunk| {
                let end = start + chunk.len();
                T::binary_into(&left[start..end], &right[start..end], chunk, O::BULK);
            });
        } else {
            self.write_map(output, |_, value| value);
        }
    }

    fn write_map<F: Fn(usize, T) -> T + Sync>(&self, output: &mut [T], map: F) {
        if self.0.pointwise_input() {
            self.1
                .write_map(output, |i, value| map(i, O::apply(self.0.value(i), value)));
        } else if self.1.pointwise_input() {
            self.0
                .write_map(output, |i, value| map(i, O::apply(value, self.1.value(i))));
        } else {
            for_each_chunk_mut(output, 1, |start, chunk| {
                for (offset, value) in chunk.iter_mut().enumerate() {
                    let index = start + offset;
                    *value = map(index, self.value(index));
                }
            });
        }
    }
}

impl<P, D, L, R, O> Node<P, D> for Binary<L, R, O>
where
    P: Profile,
    D: DomainStorage<P>,
    L: Node<P, D>,
    R: Node<P, D>,
    O: Operation<D::Element> + 'static,
{
    type Prepared = PreparedBinary<L::Prepared, R::Prepared, O>;
    fn prepare(
        &self,
        state: &State<P>,
        owner: u64,
        shape: &[usize],
    ) -> Result<Self::Prepared, ModelError> {
        Ok(PreparedBinary(
            self.0.prepare(state, owner, shape)?,
            self.1.prepare(state, owner, shape)?,
            PhantomData,
        ))
    }
}

/// Static prepared expression structure, containing only indices and primitive constants.
pub(crate) struct PreparedBinary<L, R, O>(L, R, PhantomData<O>);

impl<P, D, L, R, O> PreparedNode<P, D> for PreparedBinary<L, R, O>
where
    P: Profile,
    D: DomainStorage<P>,
    L: PreparedNode<P, D>,
    R: PreparedNode<P, D>,
    O: Operation<D::Element> + 'static,
{
    type Bound<'a>
        = BinaryKernel<L::Bound<'a>, R::Bound<'a>, O>
    where
        Self: 'a,
        P: 'a;
    #[inline]
    fn bind<'a>(&'a self, state: &'a State<P>) -> Self::Bound<'a> {
        BinaryKernel(self.0.bind(state), self.1.bind(state), PhantomData)
    }
}
