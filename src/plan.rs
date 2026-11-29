//! Private compiler/executor protocol. Only bound values and logical indices cross it.
//! This module has no model AST, numeric conversion, scheduling or I/O logic.
use crate::math::{Scalar, kernels::BinaryOp};
use crate::space::stencil::PreparedLaplacian;
use core::marker::PhantomData;

pub(crate) struct Empty;
pub(crate) struct Read<D> {
    pub(crate) index: usize,
    pub(crate) domain: PhantomData<D>,
}
pub(crate) struct Constant<T>(pub(crate) T);
pub(crate) struct Binary<L, R, O, T> {
    pub(crate) left: L,
    pub(crate) right: R,
    /// Allocated at preparation only when both children need bulk evaluation.
    pub(crate) scratch: Option<Vec<T>>,
    pub(crate) operation: PhantomData<O>,
}
pub(crate) struct Stencil<F> {
    pub(crate) input: usize,
    pub(crate) operator: PreparedLaplacian<F>,
}
pub(crate) struct Assign<P, D, E> {
    pub(crate) previous: P,
    pub(crate) target: usize,
    pub(crate) expression: E,
    pub(crate) domain: PhantomData<D>,
}

pub(crate) trait Operation: Clone + Send + Sync + 'static {
    const BULK: BinaryOp;
    fn apply<T: Scalar>(left: T, right: T) -> T;
}
macro_rules! operation {
    ($name:ident, $op:tt, $bulk:ident) => {
        #[derive(Clone, Copy, Debug)]
        pub struct $name;
        impl Operation for $name {
            const BULK: BinaryOp = BinaryOp::$bulk;
            #[inline(always)]
            fn apply<T: Scalar>(left: T, right: T) -> T { left $op right }
        }
    };
}
operation!(Addition, +, Add);
operation!(Subtraction, -, Subtract);
operation!(Multiplication, *, Multiply);
operation!(Division, /, Divide);
