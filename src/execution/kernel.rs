//! Static evaluation of bound plans. Nonlocal operations only execute in bulk.
use super::{Bank, State};
use crate::formulation::{Domain, Profile, Real};
use crate::math::Scalar;
use crate::plan::{self, Operation};
use crate::space::stencil::PreparedLaplacian;
use crate::threading::for_each_chunk_mut;
use core::marker::PhantomData;

pub(crate) trait Evaluate<T: Scalar>: Sync {
    const POINTWISE: bool;
    fn value(&self, index: usize) -> T;
    fn slice(&self) -> Option<&[T]> {
        None
    }
    fn write(&mut self, output: &mut [T]) {
        self.write_map(output, |_, value| value);
    }
    fn write_map<F: Fn(usize, T) -> T + Sync>(&mut self, output: &mut [T], map: F) {
        let kernel = &*self;
        for_each_chunk_mut(output, 1, |start, chunk| {
            for (offset, value) in chunk.iter_mut().enumerate() {
                let index = start + offset;
                *value = map(index, kernel.value(index));
            }
        });
    }
}
pub(crate) trait Node<R: Profile, D: Domain> {
    type Bound<'a>: Evaluate<D::Element<R>>
    where
        Self: 'a,
        R: 'a;
    fn bind<'a>(&'a mut self, state: &'a State<R>) -> Self::Bound<'a>;
}
pub(crate) struct Input<'a, T>(&'a [T]);
impl<T: Scalar> Evaluate<T> for Input<'_, T> {
    const POINTWISE: bool = true;
    #[inline(always)]
    fn value(&self, index: usize) -> T {
        self.0[index]
    }
    fn slice(&self) -> Option<&[T]> {
        Some(self.0)
    }
}
impl<R: Profile, D: Bank> Node<R, D> for plan::Read<D> {
    type Bound<'a>
        = Input<'a, D::Element<R>>
    where
        Self: 'a,
        R: 'a;
    fn bind<'a>(&'a mut self, state: &'a State<R>) -> Self::Bound<'a> {
        Input(state.read::<D>(self.index))
    }
}
pub(crate) struct Constant<T>(T);
impl<T: Scalar> Evaluate<T> for Constant<T> {
    const POINTWISE: bool = true;
    #[inline(always)]
    fn value(&self, _: usize) -> T {
        self.0
    }
}
impl<R: Profile, D: Domain> Node<R, D> for plan::Constant<D::Element<R>> {
    type Bound<'a>
        = Constant<D::Element<R>>
    where
        Self: 'a,
        R: 'a;
    fn bind<'a>(&'a mut self, _: &'a State<R>) -> Self::Bound<'a> {
        Constant(self.0)
    }
}
pub(crate) struct Binary<'a, L, R, O, T> {
    left: L,
    right: R,
    scratch: &'a mut Option<Vec<T>>,
    operation: PhantomData<O>,
}
impl<T, L, R, O> Evaluate<T> for Binary<'_, L, R, O, T>
where
    T: Scalar,
    L: Evaluate<T>,
    R: Evaluate<T>,
    O: Operation,
{
    const POINTWISE: bool = L::POINTWISE && R::POINTWISE;
    #[inline(always)]
    fn value(&self, index: usize) -> T {
        O::apply(self.left.value(index), self.right.value(index))
    }
    fn write(&mut self, output: &mut [T]) {
        if let (Some(left), Some(right)) = (self.left.slice(), self.right.slice()) {
            for_each_chunk_mut(output, 1, |start, chunk| {
                let end = start + chunk.len();
                T::binary_into(&left[start..end], &right[start..end], chunk, O::BULK);
            });
        } else {
            self.write_map(output, |_, value| value);
        }
    }
    fn write_map<F: Fn(usize, T) -> T + Sync>(&mut self, output: &mut [T], map: F) {
        if L::POINTWISE {
            let left = &self.left;
            self.right
                .write_map(output, |i, value| map(i, O::apply(left.value(i), value)));
        } else if R::POINTWISE {
            let right = &self.right;
            self.left
                .write_map(output, |i, value| map(i, O::apply(value, right.value(i))));
        } else {
            let scratch = self
                .scratch
                .as_mut()
                .expect("compiler allocated bulk operand");
            self.left.write(scratch);
            self.right
                .write_map(output, |i, value| map(i, O::apply(scratch[i], value)));
        }
    }
}
impl<R, D, L, U, O> Node<R, D> for plan::Binary<L, U, O, D::Element<R>>
where
    R: Profile,
    D: Domain,
    L: Node<R, D>,
    U: Node<R, D>,
    O: Operation,
{
    type Bound<'a>
        = Binary<'a, L::Bound<'a>, U::Bound<'a>, O, D::Element<R>>
    where
        Self: 'a,
        R: 'a;
    fn bind<'a>(&'a mut self, state: &'a State<R>) -> Self::Bound<'a> {
        Binary {
            left: self.left.bind(state),
            right: self.right.bind(state),
            scratch: &mut self.scratch,
            operation: PhantomData,
        }
    }
}
pub(crate) struct Stencil<'a, F> {
    operator: &'a PreparedLaplacian<F>,
    input: &'a [F],
}
impl<F: Scalar<Real = F>> Evaluate<F> for Stencil<'_, F> {
    const POINTWISE: bool = false;
    fn value(&self, _: usize) -> F {
        unreachable!("a nonlocal node must execute in bulk")
    }
    fn write(&mut self, output: &mut [F]) {
        self.operator.apply(self.input, output);
    }
    fn write_map<M: Fn(usize, F) -> F + Sync>(&mut self, output: &mut [F], map: M) {
        self.write(output);
        for_each_chunk_mut(output, 1, |start, chunk| {
            for (offset, value) in chunk.iter_mut().enumerate() {
                *value = map(start + offset, *value);
            }
        });
    }
}
impl<R: Profile> Node<R, Real> for plan::Stencil<R::Real> {
    type Bound<'a>
        = Stencil<'a, R::Real>
    where
        Self: 'a,
        R: 'a;
    fn bind<'a>(&'a mut self, state: &'a State<R>) -> Self::Bound<'a> {
        Stencil {
            operator: &self.operator,
            input: state.read::<Real>(self.input),
        }
    }
}
