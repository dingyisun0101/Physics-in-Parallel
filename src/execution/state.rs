//! CPU storage access. These banks never contain setup numbers or expressions.
use crate::formulation::{ComplexDomain, Count, Domain, Field, Integer, ModelError, Profile, Real};
use crate::math::{Scalar, Tensor};
use std::any::{Any, TypeId};

pub(crate) struct Column<T: Scalar> {
    identity: u64,
    values: Tensor<T>,
}
pub(crate) struct State<R: Profile> {
    reals: Vec<Column<R::Real>>,
    integers: Vec<Column<R::Integer>>,
    counts: Vec<Column<R::Count>>,
    complex: Vec<Column<R::Complex>>,
}

/// A compiler/backend storage contract; it is absent from public signatures.
pub(crate) trait Bank: Domain {
    fn columns<R: Profile>(state: &State<R>) -> &[Column<Self::Element<R>>];
    fn columns_mut<R: Profile>(state: &mut State<R>) -> &mut Vec<Column<Self::Element<R>>>;
}
macro_rules! bank {
    ($role:ty, $member:ident) => {
        impl Bank for $role {
            fn columns<R: Profile>(state: &State<R>) -> &[Column<Self::Element<R>>] {
                &state.$member
            }
            fn columns_mut<R: Profile>(state: &mut State<R>) -> &mut Vec<Column<Self::Element<R>>> {
                &mut state.$member
            }
        }
    };
}
bank!(Real, reals);
bank!(Integer, integers);
bank!(Count, counts);
bank!(ComplexDomain, complex);

impl<R: Profile> State<R> {
    pub(crate) fn new() -> Self {
        Self {
            reals: Vec::new(),
            integers: Vec::new(),
            counts: Vec::new(),
            complex: Vec::new(),
        }
    }
    pub(crate) fn push<D: Bank>(&mut self, identity: u64, values: Tensor<D::Element<R>>) {
        D::columns_mut(self).push(Column { identity, values });
    }
    pub(super) fn read<D: Bank>(&self, index: usize) -> &[D::Element<R>] {
        D::columns(self)[index]
            .values
            .dense_values()
            .expect("prepared CPU input")
    }
    pub(super) fn output<D: Bank>(&mut self, index: usize) -> &mut [D::Element<R>] {
        D::columns_mut(self)[index]
            .values
            .dense_values_mut()
            .expect("prepared CPU output")
    }
    pub(super) fn swap<D: Bank>(&mut self, next: &mut Self, index: usize) {
        core::mem::swap(
            &mut D::columns_mut(self)[index].values,
            &mut D::columns_mut(next)[index].values,
        );
    }

    pub(super) fn observe<D: Domain>(
        &self,
        field: Field<D>,
    ) -> Result<&Tensor<D::Element<R>>, ModelError> {
        // One checked type lookup at the observation boundary. Numerical kernels
        // use Bank's static access and never perform these checks per element.
        let value: &dyn Any = if TypeId::of::<D>() == TypeId::of::<Real>() {
            self.reals
                .get(field.key.index)
                .ok_or(ModelError::UnknownField)?
        } else if TypeId::of::<D>() == TypeId::of::<Integer>() {
            self.integers
                .get(field.key.index)
                .ok_or(ModelError::UnknownField)?
        } else if TypeId::of::<D>() == TypeId::of::<Count>() {
            self.counts
                .get(field.key.index)
                .ok_or(ModelError::UnknownField)?
        } else {
            self.complex
                .get(field.key.index)
                .ok_or(ModelError::UnknownField)?
        };
        let column = value
            .downcast_ref::<Column<D::Element<R>>>()
            .expect("sealed domain mapping");
        if column.identity != field.key.identity {
            return Err(ModelError::ForeignField);
        }
        Ok(&column.values)
    }
}
