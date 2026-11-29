//! Prepared square-lattice scalar stencils with native real arithmetic.

use crate::math::Scalar;
use crate::space::{BoundaryCondition, SquareLatticeGeometry};
use crate::threading::for_each_chunk_mut;
use num_traits::{One, Zero};

use super::Number;
use super::expression::{Evaluate, Expression, Field, Node, PreparedNode};
use super::model::{ModelError, State};
use super::representation::{Profile, Real};

/// Mathematical lattice Laplacian. Geometry and coefficients bind at preparation.
#[derive(Clone, Debug)]
pub struct Laplacian {
    field: Field,
    geometry: SquareLatticeGeometry,
}

/// Forms a scalar lattice Laplacian without selecting real precision.
pub fn laplacian(field: Field, geometry: &SquareLatticeGeometry) -> Expression<Laplacian> {
    Expression(Laplacian {
        field,
        geometry: geometry.clone(),
    })
}

/// Cached layout and real coefficients; no conversions occur while stepping.
pub(crate) struct PreparedLaplacian<F> {
    field: Field,
    shape: Vec<usize>,
    strides: Vec<usize>,
    boundary: BoundaryCondition,
    coefficients: Vec<F>,
    two: F,
}

impl<P: Profile> Node<P, Real> for Laplacian {
    type Prepared = PreparedLaplacian<P::Real>;
    fn prepare(
        &self,
        state: &State<P>,
        owner: u64,
        shape: &[usize],
    ) -> Result<Self::Prepared, ModelError> {
        if self.geometry.shape() != shape {
            return Err(ModelError::ExpressionShape {
                expected: shape.to_vec(),
                actual: self.geometry.shape().to_vec(),
            });
        }
        let field = <Field as Node<P, Real>>::prepare(&self.field, state, owner, shape)?;
        let mut strides = vec![1; shape.len()];
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1];
        }
        let mut coefficients = Vec::with_capacity(shape.len());
        for &spacing in self.geometry.spacing() {
            let spacing: P::Real = Number::from(spacing).bind()?;
            let inverse = P::Real::one() / (spacing * spacing);
            if !<P::Real as num_traits::Float>::is_finite(inverse) || inverse <= P::Real::zero() {
                return Err(ModelError::InvalidDomain(
                    "positive finite prepared lattice coefficient",
                ));
            }
            coefficients.push(inverse);
        }
        Ok(PreparedLaplacian {
            field,
            shape: shape.to_vec(),
            strides,
            boundary: self.geometry.boundary(),
            coefficients,
            two: Number::from(2).bind()?,
        })
    }
}

impl<P: Profile> PreparedNode<P, Real> for PreparedLaplacian<P::Real> {
    type Bound<'a>
        = BoundLaplacian<'a, P::Real>
    where
        Self: 'a,
        P: 'a;
    fn bind<'a>(&'a self, state: &'a State<P>) -> Self::Bound<'a> {
        use super::model::DomainStorage;
        BoundLaplacian {
            stencil: self,
            input: <Real as DomainStorage<P>>::fields(state)[self.field.index]
                .values
                .dense_values()
                .expect("prepared dense lattice"),
        }
    }
}

/// Concrete borrowed stencil input, independent of the other profile domains.
pub(crate) struct BoundLaplacian<'a, F> {
    stencil: &'a PreparedLaplacian<F>,
    input: &'a [F],
}

impl<F: Scalar<Real = F>> Evaluate<F> for BoundLaplacian<'_, F> {
    #[inline]
    fn value(&self, flat: usize) -> F {
        let mut sum = F::zero();
        for axis in 0..self.stencil.shape.len() {
            let stride = self.stencil.strides[axis];
            let extent = self.stencil.shape[axis];
            let coordinate = (flat / stride) % extent;
            let base = flat - coordinate * stride;
            let plus = base
                + self
                    .stencil
                    .boundary
                    .normalize(coordinate as isize + 1, extent)
                    * stride;
            let minus = base
                + self
                    .stencil
                    .boundary
                    .normalize(coordinate as isize - 1, extent)
                    * stride;
            sum = sum
                + (self.input[plus] + self.input[minus] - self.stencil.two * self.input[flat])
                    * self.stencil.coefficients[axis];
        }
        sum
    }

    fn write(&self, output: &mut [F]) {
        // Preserve the established contiguous-interior optimization for a bare stencil.
        for_each_chunk_mut(output, 1, |start, chunk| {
            chunk.fill(F::zero());
            for axis in 0..self.stencil.shape.len() {
                let stride = self.stencil.strides[axis];
                let extent = self.stencil.shape[axis];
                let scale = self.stencil.coefficients[axis];
                let mut offset = 0;
                while offset < chunk.len() {
                    let flat = start + offset;
                    let coordinate = (flat / stride) % extent;
                    let within = flat % stride;
                    let interior = coordinate > 0 && coordinate + 1 < extent;
                    let run = if interior {
                        (extent - 1 - coordinate) * stride - within
                    } else {
                        stride - within
                    };
                    let count = run.min(chunk.len() - offset);
                    let (plus, minus) = if interior {
                        (flat + stride, flat - stride)
                    } else {
                        let base = flat - coordinate * stride;
                        (
                            base + self
                                .stencil
                                .boundary
                                .normalize(coordinate as isize + 1, extent)
                                * stride,
                            base + self
                                .stencil
                                .boundary
                                .normalize(coordinate as isize - 1, extent)
                                * stride,
                        )
                    };
                    for (((out, &center), &plus), &minus) in chunk[offset..offset + count]
                        .iter_mut()
                        .zip(&self.input[flat..flat + count])
                        .zip(&self.input[plus..plus + count])
                        .zip(&self.input[minus..minus + count])
                    {
                        *out = *out + (plus + minus - self.stencil.two * center) * scale;
                    }
                    offset += count;
                }
            }
        });
    }

    fn write_map<M: Fn(usize, F) -> F + Sync>(&self, output: &mut [F], map: M) {
        self.write(output);
        for_each_chunk_mut(output, 1, |start, chunk| {
            for (offset, value) in chunk.iter_mut().enumerate() {
                *value = map(start + offset, *value);
            }
        });
    }
}
