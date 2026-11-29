//! One scalar-generic lattice traversal for direct and prepared CPU operations.
use super::BoundaryCondition;
use crate::math::{Scalar, ScalarCastError};
use crate::threading::for_each_chunk_mut;
use num_traits::Float;

pub(crate) enum BindError {
    Cast(ScalarCastError),
    InvalidCoefficient,
}

/// Bound geometry owned by a prepared plan; construction belongs to `space`.
pub(crate) struct PreparedLaplacian<F> {
    shape: Vec<usize>,
    strides: Vec<usize>,
    boundary: BoundaryCondition,
    coefficients: Vec<F>,
}
impl<F: Scalar<Real = F> + Float> PreparedLaplacian<F> {
    pub(in crate::space) fn bind(
        shape: &[usize],
        strides: &[usize],
        boundary: BoundaryCondition,
        spacing: &[f64],
    ) -> Result<Self, BindError> {
        let coefficients = spacing
            .iter()
            .map(|&value| {
                let spacing: F = value.try_cast().map_err(BindError::Cast)?;
                let coefficient = F::one() / (spacing * spacing);
                if !Float::is_finite(coefficient) || coefficient <= F::zero() {
                    return Err(BindError::InvalidCoefficient);
                }
                Ok(coefficient)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            shape: shape.to_vec(),
            strides: strides.to_vec(),
            boundary,
            coefficients,
        })
    }
}
impl<F: Scalar<Real = F>> PreparedLaplacian<F> {
    pub(crate) fn apply(&self, input: &[F], output: &mut [F]) {
        apply(
            input,
            1,
            output,
            &self.shape,
            &self.strides,
            self.boundary,
            &self.coefficients,
        );
    }
}

/// Inputs are validated by the direct geometry API or by numerical preparation.
pub(in crate::space) fn apply<F: Scalar<Real = F>>(
    input: &[F],
    components: usize,
    output: &mut [F],
    shape: &[usize],
    strides: &[usize],
    boundary: BoundaryCondition,
    coefficients: &[F],
) {
    let two = F::one() + F::one();
    for_each_chunk_mut(output, components, |start, chunk| {
        chunk.fill(F::zero());
        for axis in 0..shape.len() {
            let stride = strides[axis] * components;
            let extent = shape[axis];
            let scale = coefficients[axis];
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
                        base + boundary.normalize(coordinate as isize + 1, extent) * stride,
                        base + boundary.normalize(coordinate as isize - 1, extent) * stride,
                    )
                };
                for (((out, &center), &plus), &minus) in chunk[offset..offset + count]
                    .iter_mut()
                    .zip(&input[flat..flat + count])
                    .zip(&input[plus..plus + count])
                    .zip(&input[minus..minus + count])
                {
                    *out = *out + (plus + minus - two * center) * scale;
                }
                offset += count;
            }
        }
    });
}
