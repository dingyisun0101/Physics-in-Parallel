//! Validated triangular substitution; no factorization or implicit domain change.
use super::*;
use crate::object::{BindingRelation, PreparedPrimitive, Primitive};

/// Structural assumption is explicit and checked against the actual bound values.
#[derive(Debug)]
pub(crate) struct TriangularSolve {
    pub(crate) upper: bool,
}
impl TriangularSolve {
    pub(in crate::algorithm::linear_algebra) fn allow_dense_workspace(self, _: bool) -> Self {
        self
    }
}
impl Primitive for TriangularSolve {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::prepare_triangular(output, inputs, self.upper)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }

    fn name(&self) -> &'static str {
        if self.upper {
            "upper triangular solve"
        } else {
            "lower triangular solve"
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 2
            || inputs[0].axes.len() != 2
            || !(1..=2).contains(&inputs[1].axes.len())
            || inputs[0].axes[0].index_set() != inputs[0].axes[1].index_set()
            || inputs[0].axes[0].index_set() != inputs[1].axes[0].index_set()
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "triangular solve requires a square operator and matching right-hand-side row indices",
            ));
        }
        let expected =
            super::super::right_hand_side::solution_axes(&inputs[0].axes, &inputs[1].axes, true)?;
        crate::domain::compatible_axes(&expected, &output.axes)?;
        macro_rules! dispatch {($($kind:ty),*) => {$(if output.representation==std::any::type_name::<$kind>() { return lower::<$kind>(output,self.upper); })*};}
        dispatch!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
        Err(Error::new(
            ErrorKind::Domain,
            "triangular substitution requires a real or complex field",
        ))
    }
}
/// Native substitution is selected once; the scalar representation never branches in loops.
fn lower<R: Field>(output: &ObjectMetadata, upper: bool) -> Result<PreparedPrimitive> {
    let output = output.clone();
    Ok(Box::new(move |context, inputs| {
        #[cfg(feature = "cpu")]
        if let Some(result) =
            super::triangular_native::try_solve::<R>(context, inputs, &output, upper)
        {
            return result;
        }
        if inputs
            .iter()
            .any(|input| input.metadata.storage != crate::object::Storage::Dense)
        {
            return compact::<R>(context, inputs, &output, upper);
        }
        let rows = inputs[0].metadata.axes[0].len();
        let columns = inputs[1]
            .metadata
            .axes
            .get(1)
            .map_or(1, crate::domain::Axis::len);
        let bytes = rows
            .checked_mul(rows)
            .and_then(|matrix| {
                rows.checked_mul(columns)
                    .and_then(|rhs| rhs.checked_mul(4).and_then(|rhs| matrix.checked_add(rhs)))
            })
            .and_then(|entries| entries.checked_mul(std::mem::size_of::<R>()))
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "triangular substitution workspace size overflow",
                ))
            })?;
        let _workspace = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
        let coefficients = matrix::<R>(context, inputs[0])?;
        let right = matrix::<R>(context, inputs[1])?;
        let zero = R::parse_literal("0").map_err(failure)?;
        for row in 0..rows {
            if coefficients[(row, row)] == zero {
                return Err(failure(crate::preparation::kernel_entry_error::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        "singular triangular system: zero diagonal",
                    ),
                    "triangular solve",
                    row * rows + row,
                    &inputs[0].metadata.axes,
                )));
            }
            for column in 0..rows {
                if (if upper { row > column } else { row < column })
                    && coefficients[(row, column)] != zero
                {
                    return Err(failure(crate::preparation::kernel_entry_error::<R>(
                        Error::new(
                            ErrorKind::Domain,
                            format!(
                                "declared {} triangular operator has a nonzero entry outside its triangle",
                                if upper { "upper" } else { "lower" }
                            ),
                        ),
                        "triangular solve",
                        row * rows + column,
                        &inputs[0].metadata.axes,
                    )));
                }
            }
        }
        if rows == 0 || columns == 0 {
            return empty_component::<R>(context, &output, false);
        }
        let solution = if upper {
            coefficients.solve_upper_triangular(&right)
        } else {
            coefficients.solve_lower_triangular(&right)
        }
        .ok_or_else(|| failure(Error::new(ErrorKind::Domain, "singular triangular system")))?;
        finite(&solution, "triangular substitution").map_err(failure)?;
        let residual = &coefficients * &solution - &right;
        finite(&residual, "triangular solve residual").map_err(failure)?;
        let scale = scaled_norm(coefficients.iter().copied()).map_err(failure)?
            * scaled_norm(solution.iter().copied()).map_err(failure)?
            + scaled_norm(right.iter().copied()).map_err(failure)?;
        let residual_norm = scaled_norm(residual.iter().copied()).map_err(failure)?;
        let tolerance = R::epsilon() * R::dimension(rows) * R::dimension(64);
        if !scale.is_finite() || !residual_norm.is_finite() || residual_norm > tolerance * scale {
            return Err(failure(Error::new(
                ErrorKind::Inexact,
                "triangular solution failed the scaled residual check",
            )));
        }
        publish::<R>(context, &output, solution)
    }))
}

/// Storage-preserving reads perform substitution without an implicit dense operator copy.
fn compact<R: Field>(
    context: &KernelContext<'_>,
    inputs: &[&ResidentValue],
    output: &ObjectMetadata,
    upper: bool,
) -> staged_compute::Result<ResidentStorage> {
    use crate::object::Storage;
    let rows = inputs[0].metadata.axes[0].len();
    let columns = inputs[1]
        .metadata
        .axes
        .get(1)
        .map_or(1, crate::domain::Axis::len);
    let coefficients = inputs[0].storage.read::<R>(context)?;
    let right = inputs[1].storage.read::<R>(context)?;
    let zero = R::parse_literal("0").map_err(failure)?;
    #[cfg(feature = "cpu")]
    let support = coefficients
        .canonical_full()
        .map(|(support, _)| support.storage());
    #[cfg(not(feature = "cpu"))]
    let support: Option<Storage> = None;
    let diagonal = support == Some(Storage::Diagonal);
    let proven = diagonal
        || if upper {
            matches!(
                support,
                Some(Storage::UpperTriangular | Storage::StrictUpperTriangular)
            )
        } else {
            matches!(
                support,
                Some(Storage::LowerTriangular | Storage::StrictLowerTriangular)
            )
        };
    for row in 0..rows {
        if coefficients.get(row * rows + row) == zero {
            return Err(failure(crate::preparation::kernel_entry_error::<R>(
                Error::new(
                    ErrorKind::Domain,
                    "singular triangular system: zero diagonal",
                ),
                "triangular solve",
                row * rows + row,
                &inputs[0].metadata.axes,
            )));
        }
        if !proven {
            let outside = if upper { 0..row } else { row + 1..rows };
            for column in outside {
                if coefficients.get(row * rows + column) != zero {
                    return Err(failure(crate::preparation::kernel_entry_error::<R>(
                        Error::new(
                            ErrorKind::Domain,
                            "operator has a nonzero value outside its declared triangle",
                        ),
                        "triangular solve",
                        row * rows + column,
                        &inputs[0].metadata.axes,
                    )));
                }
            }
        }
    }
    let bytes = rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(std::mem::size_of::<R>()))
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "triangular solution workspace overflow",
            ))
        })?;
    let solution = crate::preparation::host_allocation(context, bytes, || {
        let mut solution = Vec::new();
        solution.resize(rows * columns, zero);
        for step in 0..rows {
            let row = if upper { rows - 1 - step } else { step };
            let start = if diagonal {
                row
            } else if upper {
                row + 1
            } else {
                0
            };
            let end = if diagonal {
                row
            } else if upper {
                rows
            } else {
                row
            };
            for column in 0..columns {
                let mut sum = zero;
                for component in start..end {
                    let term = coefficients
                        .get(row * rows + component)
                        .multiplication(solution[component * columns + column])
                        .map_err(failure)?;
                    sum = sum.checked_addition(term).map_err(failure)?;
                }
                let value = right
                    .get(row * columns + column)
                    .subtraction(sum)
                    .and_then(|value| value.division(coefficients.get(row * rows + row)))
                    .map_err(|error| {
                        failure(crate::preparation::kernel_entry_error::<R>(
                            error,
                            "triangular solve",
                            row * columns + column,
                            &output.axes,
                        ))
                    })?;
                solution[row * columns + column] = value;
            }
        }
        // A rowwise scaled backward-error check uses the same logical operator,
        // including every selected/permuted value, without a dense residual matrix.
        let tolerance = R::epsilon() * R::dimension(rows.max(1)) * R::dimension(64);
        for row in 0..rows {
            let range = if diagonal {
                row..row + 1
            } else if upper {
                row..rows
            } else {
                0..row + 1
            };
            for column in 0..columns {
                let mut sum = zero;
                let mut scale = right.get(row * columns + column).modulus();
                for component in range.clone() {
                    let coefficient = coefficients.get(row * rows + component);
                    let value = solution[component * columns + column];
                    scale += coefficient.modulus() * value.modulus();
                    sum = sum
                        .checked_addition(coefficient.multiplication(value).map_err(failure)?)
                        .map_err(failure)?;
                }
                let residual = sum
                    .subtraction(right.get(row * columns + column))
                    .map_err(failure)?
                    .modulus();
                if !scale.is_finite()
                    || !residual.is_finite()
                    || residual > tolerance.clone() * scale
                {
                    return Err(failure(crate::preparation::kernel_entry_error::<R>(
                        Error::new(
                            ErrorKind::Inexact,
                            "triangular solution failed the rowwise scaled residual check",
                        ),
                        "triangular solve",
                        row * columns + column,
                        &output.axes,
                    )));
                }
            }
        }
        Ok(solution)
    })?;
    let solution = context.host(&solution)?;
    crate::preparation::produce_values::<R>(context, output.storage, &output.axes, |ordinal| {
        Ok(solution[ordinal])
    })
}
