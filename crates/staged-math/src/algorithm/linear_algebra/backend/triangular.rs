//! Validated triangular substitution; no factorization or implicit domain change.
use super::*;
use crate::object::{BindingRelation, PreparedPrimitive, Primitive};

/// Structural assumption is explicit and checked against the actual bound values.
#[derive(Debug)]
pub(crate) struct TriangularSolve {
    pub(crate) upper: bool,
}
impl Primitive for TriangularSolve {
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
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if output.storage != crate::object::Storage::Dense
            || inputs
                .iter()
                .any(|input| input.storage != crate::object::Storage::Dense)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense triangular solve requires explicitly dense operands and result storage",
            ));
        }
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
                    0,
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
                        0,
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
