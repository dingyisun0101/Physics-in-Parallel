//! Dense tensor product acceleration; no decomposition or algorithm-layer dependency.
use crate::{
    Error, ErrorKind, Result,
    preparation::{
        KernelElement as Element, kernel_failure as failure,
        runtime::ResidentStorage,
        value::{ObjectMetadata, ResidentValue},
    },
    scalar::{ComplexValue, Representation},
};
use nalgebra::{ComplexField, DMatrix, DMatrixView, DMatrixViewMut, DVectorView, DVectorViewMut};
use staged_compute::KernelContext;
/// Closed native field specializations used by the tensor product provider.
trait Field: Element + ComplexField + Copy {}
impl Field for f32 {}
impl Field for f64 {}
impl Field for ComplexValue<f32> {}
impl Field for ComplexValue<f64> {}
/// Packs mathematical row/column order without exposing a backend matrix.
fn matrix<R: Field>(
    context: &KernelContext<'_>,
    value: &ResidentValue,
) -> staged_compute::Result<DMatrix<R>> {
    let rows = value.metadata.axes[0].len();
    let columns = value
        .metadata
        .axes
        .get(1)
        .map_or(1, crate::domain::Axis::len);
    let source = value.storage.read::<R>(context)?;
    if source.len() == 0 {
        return Ok(DMatrix::from_vec(rows, columns, Vec::new()));
    }
    if let Some(source) = source.contiguous() {
        return Ok(DMatrix::from_row_slice(rows, columns, source));
    }
    Ok(DMatrix::from_fn(rows, columns, |row, column| {
        source.get(row * columns + column)
    }))
}
/// Checks finite results before publishing an independently admitted tensor.
fn publish<R: Field>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    result: DMatrix<R>,
) -> staged_compute::Result<ResidentStorage> {
    for (entry, value) in result.as_slice().iter().enumerate() {
        Representation::validate(*value).map_err(|_| {
            let row = entry % result.nrows();
            let column = entry / result.nrows();
            failure(crate::preparation::kernel_entry_error::<R>(
                Error::new(
                    ErrorKind::Overflow,
                    "matrix product overflowed the selected representation",
                ),
                "matrix multiplication",
                row * result.ncols() + column,
                &output.axes,
            ))
        })?;
    }
    ResidentStorage::native::<R>(context, &output.axes, |values| {
        for row in 0..result.nrows() {
            for column in 0..result.ncols() {
                values.push(result[(row, column)]);
            }
        }
        Ok(())
    })
}
/// Uses the established native dense product for admissible field representations.
pub(super) fn matrix_contraction(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Option<Result<crate::object::PreparedPrimitive>> {
    if output.storage != crate::object::Storage::Dense
        || inputs
            .iter()
            .any(|input| input.storage != crate::object::Storage::Dense)
    {
        return None;
    }
    macro_rules! select{($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return Some(if output.axes.len() == 1 {native_action::<$r>(output,inputs)} else {native_product::<$r>(output,inputs)});})*};}
    select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
    None
}
fn native_product<R: Field>(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<crate::object::PreparedPrimitive> {
    let metadata = output.clone();
    let input_entries = crate::domain::validate_axes(&inputs[0].axes)?
        .checked_add(crate::domain::validate_axes(&inputs[1].axes)?)
        .and_then(|n| n.checked_add(crate::domain::validate_axes(&output.axes).ok()?))
        .and_then(|n| n.checked_mul(std::mem::size_of::<R>()))
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "matrix product workspace overflow"))?;
    let output_count = crate::domain::validate_axes(&output.axes)?;
    let inner = inputs[0].axes[1].len();
    Ok(Box::new(move |context, inputs| {
        if output_count == 0 || inner == 0 {
            return ResidentStorage::native_with_matching_layout::<R>(
                context,
                &metadata.axes,
                &inputs[0].storage,
                |values| {
                    values.resize(output_count, R::storage_default());
                    Ok(())
                },
            );
        }
        // Row-major A and B are native column-major Aᵀ and Bᵀ borrows.
        // Cᵀ=BᵀAᵀ writes directly into the admitted row-major result; no
        // input packing, backend output allocation, or publication copy occurs.
        let left_values = inputs[0].storage.read::<R>(context)?;
        let right_values = inputs[1].storage.read::<R>(context)?;
        if let (Some(left), Some(right)) = (left_values.contiguous(), right_values.contiguous()) {
            let rows = metadata.axes[0].len();
            let columns = metadata.axes[1].len();
            return ResidentStorage::native_with_matching_layout::<R>(
                context,
                &metadata.axes,
                &inputs[0].storage,
                |values| {
                    values.resize(output_count, R::storage_default());
                    let left_transposed = DMatrixView::from_slice(left, inner, rows);
                    let right_transposed = DMatrixView::from_slice(right, columns, inner);
                    let mut result_transposed = DMatrixViewMut::from_slice(values, columns, rows);
                    right_transposed.mul_to(&left_transposed, &mut result_transposed);
                    if !values
                        .iter()
                        .fold(true, |valid, value| valid & value.storage_is_finite())
                    {
                        let entry = values
                            .iter()
                            .position(|value| !value.storage_is_finite())
                            .expect("failed native product finite reduction");
                        return Err(failure(crate::preparation::kernel_entry_error::<R>(
                            Error::new(
                                ErrorKind::Overflow,
                                "matrix product overflowed the selected representation",
                            ),
                            "matrix multiplication",
                            entry,
                            &metadata.axes,
                        )));
                    }
                    Ok(())
                },
            );
        }
        let _workspace = crate::preparation::host_allocation(context, input_entries, || Ok(()))?;
        let left = matrix::<R>(context, inputs[0])?;
        let right = matrix::<R>(context, inputs[1])?;
        let result = left * right;
        publish::<R>(context, &metadata, result)
    }))
}

/// An ordinary dense row-major owner can be borrowed as a transposed
/// column-major view. The native matrix action writes directly into the admitted
/// result, avoiding matrix packing and any second numerical allocation.
fn native_action<R: Field>(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<crate::object::PreparedPrimitive> {
    let metadata = output.clone();
    let rows = output.axes[0].len();
    let inner = inputs[0].axes[1].len();
    let workspace = crate::domain::validate_axes(&inputs[0].axes)?
        .checked_add(inner)
        .and_then(|n| n.checked_add(rows))
        .and_then(|n| n.checked_mul(std::mem::size_of::<R>()))
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "matrix action workspace overflow"))?;
    Ok(Box::new(move |context, inputs| {
        let a = inputs[0].storage.read::<R>(context)?;
        let b = inputs[1].storage.read::<R>(context)?;
        if let (Some(a), Some(b)) = (a.contiguous(), b.contiguous()) {
            return ResidentStorage::native_with_matching_layout::<R>(
                context,
                &metadata.axes,
                &inputs[1].storage,
                |values| {
                    values.resize(rows, R::storage_default());
                    if inner != 0 && rows != 0 {
                        let transposed = DMatrixView::from_slice(a, inner, rows);
                        let right = DVectorView::from_slice(b, inner);
                        let mut result = DVectorViewMut::from_slice(values, rows);
                        transposed.tr_mul_to(&right, &mut result);
                    }
                    if !values
                        .iter()
                        .fold(true, |valid, value| valid & value.storage_is_finite())
                    {
                        let entry = values
                            .iter()
                            .position(|value| !value.storage_is_finite())
                            .expect("failed matrix-action finite reduction");
                        return Err(failure(crate::preparation::kernel_entry_error::<R>(
                            Error::new(
                                ErrorKind::Overflow,
                                "matrix action overflowed the selected representation",
                            ),
                            "matrix-vector multiplication",
                            entry,
                            &metadata.axes,
                        )));
                    }
                    Ok(())
                },
            );
        }
        let _workspace = crate::preparation::host_allocation(context, workspace, || Ok(()))?;
        let result = matrix::<R>(context, inputs[0])? * matrix::<R>(context, inputs[1])?;
        publish::<R>(context, &metadata, result)
    }))
}
