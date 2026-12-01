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
use nalgebra::{ComplexField, DMatrix};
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
    let columns = value.metadata.axes[1].len();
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
                0,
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
pub(super) fn matrix_product(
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
    macro_rules! select{($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return Some(native_product::<$r>(output,inputs));})*};}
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
            return ResidentStorage::native::<R>(context, &metadata.axes, |values| {
                values.resize(output_count, R::parse_literal("0").map_err(failure)?);
                Ok(())
            });
        }
        let _workspace = crate::preparation::host_allocation(context, input_entries, || Ok(()))?;
        let left = matrix::<R>(context, inputs[0])?;
        let right = matrix::<R>(context, inputs[1])?;
        let result = left * right;
        publish::<R>(context, &metadata, result)
    }))
}
