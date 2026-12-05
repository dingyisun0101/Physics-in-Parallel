//! Small checked status reads publish large vendor results without host snapshots.
use super::device::DeviceElement;
use crate::{
    Error, ErrorKind,
    preparation::{diagnostic::at_local_entry, general::failure},
};
use cubecl::prelude::*;
use staged_compute::{Buffer, BufferAccess, KernelContext};
/// Checks every native real component; complex values use two consecutive components.
#[cube(launch)]
fn finite<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    failure: &mut [Atomic<u32>],
) {
    if ABSOLUTE_POS < source.len() {
        let value = source[ABSOLUTE_POS];
        if value.is_nan() || value.is_inf() {
            failure[0].fetch_min(ABSOLUTE_POS as u32);
        }
    }
}
/// Rejects the first nonfinite mathematical entry before an owner is made public.
pub(crate) fn check<
    R: DeviceElement + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
>(
    context: &KernelContext<'_>,
    source: &Buffer,
    axes: &[crate::domain::Axis],
    complex: bool,
    operation: &str,
) -> staged_compute::Result<()> {
    let components = source.byte_len() / size_of::<R>();
    if components == 0 {
        return Ok(());
    }
    let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
    // SAFETY: the source contains exactly the registered native components;
    // status is private, initialized, and its only element is accessed atomically.
    unsafe {
        context.launch_access(
            &[
                BufferAccess::read(source, 0..source.byte_len()),
                BufferAccess::modify(&status, 0..4),
            ],
            |client, handles| {
                finite::launch::<R>(
                    client,
                    CubeCount::Static(components.div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(handles[0].clone(), components),
                    BufferArg::from_raw_parts(handles[1].clone(), 1),
                );
                Ok(())
            },
        )?;
    }
    let status = context.read(&status)?;
    let entry = u32::from_ne_bytes(status[..4].try_into().unwrap());
    if entry != u32::MAX {
        return Err(failure(at_local_entry::<R>(
            Error::new(
                ErrorKind::Overflow,
                format!("{operation} produced a nonfinite component"),
            ),
            operation,
            entry as usize / if complex { 2 } else { 1 },
            axes,
        )));
    }
    Ok(())
}

/// Initializes a private native-component buffer entirely on the device.
#[cube(launch)]
fn fill_zero<F: Float + CubePrimitive<WithScalar<bool> = bool>>(output: &mut [F]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = F::new(0.0_f32);
    }
}
/// Every field's positive-zero additive identity consists of zero components.
pub(super) fn zero<
    R: DeviceElement + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
>(
    context: &KernelContext<'_>,
    output: &Buffer,
) -> staged_compute::Result<()> {
    let length = output.byte_len() / size_of::<R>();
    if length == 0 {
        return Ok(());
    }
    // SAFETY: the complete private output contains exactly these real components.
    unsafe {
        context.launch_access(
            &[BufferAccess::overwrite(output, 0..output.byte_len())],
            |client, handles| {
                fill_zero::launch::<R>(
                    client,
                    CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(handles[0].clone(), length),
                );
                Ok(())
            },
        )?;
    }
    Ok(())
}
