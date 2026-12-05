//! Lifetime constraints are checked beside resident integer values, with scalar diagnostics.
use super::super::{
    addressing::position,
    device::{self, DeviceElement},
};
use crate::{
    Error, ErrorKind,
    preparation::{
        diagnostic::at_local_entry,
        general::failure,
        runtime::ResidentStorage,
        value::{ObjectMetadata, ResidentValue},
    },
    scalar::IntegerBounds,
};
use cubecl::prelude::*;
use staged_compute::{BufferAccess, KernelContext};
#[cube(launch)]
fn check<I: Int + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[I],
    mapping: &[u32],
    status: &mut [Atomic<u32>],
    minimum: InputScalar,
    maximum: InputScalar,
    #[comptime] length: usize,
) {
    if ABSOLUTE_POS < comptime!(length) {
        let value = source[position(mapping, ABSOLUTE_POS)];
        if value < minimum.get::<I>() || value > maximum.get::<I>() {
            status[0].fetch_min(ABSOLUTE_POS as u32);
        }
    }
}
/// Absence denotes a representation without a native CUDA integer checker.
pub(in crate::preparation) fn validate(
    context: &KernelContext<'_>,
    storage: &ResidentStorage,
    metadata: &ObjectMetadata,
    bounds: IntegerBounds,
) -> Option<staged_compute::Result<()>> {
    storage.payload.device_read()?;
    fn typed<
        R: DeviceElement,
        I: DeviceElement + Int + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
    >(
        context: &KernelContext<'_>,
        storage: &ResidentStorage,
        metadata: &ObjectMetadata,
        bounds: IntegerBounds,
    ) -> staged_compute::Result<()> {
        let (minimum, maximum) = bounds.endpoint_literals();
        let minimum = I::parse_literal(&minimum).map_err(failure)?;
        let maximum = I::parse_literal(&maximum).map_err(failure)?;
        context.on_target(staged_compute::ExecutionTarget::Gpu, |context| {
            let value = ResidentValue {
                metadata: metadata.clone(),
                storage: storage.alias(),
            };
            let (source, mapping) = device::input::<R>(context, &value)?;
            let length = storage.payload.len();
            if length == 0 {
                return Ok(());
            }
            if length >= u32::MAX as usize {
                return Err(staged_compute::Error::new(
                    staged_compute::Phase::Backend,
                    "integer lifetime checker exceeds the supported CUDA entry range",
                ));
            }
            let mapping = context.upload(u32::as_bytes(&mapping))?;
            let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
            // SAFETY: registration preserves integer bit width; both bound literals
            // fit this representation. Checked layout descriptors address every
            // logical entry and only the private status word is modified.
            unsafe {
                context.launch_access(
                    &[
                        BufferAccess::read(&source, 0..source.byte_len()),
                        BufferAccess::read(&mapping, 0..mapping.byte_len()),
                        BufferAccess::modify(&status, 0..4),
                    ],
                    |client, handles| {
                        check::launch::<I>(
                            client,
                            CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                source.byte_len() / size_of::<I>(),
                            ),
                            BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[2].clone(), 1),
                            InputScalar::new(minimum, I::elem_type_native()),
                            InputScalar::new(maximum, I::elem_type_native()),
                            length,
                        );
                        Ok(())
                    },
                )?;
            }
            let bytes = context.read(&status)?;
            let entry = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            if entry != u32::MAX {
                return Err(failure(at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        format!("value violates fixed lifetime bounds {bounds:?}"),
                    ),
                    "integer lifetime bounds validation",
                    entry as usize,
                    &metadata.axes,
                )));
            }
            Ok(())
        })
    }
    macro_rules! native {($($r:ty=>$i:ty),*)=>{$(if metadata.representation==std::any::type_name::<$r>() {return Some(typed::<$r,$i>(context,storage,metadata,bounds));})*};}
    native!(i8=>i8,i16=>i16,i32=>i32,i64=>i64,isize=>i64,u8=>u8,u16=>u16,u32=>u32,u64=>u64,usize=>u64);
    None
}
