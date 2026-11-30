use super::{BackendDiagnostic, BackendStatus, DeviceId, GpuInfo};
use cudarc::driver::{result, sys};

/// Preserves query failures instead of collapsing missing drivers into zero GPUs.
pub(super) fn inspect() -> (BackendStatus, Vec<GpuInfo>) {
    match std::panic::catch_unwind(inspect_driver) {
        Ok(report) => report,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("unrecognized driver panic");
            (
                BackendStatus::Unavailable(BackendDiagnostic::DriverFailure(message.to_owned())),
                Vec::new(),
            )
        }
    }
}

/// Some dynamically loaded driver symbols report absence through an upstream
/// panic. The outer inspection boundary converts those into diagnostic facts.
fn inspect_driver() -> (BackendStatus, Vec<GpuInfo>) {
    // SAFETY: cudarc's probe only attempts to load the driver library; no driver
    // symbol is called before successful presence detection.
    if !unsafe { sys::is_culib_present() } {
        return (
            BackendStatus::Unavailable(BackendDiagnostic::DriverUnavailable),
            Vec::new(),
        );
    }
    let query = || -> std::result::Result<Vec<GpuInfo>, result::DriverError> {
        result::init()?;
        let mut driver_api_version = 0;
        // SAFETY: valid out-pointer, after successful driver initialization.
        unsafe {
            sys::cuDriverGetVersion(&mut driver_api_version).result()?;
        }
        (0..result::device::get_count()?)
            .map(|ordinal| {
                let device = result::device::get(ordinal)?;
                let uuid = result::device::get_uuid(device)?;
                // SAFETY: device came from this initialized driver's device query.
                let (memory_bytes, major, minor) = unsafe {
                    (
                        result::device::total_mem(device)?,
                        result::device::get_attribute(
                            device,
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        )?,
                        result::device::get_attribute(
                            device,
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        )?,
                    )
                };
                Ok(GpuInfo {
                    id: DeviceId::Cuda(uuid.bytes.map(|byte| byte as u8)),
                    name: result::device::get_name(device)?,
                    memory_bytes,
                    compute_capability: (major as u32, minor as u32),
                    driver_api_version,
                    ordinal: ordinal as usize,
                })
            })
            .collect()
    };
    match query() {
        Ok(gpus) if gpus.is_empty() => (
            BackendStatus::Unavailable(BackendDiagnostic::NoDevice),
            gpus,
        ),
        Ok(gpus) => (BackendStatus::Detected, gpus),
        Err(error) => (
            BackendStatus::Unavailable(if error.0 == sys::CUresult::CUDA_ERROR_NO_DEVICE {
                BackendDiagnostic::NoDevice
            } else {
                BackendDiagnostic::DriverFailure(error.to_string())
            }),
            Vec::new(),
        ),
    }
}
