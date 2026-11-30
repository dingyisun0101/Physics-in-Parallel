#[cfg(feature = "cpu")]
use crate::ExecutionTarget;
use crate::{DeviceId, ExecutionContext, Phase, Result};

/// One backend's bounded allocation/transfer/compilation/execution/readback proof.
#[derive(Clone, Debug)]
pub struct DeviceVerification {
    /// Device actually exercised.
    pub device: DeviceId,
    /// Tested arithmetic contract; this is not a claim about all device features.
    pub operation: &'static str,
}

/// Successful basic checks for each runtime selected by this context.
#[derive(Clone, Debug)]
pub struct VerificationReport {
    /// Completed checks; any failed check instead returns an error with device context.
    pub devices: Vec<DeviceVerification>,
}

#[cfg(feature = "cpu")]
mod probe {
    use cubecl::prelude::*;
    /// Four integer lanes exercise compilation and actual writes without rounding.
    #[cube(launch)]
    fn increment(values: &mut [u32]) {
        if ABSOLUTE_POS < values.len() {
            values[ABSOLUTE_POS] += 1;
        }
    }
    pub(super) fn run(scope: &crate::KernelContext<'_>) -> crate::Result<()> {
        let initial = [1_u32, 7, 23, 41];
        let buffer = scope.upload(u32::as_bytes(&initial))?;
        // SAFETY: four guarded integer lanes, one independently owned buffer.
        unsafe {
            scope.launch(&[], &[&buffer], |client, _, outputs| {
                increment::launch(
                    client,
                    CubeCount::new_single(),
                    CubeDim::new_1d(4),
                    BufferArg::from_raw_parts(outputs[0].clone(), initial.len()),
                );
                Ok(())
            })?;
        }
        let observed = scope.read(&buffer)?;
        if u32::from_bytes(&observed) != [2, 8, 24, 42] {
            return Err(crate::Error::new(
                crate::Phase::Backend,
                "backend verification produced incorrect values",
            ));
        }
        Ok(())
    }
}

impl ExecutionContext {
    /// Runs bounded scratch work under accepted resources, without touching models.
    ///
    /// Confirms one integer kernel and its transfers for each selected runtime;
    /// preparation must still validate each model's representation and capabilities.
    pub fn verify(&self) -> Result<VerificationReport> {
        #[cfg(feature = "cpu")]
        {
            let devices = vec![(ExecutionTarget::Cpu, DeviceId::Cpu)];
            #[cfg(feature = "cuda")]
            let devices = if let Some(gpu) = &self.inner.gpu {
                vec![
                    (ExecutionTarget::Cpu, DeviceId::Cpu),
                    (ExecutionTarget::Gpu, gpu.info.id.clone()),
                ]
            } else {
                devices
            };
            let mut verified = Vec::new();
            for (target, device) in devices {
                self.scope_on(target, Phase::Backend, Vec::new(), probe::run)
                    .map_err(|error| error.in_operation(device.to_string()))?;
                verified.push(DeviceVerification {
                    device,
                    operation: "u32 increment, four lanes",
                });
            }
            Ok(VerificationReport { devices: verified })
        }
        #[cfg(not(feature = "cpu"))]
        {
            Err(crate::Error::new(
                Phase::Backend,
                "verification requires an execution backend",
            ))
        }
    }
}
