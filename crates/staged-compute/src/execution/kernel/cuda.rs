//! Scoped interoperability with established CUDA libraries over admitted buffers.
use crate::{BufferAccess, Error, ExecutionTarget, KernelContext, Phase, Result};
use cubecl_runtime::runtime::Runtime;

impl KernelContext<'_> {
    /// Executes a CUDA-library operation on managed buffer regions and an owned stream.
    /// Input producers finish before external access; external work finishes before
    /// return, including numerical errors and unwinding. No device data crosses the
    /// host boundary. Physical resources stay pinned for the entire callback.
    ///
    /// # Safety
    /// The caller must obey the declared byte regions, native layouts, bounds and
    /// alias rules. Device addresses and the stream are borrowed capabilities and
    /// must not escape. Every result/workspace allocation must already be admitted.
    pub unsafe fn launch_cuda_access<T>(
        &self,
        accesses: &[BufferAccess<'_>],
        launch: impl FnOnce(&[u64], usize) -> Result<T>,
    ) -> Result<T> {
        let gpu = self.context.inner.gpu.as_ref().ok_or_else(|| {
            Error::new(
                Phase::Backend,
                "CUDA library access requires an admitted GPU",
            )
        })?;
        self.on_target(ExecutionTarget::Gpu, |context| {
            let mut value = None;
            // SAFETY: the outer unsafe contract declares all external accesses;
            // launch_access checks context ownership and invalidates failed writes.
            unsafe {
                context.launch_access(accesses, |client, handles| {
                    let readable = handles.iter().zip(accesses).filter_map(|(handle, access)| {
                        (access.mode() != crate::BufferAccessMode::Overwrite).then_some(handle)
                    });
                    cubecl_environment::future::block_on(client.sync_buffers(readable))
                        .map_err(|error| Error::caused_by(Phase::Backend, error))?;
                    let resources = handles
                        .iter()
                        .map(|handle| {
                            client.get_resource::<<cubecl::cuda::CudaRuntime as Runtime>::Server>(
                                handle.clone(),
                            )
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(|error| Error::caused_by(Phase::Backend, error))?;
                    let addresses = resources
                        .iter()
                        .map(|resource| resource.resource().ptr)
                        .collect::<Vec<_>>();
                    value = Some(gpu.with_external_stream(|stream| launch(&addresses, stream))?);
                    Ok(())
                })?;
            }
            value
                .ok_or_else(|| Error::new(Phase::Backend, "CUDA library callback did not complete"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionContext, ExecutionMode};
    #[test]
    #[ignore = "requires explicit real CUDA qualification"]
    fn vendor_scope_uses_managed_addresses_and_restores_thread_context() {
        let context = ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .build()
            .unwrap();
        let before = cudarc::driver::result::ctx::get_current().unwrap();
        {
            let scope = KernelContext::new(&context, Vec::new(), ExecutionTarget::Gpu).unwrap();
            let source = scope.upload(&[0, 1, 127, 128, 255]).unwrap();
            let output = scope.allocate(5).unwrap();
            // SAFETY: source/output are disjoint five-byte native regions; all
            // accesses and the exact copy length are declared and remain scoped.
            unsafe {
                scope.launch_cuda_access(
                    &[
                        BufferAccess::read(&source, 0..5),
                        BufferAccess::overwrite(&output, 0..5),
                    ],
                    |addresses, stream| {
                        cudarc::driver::result::memcpy_dtod_async(
                            addresses[1],
                            addresses[0],
                            5,
                            stream as cudarc::driver::sys::CUstream,
                        )
                        .map_err(|error| Error::caused_by(Phase::Backend, error))
                    },
                )
            }
            .unwrap();
            assert_eq!(scope.read(&output).unwrap(), vec![0, 1, 127, 128, 255]);
        }
        assert_eq!(before, cudarc::driver::result::ctx::get_current().unwrap());
        assert_eq!(context.resident_bytes(), 0);
        let libraries = context.cuda_libraries();
        assert_eq!(libraries.len(), 4);
        assert!(
            libraries.iter().all(|library| library.available),
            "{libraries:?}"
        );
        assert!(ExecutionContext::cpu().unwrap().cuda_libraries().is_empty());
    }
}
