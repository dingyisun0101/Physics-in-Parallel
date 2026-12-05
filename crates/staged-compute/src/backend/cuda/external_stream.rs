//! One lazily owned CUDA-library stream in CubeCL's existing primary context.
use crate::{Error, Phase, Result};
use cudarc::driver::{result, sys};

/// Native pointers are stored opaquely; a backend mutex serializes every use.
pub(super) struct ExternalStream {
    device: i32,
    context: usize,
    stream: usize,
}
/// Restores the calling thread's previous current context on every exit.
struct Current(Option<sys::CUcontext>);
impl Drop for Current {
    fn drop(&mut self) {
        // SAFETY: the saved context was borrowed from this same calling thread.
        // Restoring null explicitly restores the absence of a current context.
        let _ = unsafe { result::ctx::set_current(self.0.unwrap_or(std::ptr::null_mut())) };
    }
}
impl ExternalStream {
    /// Retains CubeCL's primary context; the stream creates no second allocator or pool.
    pub(super) fn new(ordinal: usize) -> Result<Self> {
        let device =
            i32::try_from(ordinal).map_err(|error| Error::caused_by(Phase::Backend, error))?;
        let device =
            result::device::get(device).map_err(|error| Error::caused_by(Phase::Backend, error))?;
        let previous = Current(
            result::ctx::get_current().map_err(|error| Error::caused_by(Phase::Backend, error))?,
        );
        // SAFETY: the backend selected this valid ordinal and already initialized
        // its primary context through CubeCL; retaining it shares that context.
        let context = unsafe { result::primary_ctx::retain(device) }
            .map_err(|error| Error::caused_by(Phase::Backend, error))?;
        if let Err(error) = unsafe { result::ctx::set_current(context) } {
            unsafe { result::primary_ctx::release(device) }.ok();
            return Err(Error::caused_by(Phase::Backend, error));
        }
        let stream = match result::stream::create(result::stream::StreamKind::NonBlocking) {
            Ok(stream) => stream,
            Err(error) => {
                unsafe { result::primary_ctx::release(device) }.ok();
                return Err(Error::caused_by(Phase::Backend, error));
            }
        };
        drop(previous);
        Ok(Self {
            device,
            context: context as usize,
            stream: stream as usize,
        })
    }
    /// Checks completion even if a provider returns an error or panics.
    pub(super) fn execute<T>(&self, operation: impl FnOnce(usize) -> Result<T>) -> Result<T> {
        let previous = Current(
            result::ctx::get_current().map_err(|error| Error::caused_by(Phase::Backend, error))?,
        );
        // SAFETY: this retained context/stream outlives the mutex-held callback.
        unsafe { result::ctx::set_current(self.context as sys::CUcontext) }
            .map_err(|error| Error::caused_by(Phase::Backend, error))?;
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(self.stream)));
        let completion = unsafe { result::stream::synchronize(self.stream as sys::CUstream) }
            .map_err(|error| Error::caused_by(Phase::Backend, error));
        drop(previous);
        match result {
            Ok(value) => {
                completion?;
                value
            }
            Err(panic) => {
                completion?;
                let message = panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic.downcast_ref::<&str>().copied())
                    .unwrap_or("unknown external-library panic");
                Err(Error::new(
                    Phase::Backend,
                    format!("CUDA library provider failed: {message}"),
                ))
            }
        }
    }
}
impl Drop for ExternalStream {
    fn drop(&mut self) {
        let previous = Current(result::ctx::get_current().ok().flatten());
        // SAFETY: backend lifetime retains these resources until all scopes end.
        unsafe {
            let _ = result::ctx::set_current(self.context as sys::CUcontext);
            let _ = result::stream::synchronize(self.stream as sys::CUstream);
            let _ = result::stream::destroy(self.stream as sys::CUstream);
            let _ = result::primary_ctx::release(self.device);
        }
        drop(previous);
    }
}
