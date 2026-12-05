//! Library handles retain the primary context they belong to, independent of plans.
use cudarc::driver::{result, sys};
use staged_compute::{Error, Phase, Result};
/// An opaque native handle has one destructor and one retained primary context.
/// A prepared provider's mutex serializes use; pointers never become public.
pub(crate) struct Handle {
    pub(crate) value: usize,
    context: usize,
    device: i32,
    destroy: unsafe fn(usize),
}
impl Handle {
    /// Called only inside the compute-owned CUDA access scope.
    pub(crate) fn new(
        create: impl FnOnce() -> Result<usize>,
        destroy: unsafe fn(usize),
    ) -> Result<Self> {
        let mut device = 0;
        // SAFETY: launch_cuda_access established an initialized current context.
        unsafe { sys::cuCtxGetDevice(&mut device) }
            .result()
            .map_err(|error| Error::caused_by(Phase::Backend, error))?;
        let context = unsafe { result::primary_ctx::retain(device) }
            .map_err(|error| Error::caused_by(Phase::Backend, error))?;
        match create() {
            Ok(value) => Ok(Self {
                value,
                context: context as usize,
                device,
                destroy,
            }),
            Err(error) => {
                unsafe { result::primary_ctx::release(device) }.ok();
                Err(error)
            }
        }
    }
    /// Prevents reuse of a cached handle in another admitted CUDA context.
    pub(crate) fn is_current(&self) -> Result<bool> {
        Ok(result::ctx::get_current()
            .map_err(|error| Error::caused_by(Phase::Backend, error))?
            .is_some_and(|current| current as usize == self.context))
    }
}
impl Drop for Handle {
    fn drop(&mut self) {
        let previous = result::ctx::get_current().ok().flatten();
        // SAFETY: this handle retained its primary context at creation. Its
        // provider mutex and compute's completion scope exclude pending use.
        unsafe {
            if result::ctx::set_current(self.context as _).is_ok() {
                (self.destroy)(self.value);
            }
            let _ = result::ctx::set_current(previous.unwrap_or(std::ptr::null_mut()));
            let _ = result::primary_ctx::release(self.device);
        }
    }
}
/// Converts a vendor failure without losing its numerical operation's stage.
pub(crate) fn backend(error: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::caused_by(Phase::Backend, error)
}
