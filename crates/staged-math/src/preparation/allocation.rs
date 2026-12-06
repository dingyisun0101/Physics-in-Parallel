//! Shared resource admission; mathematical kernels remain in their owning layer.
/// Reserves CPU workspace without making definition-only algorithm use require a runtime.
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) fn host_allocation<T>(
    context: &staged_compute::KernelContext<'_>,
    bytes: usize,
    instantiate: impl FnOnce() -> staged_compute::Result<T>,
) -> staged_compute::Result<staged_compute::HostAllocation<T>> {
    #[cfg(feature = "cpu")]
    {
        context.allocate_host(bytes, instantiate)
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (context, bytes, instantiate);
        Err(staged_compute::Error::new(
            staged_compute::Phase::Backend,
            "native mathematical algorithms require the cpu feature",
        ))
    }
}
