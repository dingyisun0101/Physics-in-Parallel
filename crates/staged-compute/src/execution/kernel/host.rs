//! Scoped, budgeted CPU ownership; numerical policy stays with the primitive.
use crate::{Error, HostAllocation, KernelContext, Phase, Result};

impl KernelContext<'_> {
    /// Runs borrowed, precompiled Rust jobs in CubeCL's existing CPU pool.
    ///
    /// Jobs finish before this method returns, including during unwinding.
    /// Nested native scopes execute inline. Pool use holds the backend arena
    /// through completion; caller-only `host`/`host_mut` need no arena lock.
    /// Numerical partitioning, grain and scalar specialization belong to the
    /// operation author. Panics propagate to the enclosing checked operation.
    ///
    /// A job cannot borrow a temporary created inside the scope body:
    /// ```compile_fail
    /// use staged_compute::KernelContext;
    /// fn invalid(context: &KernelContext<'_>) {
    ///     context.cpu_scope(|scope| {
    ///         let mut temporary = vec![0_u32];
    ///         scope.spawn(|| temporary[0] = 1);
    ///     }).unwrap();
    /// }
    /// ```
    #[cfg(feature = "cpu")]
    pub fn cpu_scope<'env, F, R>(&self, operation: F) -> Result<R>
    where
        F: for<'scope> FnOnce(&'scope crate::CpuScope<'scope, 'env>) -> R,
    {
        self.require_arena();
        cubecl::cpu::native::scope(|scope| {
            if scope.capacity() > self.context.resources().capacity() {
                return Err(Error::new(
                    Phase::Resource,
                    "CPU pool exceeds the admitted allocation",
                ));
            }
            Ok(operation(scope))
        })
    }

    /// Reserves native CPU payload before running its deferred initializer.
    ///
    /// The owning primitive must declare all owned numerical payload bytes and
    /// return independent data, as for `Value` snapshots. The closure runs only
    /// after admission succeeds. Errors and panics release the reservation.
    /// No CubeCL launch, transfer or second worker pool is introduced.
    #[cfg(feature = "cpu")]
    pub fn allocate_host<T>(
        &self,
        bytes: usize,
        initialize: impl FnOnce() -> Result<T>,
    ) -> Result<HostAllocation<T>> {
        let reservation = self.context.inner.memory.reserve(bytes)?;
        Ok(HostAllocation {
            owner: self.context.identity(),
            value: initialize()?,
            bytes,
            _reservation: reservation,
            _lease: self.context.inner._lease.clone(),
        })
    }

    /// Borrows native CPU data after checking its owning context.
    pub fn host<'value, T>(&self, allocation: &'value HostAllocation<T>) -> Result<&'value T> {
        self.validate_host(allocation.owner)?;
        Ok(&allocation.value)
    }

    /// Exclusively borrows native CPU data without a copy or device submission.
    pub fn host_mut<'value, T>(
        &self,
        allocation: &'value mut HostAllocation<T>,
    ) -> Result<&'value mut T> {
        self.validate_host(allocation.owner)?;
        Ok(&mut allocation.value)
    }

    /// Rejects cross-context CPU allocations before exposing owned numerical data.
    fn validate_host(&self, owner: usize) -> Result<()> {
        if owner != self.context.identity() {
            return Err(Error::new(
                Phase::Execution,
                "CPU allocation belongs to another context",
            ));
        }
        Ok(())
    }
}
