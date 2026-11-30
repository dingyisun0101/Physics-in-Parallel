//! Resource lifetime, budget enforcement and context ownership checks.
mod buffer;
mod host;
mod native_pool;

/// Zero-data admission guard whose weak reference exposes its actual lifetime.
struct Admission;
impl staged_compute::ResourceLease for Admission {}
