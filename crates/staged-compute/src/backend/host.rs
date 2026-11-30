use super::buffer::Reservation;
use crate::ResourceLease;
use std::sync::Arc;

/// Independently owned CPU data charged to the context's resident payload budget.
///
/// This is an operation-author tool, independent of mathematical representation.
/// Its admission lease and reservation survive the creating context. Cloning is
/// deliberately absent: a new initialized object must own a new allocation.
/// The declared byte count covers owned numerical payload, not allocator overhead.
pub struct HostAllocation<T> {
    /// ExecutionContext identity checked before operation-author access.
    pub(crate) owner: usize,
    /// Owned CPU value; mutation uses an exclusive Rust borrow.
    pub(crate) value: T,
    /// Logical payload charged by the owning primitive, including nested arrays.
    pub(crate) bytes: usize,
    /// Reservation released only after the owned value drops.
    pub(crate) _reservation: Reservation,
    /// External admission remains active while this CPU value exists.
    pub(crate) _lease: Option<Arc<dyn ResourceLease>>,
}
impl<T> HostAllocation<T> {
    /// Returns the logical resident payload declared by the owning primitive.
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}
