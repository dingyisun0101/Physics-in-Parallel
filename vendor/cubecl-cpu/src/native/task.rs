//! Lifetime-erased queue entry, drained before its scope can return.
use super::{scope::Active, state::Ticket};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Private queue payload; it cannot be cloned or detached by a caller.
pub(crate) struct NativeTask {
    // Field order matters: captured borrows are dropped before completion.
    work: Option<Box<dyn FnOnce() + Send + 'static>>,
    ticket: Ticket,
}
impl NativeTask {
    /// The scope, not the queue, proves that borrowed jobs finish before return.
    pub(super) unsafe fn new<'scope>(work: impl FnOnce() + Send + 'scope, ticket: Ticket) -> Self {
        let work: Box<dyn FnOnce() + Send + 'scope> = Box::new(work);
        // SAFETY: scope::scope waits for this ticket on every return/unwind path.
        // The ticket is released only after the closure and its captures drop.
        let work = unsafe {
            std::mem::transmute::<
                Box<dyn FnOnce() + Send + 'scope>,
                Box<dyn FnOnce() + Send + 'static>,
            >(work)
        };
        Self {
            work: Some(work),
            ticket,
        }
    }
    /// Captures panics without killing a worker or abandoning sibling jobs.
    pub(crate) fn compute(&mut self) {
        if let Some(work) = self.work.take() {
            let _active = Active::enter();
            if let Err(payload) = catch_unwind(AssertUnwindSafe(work)) {
                self.ticket
                    .0
                    .panics
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(payload);
            }
        }
    }
}
impl Drop for NativeTask {
    fn drop(&mut self) {
        // A disconnected queue must not discard a borrowed job. Its owner runs
        // it synchronously, still catching panics, before releasing the ticket.
        self.compute();
    }
}
