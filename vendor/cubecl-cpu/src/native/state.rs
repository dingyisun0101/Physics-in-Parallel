//! Completion accounting kept alive until every captured borrow has been dropped.
use std::{
    any::Any,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Panic payloads remain owned until all jobs have completed.
pub(super) type Panic = Box<dyn Any + Send + 'static>;

/// One scope, including its still-running body as the initial participant.
pub(super) struct State {
    pending: AtomicUsize,
    finished: Condvar,
    pub(super) panics: Mutex<Vec<Panic>>,
}
impl State {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: AtomicUsize::new(0),
            finished: Condvar::new(),
            panics: Mutex::new(Vec::new()),
        })
    }
    /// Install after the borrowed Scope so cleanup precedes its destruction.
    pub(super) fn drain_guard(self: &Arc<Self>) -> Drain {
        Drain(Arc::clone(self))
    }
    /// Count before a borrow is erased or submitted; overflow cannot wrap to zero.
    pub(super) fn ticket(self: &Arc<Self>) -> Ticket {
        self.pending
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("too many scoped CPU jobs");
        Ticket(Arc::clone(self))
    }
    pub(super) fn wait(&self) {
        if self.pending.load(Ordering::Acquire) == 0 {
            return;
        }
        // Short native jobs usually finish while the caller is submitting.
        // Avoid a park/wake relay that also lets the workers' handoff expire.
        // Longer work still parks rather than burning a CPU indefinitely.
        let start = std::time::Instant::now();
        while start.elapsed() < std::time::Duration::from_micros(100) {
            if self.pending.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut lock = self
            .panics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while self.pending.load(Ordering::Acquire) != 0 {
            lock = self
                .finished
                .wait(lock)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// A final lifetime backstop, including unexpected failures inside a wait.
pub(super) struct Drain(Arc<State>);
impl Drop for Drain {
    fn drop(&mut self) {
        if let Err(payload) =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.0.wait()))
        {
            // Never unwind out of cleanup while another thread may hold borrows.
            std::mem::forget(payload);
            std::process::abort();
        }
    }
}

/// Dropped after the job and all its captured values, even during unwinding.
pub(super) struct Ticket(pub(super) Arc<State>);
impl Drop for Ticket {
    fn drop(&mut self) {
        if self.0.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Pair the final notification with the waiter's mutex to avoid a
            // completion between its predicate check and parking.
            let _lock = self
                .0
                .panics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.0.finished.notify_all();
        }
    }
}
