//! Scoped-thread lifetime grammar and bounded dispatch to the shared worker pool.
use super::{NativeTask, state::State};
use crate::compute::threadpool::Threadpool;
use std::{
    cell::Cell,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Serializes outer native callers, rather than allocating a pool per caller.
static CALLER: Mutex<()> = Mutex::new(());
thread_local! { static ACTIVE: Cell<bool> = const { Cell::new(false) }; }

/// Whether the current thread is executing a native scope body or job.
pub fn is_active() -> bool {
    ACTIVE.with(Cell::get)
}

/// Restores recursion state on every return and panic.
pub(super) struct Active(bool);
impl Active {
    pub(super) fn enter() -> Self {
        Self(ACTIVE.with(|active| active.replace(true)))
    }
}
impl Drop for Active {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(self.0));
    }
}

/// Jobs may borrow for `'scope`, but cannot escape or shorten that lifetime.
pub struct Scope<'scope, 'env: 'scope> {
    state: Arc<State>,
    next: AtomicUsize,
    capacity: usize,
    excluded_worker: usize,
    _scope: PhantomData<&'scope mut &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}
impl<'scope, 'env> Scope<'scope, 'env> {
    /// Maximum simultaneous native participants, including the caller.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Submits a borrowed job; every capacity-th job runs on the caller.
    /// Nested scopes and single-CPU scopes run all jobs inline.
    pub fn spawn<F>(&'scope self, job: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        let ticket = self.state.ticket();
        // SAFETY: the enclosing scope drains all tickets before leaving 'env.
        let mut task = unsafe { NativeTask::new(job, ticket) };
        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.capacity;
        if index + 1 == self.capacity {
            task.compute();
        } else {
            Threadpool::get()
                .lock()
                .send_native(index, self.excluded_worker, task);
        }
    }
}

/// Runs precompiled Rust work without another executor or JIT compilation.
///
/// All jobs complete before return, including when the body or a worker panics.
/// The first worker panic is propagated after draining; a body panic takes
/// precedence. Recursive scopes execute inline to avoid worker starvation.
pub fn scope<'env, F, R>(body: F) -> R
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
{
    let nested = is_active();
    let _caller = (!nested).then(|| {
        CALLER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    let (capacity, excluded_worker) = if nested {
        (1, 0)
    } else {
        Threadpool::get().lock().native_layout()
    };
    let state = State::new();
    let scope = Scope {
        state: Arc::clone(&state),
        next: AtomicUsize::new(0),
        capacity,
        excluded_worker,
        _scope: PhantomData,
        _env: PhantomData,
    };
    // Declared after Scope: drain before its fields or borrowed identity leave.
    let _drain = state.drain_guard();
    let result = {
        let _active = Active::enter();
        catch_unwind(AssertUnwindSafe(|| {
            // This guard leaves before scope cleanup on both return and unwind.
            let _body_ticket = state.ticket();
            body(&scope)
        }))
    };
    state.wait();
    let mut panics = std::mem::take(
        &mut *state
            .panics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    match result {
        Err(payload) => {
            drop(panics);
            resume_unwind(payload)
        }
        Ok(value) => {
            if !panics.is_empty() {
                let payload = panics.remove(0);
                drop(panics);
                resume_unwind(payload);
            }
            value
        }
    }
}
