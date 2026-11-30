//! Preserve JIT dependency tracking while sharing workers with scoped Rust jobs.
use crate::{
    compute::threadpool::{ThreadTask, compute_task::ComputeTask},
    native::NativeTask,
};

pub(super) enum QueuedTask {
    Jit(ComputeTask),
    Native(NativeTask),
}
impl ThreadTask for QueuedTask {
    fn is_ready(&self) -> bool {
        match self {
            Self::Jit(task) => task.is_ready(),
            Self::Native(_) => true,
        }
    }
}
impl QueuedTask {
    pub(super) fn compute(&mut self) {
        match self {
            Self::Jit(task) => task.compute(),
            Self::Native(task) => task.compute(),
        }
    }
}
