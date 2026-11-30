//! Application-owned bridge between Workflow admission and staged execution.

#[cfg(feature = "cuda")]
mod gpu;
mod unit;
pub use unit::run_workflow;
