//! Application-owned bridge between Workflow admission and staged execution.

#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "math-workflow")]
mod math;
mod unit;
pub use unit::run_workflow;
