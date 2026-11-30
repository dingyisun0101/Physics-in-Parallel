//! Opt-in equal-kernel and native CPU measurements. See docs/contract.md.
mod kernel;
mod measurement;
mod native;
mod native_run;
mod run;
mod state;
pub use run::run_performance;
