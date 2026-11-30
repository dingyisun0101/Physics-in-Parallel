//! Opt-in equal-kernel and native CPU measurements. See docs/contract.md.
mod diagnostic;
mod kernel;
mod measurement;
mod native;
mod native_cpu;
mod native_run;
mod run;
mod state;
#[cfg(test)]
mod tests;
pub use run::run_performance;
