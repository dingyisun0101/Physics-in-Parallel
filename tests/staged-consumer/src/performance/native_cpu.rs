//! Primitive-owned native CPU lowering; compute supplies storage and scoped jobs.
mod data;
mod kernel;
mod parallel;
pub(super) use data::NativeData;
