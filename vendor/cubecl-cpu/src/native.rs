//! Scoped precompiled Rust jobs in the existing CubeCL CPU pool.
//!
//! No job may escape its scope. Panics drain submitted work before propagation.
//! Nested scopes execute inline. Callers own admission and must not concurrently
//! submit unrelated JIT work when reserving the entire CPU allocation.

mod scope;
mod state;
mod task;

pub use scope::{Scope, is_active, scope};
pub(crate) use task::NativeTask;
