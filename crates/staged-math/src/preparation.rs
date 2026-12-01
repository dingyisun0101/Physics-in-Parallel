//! Shared first-binding compiler and lifecycle, independent of public math layers.
mod bounds;
mod compiled;
mod diagnostic;
mod element;
mod layout;
mod plan;
mod runtime;
pub(crate) mod value;
pub use plan::{BindingReport, ObjectBinding};
pub(crate) use plan::{PreparedObject, execution_error};
