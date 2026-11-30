//! One-time requirement resolution and reusable lowered plans.
mod bindings;
mod plan;
pub use bindings::{Bindings, Requirements};
pub(crate) use plan::NodePlan;
pub use plan::{PrepareContext, Prepared};
