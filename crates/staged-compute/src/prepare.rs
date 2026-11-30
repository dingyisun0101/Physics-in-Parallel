//! One-time requirement resolution and reusable lowered plans.
mod bindings;
mod placement;
mod plan;
mod stateful;
pub use bindings::{Bindings, Requirements};
pub use placement::{
    DeviceCapabilities, ExecutionProfile, ImplementationEstimate, PlacementReport, ScalarFormat,
};
pub(crate) use plan::NodePlan;
pub use plan::{PrepareContext, Prepared};
pub use stateful::PreparedState;
