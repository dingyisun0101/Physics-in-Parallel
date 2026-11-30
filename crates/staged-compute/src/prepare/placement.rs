//! Backend-independent capability, cost and placement contracts.
mod capabilities;
mod profile;
mod selection;
pub use profile::{
    DeviceCapabilities, ExecutionProfile, ImplementationEstimate, PlacementReport, ScalarFormat,
};
pub(super) use selection::select;
