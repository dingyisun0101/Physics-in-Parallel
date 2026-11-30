//! Resource-scoped execution, live instances and independent observations.
mod configuration;
mod context;
mod instance;
mod kernel;
mod observation;
mod stateful;
mod target;
#[cfg(test)]
mod tests;
mod value;
mod verification;
pub use configuration::{ExecutionContextBuilder, ExecutionMode, ExecutionReport, TransferReport};
pub use context::ExecutionContext;
pub use instance::Instance;
pub use kernel::{BufferAccess, BufferAccessMode, KernelContext};
pub use observation::{Observation, ObservationExecution};
pub use stateful::StatefulInstance;
pub use target::ExecutionTarget;
pub use value::{Host, Value};
pub use verification::{DeviceVerification, VerificationReport};
