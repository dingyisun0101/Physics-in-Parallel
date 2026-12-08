//! Mathematical domains, explicit result destinations and fixed native values.
//!
//! The default build contains scalar arithmetic only, with no execution runtime.
//! Optional layers provide deferred definitions, tensors and scientific tools.
//! Their supported operations and qualified execution paths are documented below.
#![doc = include_str!("../docs/DECLARATION.md")]
#![doc = include_str!("../docs/EFFECTS.md")]
#![doc = include_str!("../docs/NATIVE-PROOFS.md")]
#![doc = include_str!("../docs/TUTORIAL.md")]
#![doc = include_str!("../docs/HANDLE-INFERENCE.md")]

#[cfg(any(test, feature = "deferred"))]
mod destination;
pub mod domain;
mod error;
pub mod prelude;
pub mod scalar;

#[cfg(feature = "algorithms")]
pub mod algorithm;
#[cfg(feature = "deferred")]
pub mod execution;
#[cfg(feature = "formulations")]
pub mod formulation;
#[cfg(feature = "deferred")]
pub mod initialization;
#[cfg(feature = "deferred")]
pub mod input;
#[cfg(feature = "deferred")]
mod object;
#[cfg(feature = "deferred")]
mod preparation;
#[cfg(feature = "serde")]
pub mod serialization;
#[cfg(feature = "structures")]
pub mod structure;
#[cfg(feature = "tensor")]
pub mod tensor;

#[cfg(any(test, feature = "deferred"))]
pub use destination::{
    CodomainDestination, MathematicalOperations, NewObject, PendingOperation, ThisObject,
};
#[cfg(any(test, feature = "deferred"))]
pub(crate) use destination::{ResultWriter, WriteResultTo};
#[cfg(any(test, feature = "deferred"))]
pub use error::OperationFailure;
pub use error::{Error, ErrorKind, Result};
