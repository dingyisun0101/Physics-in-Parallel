//! Mathematical definitions retain identity and reconstruct their own observation roles.
mod contract;
#[cfg(all(test, feature = "cpu"))]
mod proofs;
pub use contract::MathematicalObject;
pub(crate) use contract::{NumericalObservation, Sealed};
