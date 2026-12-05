//! Scalar ownership, observations and lifecycle implementation boundaries.
mod cartesian;
mod consuming;
mod conversion;
mod definition;
mod embedding;
mod magnitude;
mod operations;
use super::{IntegerBounds, Representation, Scalar};
use crate::preparation::BindingReport;
use crate::{
    Result,
    execution::ExecutionContext,
    preparation::{
        InferredPreparedObject, execution_error,
        value::{NativeObservation, ObjectMetadata, ResidentValue},
    },
};
pub use definition::{PreparedScalar, ScalarObservation, ScalarState};
