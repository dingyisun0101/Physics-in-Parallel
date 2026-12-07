//! Optional native dense linear algebra; backend types never cross this module.
mod snapshot;
mod triangular;
#[cfg(feature = "cpu")]
mod triangular_native;
use crate::preparation::{
    KernelElement as Element, kernel_failure as failure,
    runtime::ResidentStorage,
    value::{NativeSnapshot, ObjectMetadata, ResidentValue},
};
use crate::{
    Error, ErrorKind, Result,
    scalar::{ComplexValue, Representation},
};
use nalgebra::{
    ComplexField, DMatrix, Dyn, RealField,
    linalg::{Cholesky, ColPivQR, FullPivLU, SVD, Schur, SymmetricEigen},
};
pub(in crate::algorithm::linear_algebra) use snapshot::{
    ComponentPrimitive, FactorSolvePrimitive, FactorizePrimitive,
};
use staged_compute::{HostAllocation, KernelContext, Value};
use std::sync::Arc;
pub(super) use triangular::TriangularSolve;
#[cfg(feature = "cpu")]
mod matrix_profile;
mod native;
pub use native::FactorSummary;
pub(crate) use native::{
    FactorMetadata, FactorValue, Method, Piece, SolvePrimitive, component, factorize, solve,
};
use native::{Field, empty_component, finite, matrix, publish, scaled_norm};

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(feature = "structures")]
mod metric;
#[cfg(feature = "structures")]
pub(in crate::algorithm) use metric::{HermitianCongruence, MetricValidation};
