//! Fourier transforms preserve component precision and require explicit normalization.
mod backend;
mod definition;
mod native;
pub use native::{
    ForwardFourierWorkspace, FourierNormalization, FourierReal, InverseFourierWorkspace,
    NativeRealFourierPlan,
};

#[cfg(feature = "cuda")]
mod cuda;

mod operation_completion;
