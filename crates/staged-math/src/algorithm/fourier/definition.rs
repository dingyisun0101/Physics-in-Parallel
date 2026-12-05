//! Fourier descriptors, ranked adapters and typed kernels have separate private scopes.
mod complex;
mod descriptor;
mod ranked;
mod real;
use super::{FourierNormalization, FourierReal, NativeRealFourierPlan};
use crate::{
    CodomainDestination, Error, ErrorKind, NewObject, Result, ResultWriter, ThisObject,
    domain::{Axis, Complex, DomainKind, DomainSet, Real},
    object::{BindingRelation, InferredDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelArithmetic, KernelElement, kernel_failure as failure,
        value::ObjectMetadata,
    },
    scalar::ComplexValue,
    tensor::{Tensor, TensorState, TensorUpdate},
};

use descriptor::{FourierDomains, FourierPrimitive, definition, ready, ready_for_destination};
use real::kernel;

mod buffers;
use buffers::{batch_shape, planning_memory_bytes, publish};

#[cfg(all(test, feature = "cuda"))]
mod cuda_measurement;
