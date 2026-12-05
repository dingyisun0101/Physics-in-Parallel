//! Full complex FFTs use RustFFT's planned native kernels without another worker pool.
use super::super::{FourierNormalization, native};
use crate::{Error, ErrorKind, Result, scalar::ComplexValue};
use std::sync::Arc;

/// Precision-erased planning boundary; every transform inside the plan has concrete R.
pub(in crate::algorithm::fourier) trait Plan<R>: Send + Sync {
    /// Required in-place scratch entries for the selected transform direction.
    fn scratch_length(&self, inverse: bool) -> usize;
    /// Performs one checked native transform; callers own exclusive signal and scratch buffers.
    fn transform(
        &self,
        values: &mut [ComplexValue<R>],
        scratch: &mut [ComplexValue<R>],
        normalization: FourierNormalization,
        inverse: bool,
    ) -> Result<()>;
}

/// Immutable CPU plans may be shared; mutable signals and scratch never are.
struct Backend<R: rustfft::FftNum> {
    /// Signal cardinality validated before planning.
    length: usize,
    /// The requested direction is fixed once; an unused inverse plan is not built.
    transform: Arc<dyn rustfft::Fft<R>>,
    /// Scaling and execution must agree with the planned exponent sign.
    inverse: bool,
}

pub(in crate::algorithm::fourier) fn plan<R: rustfft::FftNum + num_traits::Float>(
    length: usize,
    inverse: bool,
) -> Arc<dyn Plan<R>> {
    let mut planner = rustfft::FftPlanner::<R>::new();
    Arc::new(Backend {
        length,
        transform: if inverse {
            planner.plan_fft_inverse(length)
        } else {
            planner.plan_fft_forward(length)
        },
        inverse,
    })
}

impl<R: rustfft::FftNum + num_traits::Float> Plan<R> for Backend<R> {
    fn scratch_length(&self, _inverse: bool) -> usize {
        self.transform.get_inplace_scratch_len()
    }
    fn transform(
        &self,
        values: &mut [ComplexValue<R>],
        scratch: &mut [ComplexValue<R>],
        normalization: FourierNormalization,
        inverse: bool,
    ) -> Result<()> {
        if inverse != self.inverse
            || values.len() != self.length
            || scratch.len() < self.scratch_length(inverse)
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "complex Fourier workspace has an incompatible signal or scratch length",
            ));
        }
        if let Some(ordinal) = values
            .iter()
            .position(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(Error::new(
                ErrorKind::NonFinite,
                format!("complex Fourier input at native ordinal {ordinal} is nonfinite"),
            ));
        }
        let scale = native::sealed::scale::<R>(self.length, normalization, inverse)?;
        self.transform.process_with_scratch(values, scratch);
        if scale != R::one() {
            for value in values.iter_mut() {
                *value = *value * scale;
            }
        }
        if let Some(ordinal) = values
            .iter()
            .position(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(Error::new(
                ErrorKind::Overflow,
                format!("complex Fourier result at native ordinal {ordinal} is nonfinite"),
            ));
        }
        Ok(())
    }
}
