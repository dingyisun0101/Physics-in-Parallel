//! Explicit destructive native interoperability, without hidden workspaces or thread pools.
use super::backend::real_fft::{ComplexToReal, RealFftPlanner, RealToComplex};
use crate::{
    Error, ErrorKind, Result,
    domain::Real,
    scalar::{ComplexValue, Representation},
};
use std::sync::Arc;

/// Required scaling convention, applied in the transform's native precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FourierNormalization {
    /// Neither direction is scaled; an inverse of a forward result equals N times its source.
    Unnormalized,
    /// Forward is unscaled and inverse is multiplied by 1/N.
    Inverse,
    /// Each direction is multiplied by 1/sqrt(N).
    Unitary,
}
/// Registered real Fourier component precision, selected once per plan.
#[allow(
    private_bounds,
    reason = "registered precisions use a closed backend protocol"
)]
pub trait FourierReal: Representation<Domain = Real> + sealed::Native {}
pub(super) mod sealed {
    use super::*;
    /// Private static backend factory and scaling arithmetic.
    pub(super) trait Native: Sized {
        fn plan(length: usize) -> Arc<dyn Plan<Self>>;
        fn complex_plan(
            length: usize,
            inverse: bool,
        ) -> Arc<dyn super::super::backend::complex_fft::Plan<Self>>;
        fn scale(length: usize, normalization: FourierNormalization, inverse: bool)
        -> Result<Self>;
        fn native_zero() -> Self;
    }
    impl Native for f32 {
        fn complex_plan(
            length: usize,
            inverse: bool,
        ) -> Arc<dyn super::super::backend::complex_fft::Plan<Self>> {
            super::super::backend::complex_fft::plan::<Self>(length, inverse)
        }
        fn plan(length: usize) -> Arc<dyn Plan<Self>> {
            Arc::new(Backend::<Self>::new(length))
        }
        fn native_zero() -> Self {
            0.
        }
        fn scale(
            length: usize,
            normalization: FourierNormalization,
            inverse: bool,
        ) -> Result<Self> {
            scale::<Self>(length, normalization, inverse)
        }
    }
    impl Native for f64 {
        fn complex_plan(
            length: usize,
            inverse: bool,
        ) -> Arc<dyn super::super::backend::complex_fft::Plan<Self>> {
            super::super::backend::complex_fft::plan::<Self>(length, inverse)
        }
        fn plan(length: usize) -> Arc<dyn Plan<Self>> {
            Arc::new(Backend::<Self>::new(length))
        }
        fn native_zero() -> Self {
            0.
        }
        fn scale(
            length: usize,
            normalization: FourierNormalization,
            inverse: bool,
        ) -> Result<Self> {
            scale::<Self>(length, normalization, inverse)
        }
    }
    pub(in crate::algorithm::fourier) fn scale<R: rustfft::FftNum + num_traits::Float>(
        length: usize,
        normalization: FourierNormalization,
        inverse: bool,
    ) -> Result<R> {
        let one = R::one();
        let scale = match normalization {
            FourierNormalization::Unnormalized => one,
            FourierNormalization::Inverse if !inverse => one,
            FourierNormalization::Inverse => {
                one / R::from_usize(length).ok_or_else(|| {
                    Error::new(
                        ErrorKind::Representation,
                        "Fourier normalization length is not representable",
                    )
                })?
            }
            FourierNormalization::Unitary => {
                one / R::from_usize(length)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Representation,
                            "Fourier normalization length is not representable",
                        )
                    })?
                    .sqrt()
            }
        };
        if !scale.is_finite() || scale == R::zero() {
            return Err(Error::new(
                ErrorKind::Overflow,
                "Fourier normalization is not finite and nonzero",
            ));
        }
        Ok(scale)
    }
}
impl FourierReal for f32 {}
impl FourierReal for f64 {}
/// Factory dispatch stays at the precision boundary and returns only an internal plan.
pub(super) fn complex_plan<R: FourierReal>(
    length: usize,
    inverse: bool,
) -> Arc<dyn super::backend::complex_fft::Plan<R>> {
    R::complex_plan(length, inverse)
}
pub(super) trait Plan<R>: Send + Sync {
    fn forward_scratch(&self) -> usize;
    fn inverse_scratch(&self) -> usize;
    fn forward(
        &self,
        input: &mut [R],
        output: &mut [ComplexValue<R>],
        scratch: &mut [ComplexValue<R>],
        normalization: FourierNormalization,
    ) -> Result<()>;
    fn inverse(
        &self,
        input: &mut [ComplexValue<R>],
        output: &mut [R],
        scratch: &mut [ComplexValue<R>],
        normalization: FourierNormalization,
    ) -> Result<()>;
}
struct Backend<R> {
    forward: Arc<dyn RealToComplex<R>>,
    inverse: Arc<dyn ComplexToReal<R>>,
}
impl<R: rustfft::FftNum> Backend<R> {
    fn new(length: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        Self {
            forward: planner.plan_fft_forward(length),
            inverse: planner.plan_fft_inverse(length),
        }
    }
}
impl<R: rustfft::FftNum + num_traits::Float + FourierReal> Plan<R> for Backend<R> {
    fn forward_scratch(&self) -> usize {
        self.forward.get_scratch_len()
    }
    fn inverse_scratch(&self) -> usize {
        self.inverse.get_scratch_len()
    }
    fn forward(
        &self,
        input: &mut [R],
        output: &mut [ComplexValue<R>],
        scratch: &mut [ComplexValue<R>],
        normalization: FourierNormalization,
    ) -> Result<()> {
        validate_real(input)?;
        let scale = R::scale(input.len(), normalization, false)?;
        self.forward
            .process_with_scratch(input, output, scratch)
            .map_err(backend_error)?;
        if scale != R::one() {
            for value in output.iter_mut() {
                *value = *value * scale;
            }
        }
        validate_complex(output)
    }
    fn inverse(
        &self,
        input: &mut [ComplexValue<R>],
        output: &mut [R],
        scratch: &mut [ComplexValue<R>],
        normalization: FourierNormalization,
    ) -> Result<()> {
        validate_complex(input)?;
        let scale = R::scale(output.len(), normalization, true)?;
        if input
            .first()
            .is_some_and(|value| value.im != <R as num_traits::Zero>::zero())
            || (output.len().is_multiple_of(2)
                && input
                    .last()
                    .is_some_and(|value| value.im != <R as num_traits::Zero>::zero()))
        {
            return Err(Error::new(
                ErrorKind::Domain,
                "real inverse Fourier spectrum needs a real zero-frequency entry and, for even length, a real Nyquist entry",
            ));
        }
        self.inverse
            .process_with_scratch(input, output, scratch)
            .map_err(backend_error)?;
        if scale != R::one() {
            for value in output.iter_mut() {
                *value = *value * scale;
            }
        }
        validate_real(output)
    }
}
fn validate_real<R: num_traits::Float>(values: &[R]) -> Result<()> {
    if let Some(ordinal) = values.iter().position(|value| !value.is_finite()) {
        Err(Error::new(
            ErrorKind::Domain,
            format!("Fourier real value at native ordinal {ordinal} is nonfinite"),
        ))
    } else {
        Ok(())
    }
}
fn validate_complex<R: num_traits::Float>(values: &[ComplexValue<R>]) -> Result<()> {
    if let Some(ordinal) = values
        .iter()
        .position(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        Err(Error::new(
            ErrorKind::Domain,
            format!("Fourier complex value at native ordinal {ordinal} is nonfinite"),
        ))
    } else {
        Ok(())
    }
}
fn backend_error(error: super::backend::real_fft::FftError) -> Error {
    Error::new(ErrorKind::Indices, format!("Fourier workspace: {error}"))
}

/// Reusable CPU plan for represented real signals, with no competing thread pool.
/// Numerical allocations belong to the caller; use deferred Tensor operations for compute admission.
pub struct NativeRealFourierPlan<R: FourierReal> {
    length: usize,
    plan: Arc<dyn Plan<R>>,
}
impl<R: FourierReal> Clone for NativeRealFourierPlan<R> {
    fn clone(&self) -> Self {
        Self {
            length: self.length,
            plan: Arc::clone(&self.plan),
        }
    }
}
impl<R: FourierReal> NativeRealFourierPlan<R> {
    /// Selects one precision and positive signal length; planner arithmetic remains internal.
    pub fn new(length: usize) -> Result<Self> {
        if length == 0 {
            return Err(Error::new(
                ErrorKind::Indices,
                "Fourier signal length must be positive",
            ));
        }
        if length
            .checked_mul(size_of::<ComplexValue<R>>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .is_none()
        {
            return Err(Error::new(
                ErrorKind::Overflow,
                "Fourier signal length exceeds native allocation capacity",
            ));
        }
        Ok(Self {
            length,
            plan: R::plan(length),
        })
    }
    /// Number of real samples in either direction.
    pub fn signal_length(&self) -> usize {
        self.length
    }
    /// Number of independent nonnegative frequencies, floor(N/2)+1.
    pub fn spectrum_length(&self) -> usize {
        self.length / 2 + 1
    }
    /// Required forward workspace in native complex entries.
    pub fn forward_scratch_length(&self) -> usize {
        self.plan.forward_scratch()
    }
    /// Required inverse workspace in native complex entries.
    pub fn inverse_scratch_length(&self) -> usize {
        self.plan.inverse_scratch()
    }
    /// Allocates an independent represented real buffer for caller-owned interoperability.
    pub fn zeroed_signal(&self) -> Vec<R> {
        vec![R::native_zero(); self.length]
    }
    /// Allocates an independent represented half-spectrum buffer.
    pub fn zeroed_spectrum(&self) -> Vec<ComplexValue<R>> {
        vec![ComplexValue::new(R::native_zero(), R::native_zero()); self.spectrum_length()]
    }
    /// Allocates a reusable represented forward scratch buffer.
    pub fn forward_scratch(&self) -> Vec<ComplexValue<R>> {
        vec![ComplexValue::new(R::native_zero(), R::native_zero()); self.forward_scratch_length()]
    }
    /// Allocates a reusable represented inverse scratch buffer.
    pub fn inverse_scratch(&self) -> Vec<ComplexValue<R>> {
        vec![ComplexValue::new(R::native_zero(), R::native_zero()); self.inverse_scratch_length()]
    }
    /// Explicitly permits all buffers to be overwritten, including after a numerical failure.
    /// Shape, finite-input and Hermitian validation occur before the FFT writes.
    pub fn real_to_complex_workspace<'a>(
        &'a self,
        input: &'a mut [R],
        output: &'a mut [ComplexValue<R>],
        scratch: &'a mut [ComplexValue<R>],
    ) -> ForwardFourierWorkspace<'a, R> {
        ForwardFourierWorkspace {
            plan: self,
            input,
            output,
            scratch,
        }
    }
    /// Explicitly permits destructive inverse input and reusable caller-owned output/scratch.
    pub fn complex_to_real_workspace<'a>(
        &'a self,
        input: &'a mut [ComplexValue<R>],
        output: &'a mut [R],
        scratch: &'a mut [ComplexValue<R>],
    ) -> InverseFourierWorkspace<'a, R> {
        InverseFourierWorkspace {
            plan: self,
            input,
            output,
            scratch,
        }
    }
}
/// Exclusive native forward workspace; this capability performs no work until invoked.
pub struct ForwardFourierWorkspace<'a, R: FourierReal> {
    plan: &'a NativeRealFourierPlan<R>,
    input: &'a mut [R],
    output: &'a mut [ComplexValue<R>],
    scratch: &'a mut [ComplexValue<R>],
}
impl<R: FourierReal> ForwardFourierWorkspace<'_, R> {
    /// Computes the real half-spectrum, explicitly choosing its scaling convention.
    pub fn discrete_fourier_transform(self, normalization: FourierNormalization) -> Result<()> {
        self.plan.check(
            self.input.len(),
            self.output.len(),
            self.scratch.len(),
            false,
        )?;
        self.plan
            .plan
            .forward(self.input, self.output, self.scratch, normalization)
    }
}
/// Exclusive native inverse workspace; its precision cannot be changed after plan construction.
pub struct InverseFourierWorkspace<'a, R: FourierReal> {
    plan: &'a NativeRealFourierPlan<R>,
    input: &'a mut [ComplexValue<R>],
    output: &'a mut [R],
    scratch: &'a mut [ComplexValue<R>],
}
impl<R: FourierReal> InverseFourierWorkspace<'_, R> {
    /// Computes the inverse of a valid real half-spectrum with explicit scaling.
    pub fn inverse_discrete_fourier_transform(
        self,
        normalization: FourierNormalization,
    ) -> Result<()> {
        self.plan.check(
            self.output.len(),
            self.input.len(),
            self.scratch.len(),
            true,
        )?;
        self.plan
            .plan
            .inverse(self.input, self.output, self.scratch, normalization)
    }
}
impl<R: FourierReal> NativeRealFourierPlan<R> {
    fn check(&self, signal: usize, spectrum: usize, scratch: usize, inverse: bool) -> Result<()> {
        let needed = if inverse {
            self.inverse_scratch_length()
        } else {
            self.forward_scratch_length()
        };
        if signal != self.length || spectrum != self.spectrum_length() || scratch < needed {
            return Err(Error::new(
                ErrorKind::Indices,
                format!(
                    "Fourier workspace requires signal {}, half-spectrum {}, scratch at least {needed}; got {signal}/{spectrum}/{scratch}",
                    self.length,
                    self.spectrum_length()
                ),
            ));
        }
        Ok(())
    }
}
