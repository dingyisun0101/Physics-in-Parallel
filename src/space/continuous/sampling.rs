/*!
Continuous-space vector sampling.

Purpose:
This module fills a list of real-valued vectors with common initialization
patterns. It is independent of particles and attribute labels: callers provide a
`VectorList<f64>` and choose a sampling method. Particle state construction uses
the same sampler for positions and for velocity distributions that do not
depend on particle mass.

Data shape:
The target storage is a `VectorList<f64>` with shape `[n_vectors, dim]`. Each
row is one sampled continuous vector.
*/

use crate::advanced::TensorRandElement;
use crate::math::scalar::RealScalar;
use core::fmt;

use rayon::prelude::*;

use crate::math::{RandType, TensorRandError, TensorRandFiller, VectorList};
use crate::rng::{IndexedRng, ResolvedRng};
use crate::threading::parallel_chunk_len;

use crate::rng::domains::{
    GAUSSIAN_COMPONENT as DOMAIN_GAUSSIAN_COMPONENT, JITTER_COMPONENT as DOMAIN_JITTER_COMPONENT,
    UNIFORM_CENTERED_COMPONENT as DOMAIN_UNIFORM_CENTERED_COMPONENT,
    UNIFORM_COMPONENT as DOMAIN_UNIFORM_COMPONENT,
};

#[derive(Debug, Clone, PartialEq)]
pub enum VectorSamplingMethod<'a, F = f64> {
    /// Uniform components in `[low, high)`.
    Uniform { low: F, high: F },
    /// Uniform random placement centered at zero.
    ///
    /// Each coordinate is sampled in `[-box_size[k] / 2, box_size[k] / 2]`.
    UniformCentered {
        /// Full box width on each axis.
        box_size: &'a [F],
    },
    /// Independent Gaussian components with per-axis mean and standard deviation.
    GaussianPerAxis {
        /// Per-axis mean.
        mean: &'a [F],
        /// Per-axis standard deviation.
        std: &'a [F],
    },
    /// Regular lattice coordinate plus independent Gaussian jitter per axis.
    JitteredLattice {
        /// Lattice spacing on each axis.
        spacings: &'a [F],
        /// Gaussian standard deviation on each axis.
        sigmas: &'a [F],
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum VectorSamplingError {
    InvalidUniformBounds {
        low: f64,
        high: f64,
    },
    InvalidParameterLength {
        parameter: &'static str,
        expected: usize,
        got: usize,
    },
    InvalidParameterValue {
        parameter: &'static str,
        index: usize,
        value: f64,
        rule: &'static str,
    },
    Rng(TensorRandError),
}

impl fmt::Display for VectorSamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUniformBounds { low, high } => write!(
                f,
                "uniform sampling bounds must be finite with low < high; got low={low}, high={high}"
            ),
            Self::InvalidParameterLength {
                parameter,
                expected,
                got,
            } => write!(
                f,
                "sampling parameter `{parameter}` has length {got}; expected {expected}"
            ),
            Self::InvalidParameterValue {
                parameter,
                index,
                value,
                rule,
            } => write!(
                f,
                "sampling parameter `{parameter}` has invalid value {value} at index {index}; expected {rule}"
            ),
            Self::Rng(error) => write!(f, "vector sampling RNG error: {error}"),
        }
    }
}

impl std::error::Error for VectorSamplingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Rng(error) => Some(error),
            _ => None,
        }
    }
}

/// Samples vectors using the caller's current Rayon pool and the selected RNG.
/// Validation failures leave the destination unchanged; storage backend is retained.
pub fn sample_vectors<F: RealScalar + TensorRandElement>(
    vectors: &mut VectorList<F>,
    method: VectorSamplingMethod<'_, F>,
    rng: ResolvedRng,
) -> Result<(), VectorSamplingError> {
    sample_vectors_using(vectors, method, SamplingRng::CurrentPool(rng))
}

/// Samples indexed vectors entirely on the calling thread, without entering Rayon.
///
/// This is the caller-only counterpart of [`sample_vectors`] for
/// [`IndexedRng`]. Every component has the same step-zero domain and
/// `(vector, component)` coordinates and native f32/f64 arithmetic as that API.
/// It does not initialize a pool or change process-wide parallelism policy.
/// The destination's backend is preserved. Logical output is staged once and
/// committed only after validation, so errors leave all existing values intact.
pub fn sample_vectors_indexed_on_caller<F: RealScalar + TensorRandElement>(
    vectors: &mut VectorList<F>,
    method: VectorSamplingMethod<'_, F>,
    rng: IndexedRng,
) -> Result<(), VectorSamplingError> {
    sample_vectors_using(vectors, method, SamplingRng::Caller(rng))
}

/// Execution choice is local to one sampling call, never a global pool policy.
#[derive(Clone, Copy)]
enum SamplingRng {
    /// Original sampler, including its supported stateful stream lanes.
    CurrentPool(ResolvedRng),
    /// Explicit indexed coordinates evaluated entirely on the invoking thread.
    Caller(IndexedRng),
}
impl SamplingRng {
    /// Retains the original distribution and row/component mapping in each mode.
    fn fill<F: RealScalar + TensorRandElement>(
        self,
        values: &mut [F],
        components: usize,
        domain: u64,
        kind: RandType,
    ) -> Result<(), VectorSamplingError> {
        match self {
            Self::CurrentPool(rng) => {
                let mut filler =
                    TensorRandFiller::new(kind, rng).map_err(VectorSamplingError::Rng)?;
                filler
                    .try_fill_slice_once(values, components, domain)
                    .map_err(VectorSamplingError::Rng)
            }
            Self::Caller(rng) => {
                match kind {
                    RandType::Uniform { low, high } => {
                        let (low, high) = (F::from_f64(low), F::from_f64(high));
                        for (index, value) in values.iter_mut().enumerate() {
                            *value = low
                                + (high - low)
                                    * rng.unit_as::<F>(
                                        0,
                                        domain,
                                        (index / components) as u64,
                                        (index % components) as u64,
                                        0,
                                    );
                        }
                    }
                    RandType::Normal { mean, std } => {
                        let (mean, std) = (F::from_f64(mean), F::from_f64(std));
                        for (index, value) in values.iter_mut().enumerate() {
                            *value = mean
                                + std
                                    * rng.standard_normal_as::<F>(
                                        0,
                                        domain,
                                        (index / components) as u64,
                                        (index % components) as u64,
                                    );
                        }
                    }
                    // Vector sampling only constructs uniform and standard normal components.
                    _ => unreachable!("unsupported internal vector component distribution"),
                }
                Ok(())
            }
        }
    }

    /// Applies the same row transform using this call's selected execution route.
    fn rows<F: RealScalar>(
        self,
        values: &mut [F],
        dim: usize,
        transform: impl Fn(usize, &mut [F]) + Send + Sync,
    ) {
        if matches!(self, Self::Caller(_)) {
            for (index, row) in values.chunks_mut(dim).enumerate() {
                transform(index, row);
            }
        } else {
            let count = values.len() / dim;
            values
                .par_chunks_mut(dim)
                .with_min_len(parallel_chunk_len(count).unwrap_or(1))
                .enumerate()
                .for_each(|(index, row)| transform(index, row));
        }
    }
}

/// Shares all validation, transforms and the final backend-preserving commit.
fn sample_vectors_using<F: RealScalar + TensorRandElement>(
    vectors: &mut VectorList<F>,
    method: VectorSamplingMethod<'_, F>,
    rng: SamplingRng,
) -> Result<(), VectorSamplingError> {
    let dim = vectors.dim();
    let n = vectors.num_vectors();
    let mut values = vec![F::from_f64(0.0); dim * n];

    match method {
        VectorSamplingMethod::Uniform { low, high } => {
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err(VectorSamplingError::InvalidUniformBounds {
                    low: low.as_f64(),
                    high: high.as_f64(),
                });
            }
            rng.fill(
                &mut values,
                dim,
                DOMAIN_UNIFORM_COMPONENT,
                RandType::Uniform {
                    low: low.as_f64(),
                    high: high.as_f64(),
                },
            )?;
        }
        VectorSamplingMethod::UniformCentered { box_size } => {
            validate_len("box_size", box_size.len(), dim)?;
            validate_finite_nonnegative("box_size", box_size)?;
            rng.fill(
                &mut values,
                dim,
                DOMAIN_UNIFORM_CENTERED_COMPONENT,
                RandType::Uniform {
                    low: 0.0,
                    high: 1.0,
                },
            )?;
            rng.rows(&mut values, dim, |_, row| {
                for k in 0..dim {
                    let half_span = F::from_f64(0.5) * box_size[k];
                    row[k] = (F::from_f64(2.0) * row[k] - F::from_f64(1.0)) * half_span;
                }
            });
        }
        VectorSamplingMethod::GaussianPerAxis { mean, std } => {
            validate_len("mean", mean.len(), dim)?;
            validate_len("std", std.len(), dim)?;
            validate_finite("mean", mean)?;
            validate_finite_nonnegative("std", std)?;

            rng.fill(
                &mut values,
                dim,
                DOMAIN_GAUSSIAN_COMPONENT,
                RandType::Normal {
                    mean: 0.0,
                    std: 1.0,
                },
            )?;
            rng.rows(&mut values, dim, |_, row| {
                for k in 0..dim {
                    row[k] = mean[k] + row[k] * std[k];
                }
            });
        }
        VectorSamplingMethod::JitteredLattice { spacings, sigmas } => {
            validate_len("spacings", spacings.len(), dim)?;
            validate_len("sigmas", sigmas.len(), dim)?;
            validate_finite_nonnegative("spacings", spacings)?;
            validate_finite_nonnegative("sigmas", sigmas)?;

            rng.fill(
                &mut values,
                dim,
                DOMAIN_JITTER_COMPONENT,
                RandType::Normal {
                    mean: 0.0,
                    std: 1.0,
                },
            )?;
            let side = ((n as f64).powf(1.0 / dim as f64).ceil() as usize).max(1);
            rng.rows(&mut values, dim, |vector_idx, row| {
                let mut lattice_idx = vector_idx;
                for k in 0..dim {
                    let grid_coord = lattice_idx % side;
                    lattice_idx /= side;
                    let base = F::from_f64(grid_coord as f64) * spacings[k];
                    row[k] = base + row[k] * sigmas[k];
                }
            });
        }
    }

    vectors.replace_values(values);
    Ok(())
}

fn validate_len(
    parameter: &'static str,
    got: usize,
    expected: usize,
) -> Result<(), VectorSamplingError> {
    if got != expected {
        return Err(VectorSamplingError::InvalidParameterLength {
            parameter,
            expected,
            got,
        });
    }
    Ok(())
}

fn validate_finite<F: RealScalar>(
    parameter: &'static str,
    values: &[F],
) -> Result<(), VectorSamplingError> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(VectorSamplingError::InvalidParameterValue {
                parameter,
                index,
                value: value.as_f64(),
                rule: "finite",
            });
        }
    }
    Ok(())
}

fn validate_finite_nonnegative<F: RealScalar>(
    parameter: &'static str,
    values: &[F],
) -> Result<(), VectorSamplingError> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() || value < F::from_f64(0.0) {
            return Err(VectorSamplingError::InvalidParameterValue {
                parameter,
                index,
                value: value.as_f64(),
                rule: "finite and non-negative",
            });
        }
    }
    Ok(())
}
