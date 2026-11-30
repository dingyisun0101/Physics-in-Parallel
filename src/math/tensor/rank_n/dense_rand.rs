// src/math/tensor/rank_n/dense_rand.rs
/*!
Random filling for dense rank-N tensors.

`TensorRandFiller` owns a pool of RNG instances and splits tensor storage into
contiguous chunks during refresh. Seeded fillers are deterministic across
identical construction, RNG kind, and refresh sequences.

[`ResolvedRng`] carries the explicit seed and method used by every PiP
stochastic component. Fill partitioning is an implementation detail.

Supported element/distribution pairs:
    - `f32`, `f64`: `Uniform`, `Normal`, `Bernoulli`;
    - every primitive integer width: `UniformInt`, `Bernoulli`.

The legacy `UniformInt` configuration uses inclusive i64 bounds. Bounds must fit
its target element type. Indexed integer distributions remain unsupported.

Indexed fillers additionally expose exact uniform `usize` index sampling over
`0..upper` for algorithms that select sites or storage positions directly.

`new` is the single fallible constructor for both stateful and indexed methods.
[`NUM_RNGS`] fixes deterministic random lanes for stateful methods. Parallelism
follows PiP's process-wide thread cap.
*/

use std::{error::Error, fmt};

use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand_chacha::{ChaCha8Rng, ChaCha12Rng, ChaCha20Rng};
use rand_distr::{Bernoulli, Distribution, Normal, Uniform};
use rand_pcg::{Pcg64, Pcg64Mcg};
use rayon::prelude::*;

use crate::math::Tensor as UniversalTensor;
use crate::math::scalar::Scalar;
use crate::math::tensor::rank_n::dense::Tensor as DenseTensor;
use crate::rng::{IndexedRng, ResolvedRng, RngError, RngMethod};
use crate::threading::{parallel_chunk_len, random_lanes_per_job};

//===================================================================
// ---------------------------- Config ------------------------------
//===================================================================

/// Fixed deterministic RNG lane count used by stateful tensor fillers.
///
/// Execution parallelism is controlled independently, so changing a filler's
/// worker limit does not change the stateful random mapping.
pub const NUM_RNGS: usize = 32;

//===================================================================
// -------------------------- Basic Types ---------------------------
//===================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RandType {
    Uniform { low: f64, high: f64 },    // floats: [low, high)
    UniformInt { low: i64, high: i64 }, // ints:   [low, high]
    Normal { mean: f64, std: f64 },
    Bernoulli { p: f64 },
}

impl RandType {
    #[inline]
    fn name(self) -> &'static str {
        match self {
            Self::Uniform { .. } => "Uniform",
            Self::UniformInt { .. } => "UniformInt",
            Self::Normal { .. } => "Normal",
            Self::Bernoulli { .. } => "Bernoulli",
        }
    }
}

/// Invalid tensor random-filler configuration or distribution.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorRandError {
    Rng(RngError),
    UnsupportedDistribution {
        scalar: &'static str,
        distribution: &'static str,
    },
    InvalidUniformBounds {
        low: f64,
        high: f64,
    },
    InvalidNormalStd {
        std: f64,
    },
    InvalidBernoulliProbability {
        p: f64,
    },
    InvalidUniformIntBounds {
        low: i64,
        high: i64,
    },
    InvalidIndexUpperBound,
    IntegerBoundsOutOfRange {
        scalar: &'static str,
        low: i64,
        high: i64,
    },
    IndexedStepRequired,
    StatefulMethodDoesNotSupportIndexedFill,
}

impl fmt::Display for TensorRandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rng(error) => error.fmt(formatter),
            Self::UnsupportedDistribution {
                scalar,
                distribution,
            } => write!(
                formatter,
                "distribution {distribution} is not supported for scalar {scalar}"
            ),
            Self::InvalidUniformBounds { low, high } => write!(
                formatter,
                "uniform bounds must be finite with low < high; got low={low}, high={high}"
            ),
            Self::InvalidNormalStd { std } => {
                write!(
                    formatter,
                    "normal standard deviation must be finite and nonnegative; got {std}"
                )
            }
            Self::InvalidBernoulliProbability { p } => write!(
                formatter,
                "Bernoulli probability must be finite and in [0, 1]; got {p}"
            ),
            Self::InvalidUniformIntBounds { low, high } => write!(
                formatter,
                "integer uniform bounds require low <= high; got low={low}, high={high}"
            ),
            Self::InvalidIndexUpperBound => {
                write!(formatter, "uniform index upper bound must be positive")
            }
            Self::IntegerBoundsOutOfRange { scalar, low, high } => write!(
                formatter,
                "integer uniform bounds [{low}, {high}] are outside scalar {scalar}"
            ),
            Self::IndexedStepRequired => write!(
                formatter,
                "indexed tensor random fillers require an explicit step and domain"
            ),
            Self::StatefulMethodDoesNotSupportIndexedFill => write!(
                formatter,
                "stateful tensor random fillers do not support explicit indexed fills"
            ),
        }
    }
}

impl Error for TensorRandError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Rng(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorRandFiller {
    kind: RandType,
    rng: ResolvedRng,
    num_rngs: usize,
    rngs: Vec<TensorRng>,
    indexed: Option<IndexedRng>,
}

impl TensorRandFiller {
    /// Constructs a filler from explicit, fully resolved randomness.
    pub fn new(kind: RandType, rng: ResolvedRng) -> Result<Self, TensorRandError> {
        if rng.method() == RngMethod::IndexedSplitMix64 {
            return Ok(Self {
                kind,
                rng,
                num_rngs: NUM_RNGS,
                rngs: Vec::new(),
                indexed: Some(IndexedRng::new(rng).map_err(TensorRandError::Rng)?),
            });
        }
        let rng = rng
            .ensure_supported(
                "TensorRandFiller",
                &[
                    RngMethod::Pcg64,
                    RngMethod::Pcg64Mcg,
                    RngMethod::SmallRng,
                    RngMethod::ChaCha8,
                    RngMethod::ChaCha12,
                    RngMethod::ChaCha20,
                ],
            )
            .map_err(TensorRandError::Rng)?;
        let req = NUM_RNGS;
        let rng_method = rng.method();
        let seed = rng.seed();
        let mut master = SmallRng::seed_from_u64(seed);
        Ok(Self::from_master_rng(
            kind,
            rng,
            rng_method,
            req,
            &mut master,
        ))
    }

    fn from_master_rng(
        kind: RandType,
        rng: ResolvedRng,
        rng_method: RngMethod,
        num_rngs: usize,
        master: &mut SmallRng,
    ) -> Self {
        let mut rngs: Vec<TensorRng> = (0..num_rngs)
            .map(|_| TensorRng::from_master(rng_method, master))
            .collect();
        rngs.shrink_to_fit();
        Self {
            kind,
            rng,
            num_rngs,
            rngs,
            indexed: None,
        }
    }

    #[inline]
    fn active_slices(&self, n: usize) -> usize {
        if n == 0 { 0 } else { self.num_rngs.min(n) }
    }

    #[inline]
    fn chunk_len(&self, n: usize, slices: usize) -> usize {
        if n == 0 || slices == 0 {
            0
        } else {
            n.div_ceil(slices)
        }
    }

    #[inline]
    fn chunk_plan(&self, n: usize) -> Option<(usize, usize)> {
        let slices = self.active_slices(n);
        if slices == 0 {
            None
        } else {
            Some((slices, self.chunk_len(n, slices)))
        }
    }

    #[inline]
    fn indexed_chunk_len(&self, n: usize) -> Option<usize> {
        parallel_chunk_len(n)
    }

    /// Refreshes tensor values in place. Dense storage is reused; sparse output
    /// stages logical values. Distribution/type errors precede all writes.
    /// Stateful stream lanes remain independent of the operation thread budget.
    #[inline]
    pub fn fill<T: TensorRandElement>(
        &mut self,
        tensor: &mut UniversalTensor<T>,
    ) -> Result<(), TensorRandError> {
        if self.indexed.is_some() {
            return Err(TensorRandError::IndexedStepRequired);
        }
        if let Some(values) = tensor.dense_values_mut() {
            return T::try_fill_slice(self, values);
        }
        let mut values = tensor.values().collect::<Vec<_>>();
        T::try_fill_slice(self, &mut values)?;
        tensor.replace_with_values(values);
        Ok(())
    }

    /// Fills a tensor reproducibly for an explicit indexed step and domain.
    ///
    /// This operation is available when the filler was constructed with
    /// [`RngMethod::IndexedSplitMix64`]. It retains the tensor's selected
    /// backend. Dense storage is reused without an intermediate copy; sparse
    /// output stages logical values. Configuration errors leave data unchanged.
    pub fn fill_at<T: TensorRandElement>(
        &self,
        tensor: &mut UniversalTensor<T>,
        step: u64,
        domain: u64,
    ) -> Result<(), TensorRandError> {
        if let Some(values) = tensor.dense_values_mut() {
            return self.try_fill_slice_at(values, step, domain);
        }
        let mut values = tensor.values().collect::<Vec<_>>();
        self.try_fill_slice_at(&mut values, step, domain)?;
        tensor.replace_with_values(values);
        Ok(())
    }

    /// Fallibly fills a caller-owned contiguous slice in place.
    ///
    /// This uses the same distribution, RNG state, and parallel chunking as
    /// [`Self::fill`] without requiring a tensor wrapper.
    #[inline]
    pub(crate) fn try_fill_slice<T: TensorRandElement>(
        &mut self,
        values: &mut [T],
    ) -> Result<(), TensorRandError> {
        if self.indexed.is_some() {
            return Err(TensorRandError::IndexedStepRequired);
        }
        T::try_fill_slice(self, values)
    }

    /// Fills a slice reproducibly for an explicit step and random domain.
    ///
    /// Results do not depend on Rayon scheduling or this filler's worker limit.
    pub(crate) fn try_fill_slice_at<T: TensorRandElement>(
        &self,
        values: &mut [T],
        step: u64,
        domain: u64,
    ) -> Result<(), TensorRandError> {
        let Some(key) = self.indexed else {
            return Err(TensorRandError::StatefulMethodDoesNotSupportIndexedFill);
        };
        T::try_fill_slice_indexed(self, key, values, step, domain, 1)
    }

    /// Fills row-major values using `(row, component)` random coordinates.
    pub(crate) fn try_fill_slice_at_layout<T: TensorRandElement>(
        &self,
        values: &mut [T],
        components: usize,
        step: u64,
        domain: u64,
    ) -> Result<(), TensorRandError> {
        assert!(components > 0, "indexed fill components must be positive");
        let Some(key) = self.indexed else {
            return Err(TensorRandError::StatefulMethodDoesNotSupportIndexedFill);
        };
        T::try_fill_slice_indexed(self, key, values, step, domain, components)
    }

    /// Fills one short-lived operation with either its stateful stream or the
    /// supplied indexed domain at step zero.
    pub(crate) fn try_fill_slice_once<T: TensorRandElement>(
        &mut self,
        values: &mut [T],
        components: usize,
        domain: u64,
    ) -> Result<(), TensorRandError> {
        if self.indexed.is_some() {
            self.try_fill_slice_at_layout(values, components, 0, domain)
        } else {
            self.try_fill_slice(values)
        }
    }

    #[inline]
    pub fn kind(&self) -> &RandType {
        &self.kind
    }

    #[inline]
    pub fn set_kind(&mut self, kind: RandType) {
        self.kind = kind;
    }

    #[inline]
    pub fn resolved_rng(&self) -> ResolvedRng {
        self.rng
    }
}

fn unsupported<T: 'static>(kind: RandType) -> TensorRandError {
    TensorRandError::UnsupportedDistribution {
        scalar: core::any::type_name::<T>(),
        distribution: kind.name(),
    }
}

#[derive(Debug, Clone)]
enum TensorRng {
    SmallRng(SmallRng),
    Pcg64Mcg(Pcg64Mcg),
    Pcg64(Pcg64),
    ChaCha8(ChaCha8Rng),
    ChaCha12(ChaCha12Rng),
    ChaCha20(ChaCha20Rng),
}

impl TensorRng {
    fn from_master(kind: RngMethod, master: &mut SmallRng) -> Self {
        match kind {
            RngMethod::SmallRng => Self::SmallRng(SmallRng::from_rng(master)),
            RngMethod::Pcg64Mcg => Self::Pcg64Mcg(Pcg64Mcg::from_rng(master)),
            RngMethod::Pcg64 => Self::Pcg64(Pcg64::from_rng(master)),
            RngMethod::ChaCha8 => Self::ChaCha8(ChaCha8Rng::from_rng(master)),
            RngMethod::ChaCha12 => Self::ChaCha12(ChaCha12Rng::from_rng(master)),
            RngMethod::ChaCha20 => Self::ChaCha20(ChaCha20Rng::from_rng(master)),
            RngMethod::IndexedSplitMix64 => unreachable!("indexed RNG rejected during resolve"),
        }
    }

    fn fill_sample<T, D>(&mut self, chunk: &mut [T], dist: &D)
    where
        D: Distribution<T>,
    {
        match self {
            Self::SmallRng(rng) => fill_sample_with_rng(chunk, dist, rng),
            Self::Pcg64Mcg(rng) => fill_sample_with_rng(chunk, dist, rng),
            Self::Pcg64(rng) => fill_sample_with_rng(chunk, dist, rng),
            Self::ChaCha8(rng) => fill_sample_with_rng(chunk, dist, rng),
            Self::ChaCha12(rng) => fill_sample_with_rng(chunk, dist, rng),
            Self::ChaCha20(rng) => fill_sample_with_rng(chunk, dist, rng),
        }
    }

    fn fill_mapped_sample<T, S, D, F>(&mut self, chunk: &mut [T], dist: &D, map: F)
    where
        D: Distribution<S>,
        F: Fn(S) -> T + Copy,
    {
        match self {
            Self::SmallRng(rng) => fill_mapped_sample_with_rng(chunk, dist, map, rng),
            Self::Pcg64Mcg(rng) => fill_mapped_sample_with_rng(chunk, dist, map, rng),
            Self::Pcg64(rng) => fill_mapped_sample_with_rng(chunk, dist, map, rng),
            Self::ChaCha8(rng) => fill_mapped_sample_with_rng(chunk, dist, map, rng),
            Self::ChaCha12(rng) => fill_mapped_sample_with_rng(chunk, dist, map, rng),
            Self::ChaCha20(rng) => fill_mapped_sample_with_rng(chunk, dist, map, rng),
        }
    }
}

fn fill_sample_with_rng<T, D, R>(chunk: &mut [T], dist: &D, rng: &mut R)
where
    D: Distribution<T>,
    R: rand::Rng + ?Sized,
{
    for x in chunk {
        *x = dist.sample(rng);
    }
}

fn fill_mapped_sample_with_rng<T, S, D, F, R>(chunk: &mut [T], dist: &D, map: F, rng: &mut R)
where
    D: Distribution<S>,
    F: Fn(S) -> T + Copy,
    R: rand::Rng + ?Sized,
{
    for x in chunk {
        *x = map(dist.sample(rng));
    }
}

//===================================================================
// ------------- Sealed trait for per-type specialization -----------
//===================================================================

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for i64 {}
    impl Sealed for usize {}
    impl Sealed for isize {}
    macro_rules! integers { ($($ty:ty),*) => { $(impl Sealed for $ty {})* }; }
    integers!(i8, i16, i32, i128, u8, u16, u32, u64, u128);
}

pub trait TensorRandElement: sealed::Sealed + Sized + Scalar {
    fn try_fill_slice(
        filler: &mut TensorRandFiller,
        values: &mut [Self],
    ) -> Result<(), TensorRandError>;

    fn try_fill_slice_indexed(
        filler: &TensorRandFiller,
        key: IndexedRng,
        values: &mut [Self],
        step: u64,
        domain: u64,
        components: usize,
    ) -> Result<(), TensorRandError>;

    fn try_fill(
        filler: &mut TensorRandFiller,
        tensor: &mut DenseTensor<Self>,
    ) -> Result<(), TensorRandError> {
        Self::try_fill_slice(filler, tensor.data_mut())
    }

    #[inline]
    fn fill(filler: &mut TensorRandFiller, tensor: &mut DenseTensor<Self>) {
        Self::try_fill(filler, tensor).expect("invalid tensor random refresh configuration");
    }
}

// ---------------------------- f64 ---------------------------------
macro_rules! impl_float_random {
    ($ty:ty, $units:ident, $normal:ident) => {
        impl TensorRandElement for $ty {
            fn try_fill_slice_indexed(
                filler: &TensorRandFiller,
                key: IndexedRng,
                values: &mut [$ty],
                step: u64,
                domain: u64,
                components: usize,
            ) -> Result<(), TensorRandError> {
                let Some(chunk_len) = filler.indexed_chunk_len(values.len()) else {
                    return Ok(());
                };
                let prepared = key.prepare(step, domain);
                match filler.kind {
                    RandType::Uniform { low, high } => {
                        let (low, high) = (low as $ty, high as $ty);
                        if !(low.is_finite() && high.is_finite() && low < high) {
                            return Err(TensorRandError::InvalidUniformBounds {
                                low: low as f64,
                                high: high as f64,
                            });
                        }
                        values.par_chunks_mut(chunk_len).enumerate().for_each(
                            |(chunk_index, chunk)| {
                                let start = chunk_index * chunk_len;
                                prepared.$units(chunk, start, components);
                                for value in chunk {
                                    *value = low + (high - low) * *value;
                                }
                            },
                        );
                    }
                    RandType::Normal { mean, std } => {
                        let (mean, std) = (mean as $ty, std as $ty);
                        if !(std.is_finite() && std >= 0.0) {
                            return Err(TensorRandError::InvalidNormalStd { std: std as f64 });
                        }
                        if std == 0.0 {
                            values
                                .par_chunks_mut(chunk_len)
                                .for_each(|chunk| chunk.fill(mean));
                            return Ok(());
                        }
                        values.par_chunks_mut(chunk_len).enumerate().for_each(
                            |(chunk_index, chunk)| {
                                let start = chunk_index * chunk_len;
                                for (offset, value) in chunk.iter_mut().enumerate() {
                                    let index = start + offset;
                                    *value = mean
                                        + std
                                            * key.$normal(
                                                step,
                                                domain,
                                                (index / components) as u64,
                                                (index % components) as u64,
                                            );
                                }
                            },
                        );
                    }
                    RandType::Bernoulli { p } => {
                        if !(p.is_finite() && (0.0..=1.0).contains(&p)) {
                            return Err(TensorRandError::InvalidBernoulliProbability { p });
                        }
                        values.par_chunks_mut(chunk_len).enumerate().for_each(
                            |(chunk_index, chunk)| {
                                let start = chunk_index * chunk_len;
                                prepared.$units(chunk, start, components);
                                for value in chunk {
                                    *value = if (*value as f64) < p { 1.0 } else { 0.0 };
                                }
                            },
                        );
                    }
                    kind => return Err(unsupported::<$ty>(kind)),
                }
                Ok(())
            }

            fn try_fill_slice(
                filler: &mut TensorRandFiller,
                values: &mut [$ty],
            ) -> Result<(), TensorRandError> {
                let Some((slices, chunk_len)) = filler.chunk_plan(values.len()) else {
                    return Ok(());
                };
                let rngs = &mut filler.rngs[..slices];
                let lanes_per_job = random_lanes_per_job(slices);

                match filler.kind {
                    RandType::Uniform { low, high } => {
                        let (low, high) = (low as $ty, high as $ty);
                        let dist = Uniform::new(low, high).map_err(|_| {
                            TensorRandError::InvalidUniformBounds {
                                low: low as f64,
                                high: high as f64,
                            }
                        })?;
                        values
                            .par_chunks_mut(chunk_len)
                            .zip(rngs.par_iter_mut())
                            .with_min_len(lanes_per_job)
                            .for_each(|(chunk, rng)| rng.fill_sample(chunk, &dist));
                    }
                    RandType::Normal { mean, std } => {
                        let (mean, std) = (mean as $ty, std as $ty);
                        if !(std.is_finite() && std >= 0.0) {
                            return Err(TensorRandError::InvalidNormalStd { std: std as f64 });
                        }
                        if std == 0.0 {
                            values
                                .par_chunks_mut(chunk_len)
                                .with_min_len(lanes_per_job)
                                .for_each(|chunk| chunk.fill(mean));
                            return Ok(());
                        }
                        let dist = Normal::new(mean, std)
                            .map_err(|_| TensorRandError::InvalidNormalStd { std: std as f64 })?;
                        values
                            .par_chunks_mut(chunk_len)
                            .zip(rngs.par_iter_mut())
                            .with_min_len(lanes_per_job)
                            .for_each(|(chunk, rng)| rng.fill_sample(chunk, &dist));
                    }
                    RandType::Bernoulli { p } => {
                        let dist = Bernoulli::new(p)
                            .map_err(|_| TensorRandError::InvalidBernoulliProbability { p })?;
                        values
                            .par_chunks_mut(chunk_len)
                            .zip(rngs.par_iter_mut())
                            .with_min_len(lanes_per_job)
                            .for_each(|(chunk, rng)| {
                                rng.fill_mapped_sample(chunk, &dist, |x| if x { 1.0 } else { 0.0 })
                            });
                    }
                    kind => return Err(unsupported::<$ty>(kind)),
                }

                Ok(())
            }
        }
    };
}
impl_float_random!(f64, fill_units, standard_normal);
impl_float_random!(f32, fill_units_f32, standard_normal_f32);

// ---------------------------- i64 ---------------------------------
impl TensorRandElement for i64 {
    fn try_fill_slice_indexed(
        _filler: &TensorRandFiller,
        _key: IndexedRng,
        _values: &mut [i64],
        _step: u64,
        _domain: u64,
        _components: usize,
    ) -> Result<(), TensorRandError> {
        Err(TensorRandError::UnsupportedDistribution {
            scalar: "i64",
            distribution: "indexed",
        })
    }

    fn try_fill_slice(
        filler: &mut TensorRandFiller,
        values: &mut [i64],
    ) -> Result<(), TensorRandError> {
        let Some((slices, chunk_len)) = filler.chunk_plan(values.len()) else {
            return Ok(());
        };
        let rngs = &mut filler.rngs[..slices];
        let lanes_per_job = random_lanes_per_job(slices);

        match filler.kind {
            RandType::UniformInt { low, high } => {
                let dist = Uniform::new_inclusive(low, high)
                    .map_err(|_| TensorRandError::InvalidUniformIntBounds { low, high })?;
                values
                    .par_chunks_mut(chunk_len)
                    .zip(rngs.par_iter_mut())
                    .with_min_len(lanes_per_job)
                    .for_each(|(chunk, rng)| rng.fill_sample(chunk, &dist));
            }
            RandType::Bernoulli { p } => {
                let dist = Bernoulli::new(p)
                    .map_err(|_| TensorRandError::InvalidBernoulliProbability { p })?;
                values
                    .par_chunks_mut(chunk_len)
                    .zip(rngs.par_iter_mut())
                    .with_min_len(lanes_per_job)
                    .for_each(|(chunk, rng)| {
                        rng.fill_mapped_sample(chunk, &dist, |x| if x { 1 } else { 0 })
                    });
            }
            kind => return Err(unsupported::<i64>(kind)),
        }

        Ok(())
    }
}

// ---------------------------- usize -------------------------------
impl TensorRandElement for usize {
    fn try_fill_slice_indexed(
        _filler: &TensorRandFiller,
        _key: IndexedRng,
        _values: &mut [usize],
        _step: u64,
        _domain: u64,
        _components: usize,
    ) -> Result<(), TensorRandError> {
        Err(TensorRandError::UnsupportedDistribution {
            scalar: "usize",
            distribution: "indexed",
        })
    }

    fn try_fill_slice(
        filler: &mut TensorRandFiller,
        values: &mut [usize],
    ) -> Result<(), TensorRandError> {
        let Some((slices, chunk_len)) = filler.chunk_plan(values.len()) else {
            return Ok(());
        };
        let rngs = &mut filler.rngs[..slices];
        let lanes_per_job = random_lanes_per_job(slices);

        match filler.kind {
            RandType::UniformInt { low, high } => {
                let (low_u, high_u) = match (usize::try_from(low), usize::try_from(high)) {
                    (Ok(lo), Ok(hi)) if lo <= hi => (lo, hi),
                    _ => {
                        return Err(TensorRandError::IntegerBoundsOutOfRange {
                            scalar: "usize",
                            low,
                            high,
                        });
                    }
                };
                let dist = Uniform::new_inclusive(low_u, high_u)
                    .map_err(|_| TensorRandError::InvalidUniformIntBounds { low, high })?;
                values
                    .par_chunks_mut(chunk_len)
                    .zip(rngs.par_iter_mut())
                    .with_min_len(lanes_per_job)
                    .for_each(|(chunk, rng)| rng.fill_sample(chunk, &dist));
            }
            RandType::Bernoulli { p } => {
                let dist = Bernoulli::new(p)
                    .map_err(|_| TensorRandError::InvalidBernoulliProbability { p })?;
                values
                    .par_chunks_mut(chunk_len)
                    .zip(rngs.par_iter_mut())
                    .with_min_len(lanes_per_job)
                    .for_each(|(chunk, rng)| {
                        rng.fill_mapped_sample(chunk, &dist, |value| if value { 1 } else { 0 })
                    });
            }
            kind => return Err(unsupported::<usize>(kind)),
        }

        Ok(())
    }
}

// ---------------------------- isize -------------------------------
impl TensorRandElement for isize {
    fn try_fill_slice_indexed(
        _filler: &TensorRandFiller,
        _key: IndexedRng,
        _values: &mut [isize],
        _step: u64,
        _domain: u64,
        _components: usize,
    ) -> Result<(), TensorRandError> {
        Err(TensorRandError::UnsupportedDistribution {
            scalar: "isize",
            distribution: "indexed",
        })
    }

    fn try_fill_slice(
        filler: &mut TensorRandFiller,
        values: &mut [isize],
    ) -> Result<(), TensorRandError> {
        let Some((slices, chunk_len)) = filler.chunk_plan(values.len()) else {
            return Ok(());
        };
        let rngs = &mut filler.rngs[..slices];
        let lanes_per_job = random_lanes_per_job(slices);

        match filler.kind {
            RandType::UniformInt { low, high } => {
                if isize::try_from(low).is_err() || isize::try_from(high).is_err() {
                    return Err(TensorRandError::IntegerBoundsOutOfRange {
                        scalar: "isize",
                        low,
                        high,
                    });
                }
                let dist = Uniform::<i64>::new_inclusive(low, high)
                    .map_err(|_| TensorRandError::InvalidUniformIntBounds { low, high })?;
                values
                    .par_chunks_mut(chunk_len)
                    .zip(rngs.par_iter_mut())
                    .with_min_len(lanes_per_job)
                    .for_each(|(chunk, rng)| rng.fill_mapped_sample(chunk, &dist, |x| x as isize));
            }
            RandType::Bernoulli { p } => {
                let dist = Bernoulli::new(p)
                    .map_err(|_| TensorRandError::InvalidBernoulliProbability { p })?;
                values
                    .par_chunks_mut(chunk_len)
                    .zip(rngs.par_iter_mut())
                    .with_min_len(lanes_per_job)
                    .for_each(|(chunk, rng)| {
                        rng.fill_mapped_sample(chunk, &dist, |value| if value { 1 } else { 0 })
                    });
            }
            kind => return Err(unsupported::<isize>(kind)),
        }

        Ok(())
    }
}

// Newly supported widths sample directly into their target primitive type.
macro_rules! integer_random {
    ($($ty:ty),* $(,)?) => {$(
        impl TensorRandElement for $ty {
            fn try_fill_slice_indexed(_: &TensorRandFiller, _:IndexedRng, _: &mut [Self], _:u64, _:u64, _:usize)->Result<(),TensorRandError> {
                Err(TensorRandError::UnsupportedDistribution {scalar:stringify!($ty),distribution:"indexed"})
            }
            fn try_fill_slice(filler:&mut TensorRandFiller,values:&mut [Self])->Result<(),TensorRandError> {
                let Some((slices,chunk_len))=filler.chunk_plan(values.len()) else { return Ok(()) };
                let lanes_per_job=random_lanes_per_job(slices);
                let rngs=&mut filler.rngs[..slices];
                match filler.kind {
                    RandType::UniformInt {low,high} => {
                        let (low_t,high_t)=match (low.try_cast::<Self>(),high.try_cast::<Self>()) {
                            (Ok(low_t),Ok(high_t)) => (low_t,high_t),
                            _ => return Err(TensorRandError::IntegerBoundsOutOfRange {scalar:stringify!($ty),low,high}),
                        };
                        let dist=Uniform::<Self>::new_inclusive(low_t,high_t).map_err(|_|TensorRandError::InvalidUniformIntBounds {low,high})?;
                        values.par_chunks_mut(chunk_len).zip(rngs.par_iter_mut()).with_min_len(lanes_per_job)
                            .for_each(|(chunk,rng)|rng.fill_sample(chunk,&dist));
                    }
                    RandType::Bernoulli {p} => {
                        let dist=Bernoulli::new(p).map_err(|_|TensorRandError::InvalidBernoulliProbability {p})?;
                        values.par_chunks_mut(chunk_len).zip(rngs.par_iter_mut()).with_min_len(lanes_per_job)
                            .for_each(|(chunk,rng)|rng.fill_mapped_sample(chunk,&dist,|value|if value {1} else {0}));
                    }
                    kind=>return Err(unsupported::<Self>(kind)),
                }
                Ok(())
            }
        }
    )*};
}
integer_random!(i8, i16, i32, i128, u8, u16, u32, u64, u128);
