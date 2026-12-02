//! Stateful native interoperability preserves deterministic PiP lane partitioning.
use super::{ResolvedRng, RngMethod};
use crate::{Error, ErrorKind, Result, scalar::Representation};
use rand::{SeedableRng, rngs::SmallRng};
use rand_chacha::{ChaCha8Rng, ChaCha12Rng, ChaCha20Rng};
use rand_distr::{Bernoulli, Distribution, Normal, Uniform};
use rand_pcg::{Pcg64, Pcg64Mcg};

/// Distribution parameters already in the native stream's fixed representation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NativeDistribution<R> {
    /// Real uniform distribution on [minimum, maximum).
    Uniform {
        /// Finite inclusive lower endpoint.
        minimum: R,
        /// Finite exclusive upper endpoint greater than the minimum.
        maximum: R,
    },
    /// Real normal distribution; zero deviation does not advance the stream.
    Normal {
        /// Finite mean.
        mean: R,
        /// Finite nonnegative standard deviation.
        standard_deviation: R,
    },
    /// Exact integer uniform distribution on an inclusive native interval.
    UniformInteger {
        /// Inclusive lower endpoint.
        minimum: R,
        /// Inclusive upper endpoint no smaller than the minimum.
        maximum: R,
    },
    /// Zero/one outcomes using rand's explicitly binary64 native probability ABI.
    /// Mathematical Bernoulli recipes instead bind their Scalar<Real> once.
    Bernoulli {
        /// Finite probability in [0, 1].
        probability: f64,
    },
}
/// Versioned stream partition, independent of worker count; call shapes affect replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RandomStreamLayout {
    /// PiP v1 partitions into at most 32 deterministic contiguous lanes.
    PipVersion1,
}
impl RandomStreamLayout {
    fn lanes(self) -> usize {
        match self {
            Self::PipVersion1 => 32,
        }
    }
}
/// Registered native sample type; admissible distributions are checked before drawing.
#[allow(
    private_bounds,
    reason = "native distribution lowering is a closed precision protocol"
)]
pub trait RandomSample: Representation + sealed::Sample {}
mod sealed {
    use super::*;
    pub(super) trait Sample: Sized {
        fn fill(
            distribution: NativeDistribution<Self>,
            engines: &mut [Engine],
            values: &mut [Self],
        ) -> Result<()>;
    }
    macro_rules! field {($($native:ty),*)=>{$(
        impl Sample for $native {
            fn fill(distribution:NativeDistribution<Self>,engines:&mut[Engine],values:&mut[Self])->Result<()> {
                match distribution {
                    NativeDistribution::Uniform{minimum,maximum}=>{
                        if !minimum.is_finite() || !maximum.is_finite() || minimum>=maximum {return Err(invalid("uniform endpoints must be finite with minimum < maximum"));}
                        let distribution=Uniform::new(minimum,maximum).map_err(|_|invalid("uniform interval exceeds its native finite range"))?;
                        fill(engines,values,&distribution,|value|value);
                    },
                    NativeDistribution::Normal{mean,standard_deviation}=>{
                        if !mean.is_finite() || !standard_deviation.is_finite() || standard_deviation<0. {return Err(invalid("normal mean must be finite and deviation finite and nonnegative"));}
                        if standard_deviation==0. {values.fill(mean);return Ok(());}
                        let distribution=Normal::new(mean,standard_deviation).map_err(|_|invalid("invalid native normal distribution"))?;
                        fill(engines,values,&distribution,|value|value);
                    },
                    NativeDistribution::Bernoulli{probability}=>{let distribution=Bernoulli::new(probability).map_err(|_|invalid("Bernoulli probability must be finite in [0, 1]"))?;fill(engines,values,&distribution,|value|if value {1.}else{0.});},
                    NativeDistribution::UniformInteger{..}=>return Err(invalid("integer uniform sampling requires an Integer representation")),
                }
                if values.iter().any(|value|!value.is_finite()) {return Err(Error::new(ErrorKind::Overflow,"native random distribution produced a nonfinite value"));}Ok(())
            }
        }
        impl RandomSample for $native {}
    )*};}
    field!(f32, f64);
    macro_rules! integer {($($native:ty),*)=>{$(
        impl Sample for $native {
            fn fill(distribution:NativeDistribution<Self>,engines:&mut[Engine],values:&mut[Self])->Result<()> {
                match distribution {
                    NativeDistribution::UniformInteger{minimum,maximum}=>{
                        let distribution=Uniform::new_inclusive(minimum,maximum).map_err(|_|invalid("integer uniform bounds require minimum <= maximum"))?;
                        fill(engines,values,&distribution,|value|value);
                    },
                    NativeDistribution::Bernoulli{probability}=>{let distribution=Bernoulli::new(probability).map_err(|_|invalid("Bernoulli probability must be finite in [0, 1]"))?;fill(engines,values,&distribution,|value|if value {1}else{0});},
                    _=>return Err(invalid("an Integer stream admits inclusive integer uniform or Bernoulli sampling")),
                }Ok(())
            }
        }
        impl RandomSample for $native {}
    )*};}
    integer!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128, usize);
    impl Sample for isize {
        fn fill(
            distribution: NativeDistribution<Self>,
            engines: &mut [Engine],
            values: &mut [Self],
        ) -> Result<()> {
            match distribution {
                NativeDistribution::UniformInteger { minimum, maximum } => {
                    // rand 0.10 has no isize sampler. These exact endpoint embeddings retain
                    // PiP's i64 distribution ABI; every sampled value lies in the native bounds.
                    let distribution = Uniform::new_inclusive(minimum as i64, maximum as i64)
                        .map_err(|_| {
                            invalid("integer uniform bounds require minimum <= maximum")
                        })?;
                    fill(engines, values, &distribution, |value| value as isize);
                }
                NativeDistribution::Bernoulli { probability } => {
                    let distribution = Bernoulli::new(probability)
                        .map_err(|_| invalid("Bernoulli probability must be finite in [0, 1]"))?;
                    fill(
                        engines,
                        values,
                        &distribution,
                        |value| if value { 1 } else { 0 },
                    );
                }
                _ => {
                    return Err(invalid(
                        "an Integer stream admits inclusive integer uniform or Bernoulli sampling",
                    ));
                }
            }
            Ok(())
        }
    }
    impl RandomSample for isize {}
    impl Sample for bool {
        fn fill(
            distribution: NativeDistribution<Self>,
            engines: &mut [Engine],
            values: &mut [Self],
        ) -> Result<()> {
            let NativeDistribution::Bernoulli { probability } = distribution else {
                return Err(invalid("Boolean sampling admits only Bernoulli outcomes"));
            };
            let distribution = Bernoulli::new(probability)
                .map_err(|_| invalid("Bernoulli probability must be finite in [0, 1]"))?;
            fill(engines, values, &distribution, |value| value);
            Ok(())
        }
    }
    impl RandomSample for bool {}
    macro_rules! complex {($($component:ty),*)=>{$(
        impl Sample for crate::scalar::ComplexValue<$component> {
            fn fill(distribution:NativeDistribution<Self>,engines:&mut[Engine],values:&mut[Self])->Result<()> {
                let NativeDistribution::Bernoulli{probability}=distribution else{return Err(invalid("Complex stream initialization requires an explicit Cartesian distribution or Bernoulli outcomes"));};
                let distribution=Bernoulli::new(probability).map_err(|_|invalid("Bernoulli probability must be finite in [0, 1]"))?;
                fill(engines,values,&distribution,|value|Self::new(if value {1.}else{0.},0.));Ok(())
            }
        }
        impl RandomSample for crate::scalar::ComplexValue<$component> {}
    )*};}
    complex!(f32, f64);
}
/// Owned stateful native stream with fixed sample type and immutable RNG identity.
/// It never creates a worker pool. For compute-admitted retained/checkpointed mathematics,
/// use indexed recipes with an authoritative counter instead of hidden host stream state.
#[derive(Clone)]
pub struct NativeRandomStream<R: RandomSample> {
    identity: ResolvedRng,
    layout: RandomStreamLayout,
    distribution: NativeDistribution<R>,
    engines: Vec<Engine>,
}
impl<R: RandomSample> NativeRandomStream<R> {
    /// Selects sample type once and resolves a stateful method without an entropy fallback.
    pub fn new(
        identity: ResolvedRng,
        distribution: NativeDistribution<R>,
        layout: RandomStreamLayout,
    ) -> Result<Self> {
        if identity.method() == RngMethod::IndexedSplitMix64 {
            return Err(invalid(
                "a stateful native stream requires a stateful method; use indexed recipes for indexed coordinates",
            ));
        }
        let mut master = SmallRng::seed_from_u64(identity.seed());
        let engines = (0..layout.lanes())
            .map(|_| Engine::new(identity.method(), &mut master))
            .collect();
        let mut result = Self {
            identity,
            layout,
            distribution,
            engines,
        };
        result.validate(distribution)?;
        Ok(result)
    }
    fn validate(&mut self, distribution: NativeDistribution<R>) -> Result<()> {
        R::fill(distribution, &mut self.engines, &mut [])
    }
    /// Reports method/version/seed identity; partition and call shapes also affect replay.
    pub fn resolved_rng(&self) -> ResolvedRng {
        self.identity
    }
    /// Reports the fixed versioned lane mapping.
    pub fn layout(&self) -> RandomStreamLayout {
        self.layout
    }
    /// Reads the current explicitly represented distribution.
    pub fn distribution(&self) -> NativeDistribution<R> {
        self.distribution
    }
    /// Validates parameters without advancing engines or rebinding sample precision.
    pub fn set_distribution(&mut self, distribution: NativeDistribution<R>) -> Result<()> {
        self.validate(distribution)?;
        self.distribution = distribution;
        Ok(())
    }
    /// Preserves both native destination and stream state on any failure.
    /// The staging vector and cloned lanes are part of this convenience operation's cost.
    pub fn fill_slice(&mut self, values: &mut [R]) -> Result<()> {
        let mut engines = self.engines.clone();
        let mut pending = values.to_vec();
        R::fill(self.distribution, &mut engines, &mut pending)?;
        values.copy_from_slice(&pending);
        self.engines = engines;
        Ok(())
    }
}
fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::Domain, message)
}
/// Accounts for caller-independent staging and both live engine banks before a mathematical launch.
pub(super) fn workspace_bytes<R>(length: usize) -> Result<usize> {
    length
        .checked_mul(size_of::<R>())
        .and_then(|bytes| bytes.checked_mul(2))
        .and_then(|bytes| {
            bytes.checked_add(2 * RandomStreamLayout::PipVersion1.lanes() * size_of::<Engine>())
        })
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "random stream workspace overflows metadata",
            )
        })
}
#[derive(Clone)]
enum Engine {
    Small(SmallRng),
    Pcg64(Pcg64),
    Pcg64Mcg(Pcg64Mcg),
    ChaCha8(ChaCha8Rng),
    ChaCha12(ChaCha12Rng),
    ChaCha20(ChaCha20Rng),
}
impl Engine {
    fn new(method: RngMethod, master: &mut SmallRng) -> Self {
        match method {
            RngMethod::SmallRng => Self::Small(SmallRng::from_rng(master)),
            RngMethod::Pcg64 => Self::Pcg64(Pcg64::from_rng(master)),
            RngMethod::Pcg64Mcg => Self::Pcg64Mcg(Pcg64Mcg::from_rng(master)),
            RngMethod::ChaCha8 => Self::ChaCha8(ChaCha8Rng::from_rng(master)),
            RngMethod::ChaCha12 => Self::ChaCha12(ChaCha12Rng::from_rng(master)),
            RngMethod::ChaCha20 => Self::ChaCha20(ChaCha20Rng::from_rng(master)),
            RngMethod::IndexedSplitMix64 => unreachable!("validated stateful method"),
        }
    }
    fn fill<R, S, D: Distribution<S>>(
        &mut self,
        values: &mut [R],
        distribution: &D,
        map: impl Fn(S) -> R,
    ) {
        macro_rules! run {
            ($engine:ident) => {
                for value in values {
                    *value = map(distribution.sample($engine));
                }
            };
        }
        match self {
            Self::Small(engine) => run!(engine),
            Self::Pcg64(engine) => run!(engine),
            Self::Pcg64Mcg(engine) => run!(engine),
            Self::ChaCha8(engine) => run!(engine),
            Self::ChaCha12(engine) => run!(engine),
            Self::ChaCha20(engine) => run!(engine),
        }
    }
}
fn fill<R, S, D: Distribution<S>>(
    engines: &mut [Engine],
    values: &mut [R],
    distribution: &D,
    map: impl Fn(S) -> R + Copy,
) {
    if values.is_empty() {
        return;
    }
    let lanes = engines.len().min(values.len());
    let chunk = values.len().div_ceil(lanes);
    for (values, engine) in values.chunks_mut(chunk).zip(&mut engines[..lanes]) {
        engine.fill(values, distribution, map);
    }
}
