//! Explicitly resolved random identities and coordinate mappings.
//!
//! Every public stochastic API accepts [`ResolvedRng`]. This crate never chooses a
//! hidden seed or method on behalf of a caller. Applications may construct a
//! reproducible value with [`ResolvedRng::new`] or explicitly request host
//! entropy with [`ResolvedRng::from_entropy`].

use std::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Stable FNV-1a-64 hash of the exact UTF-8 bytes of a purpose name.
///
/// Use a fully qualified name such as `my_crate.module.purpose.v1`. Names are
/// case sensitive and are not normalized. This is a reproducibility convention,
/// not a collision-free registry or a cryptographic hash. Compare application
/// domains with the application's reserved stream registry when defining a stream.
pub const fn domain(name: &str) -> u64 {
    let bytes = name.as_bytes();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut index = 0;
    while index < bytes.len() {
        hash = (hash ^ bytes[index] as u64).wrapping_mul(0x0000_0100_0000_01b3);
        index += 1;
    }
    hash
}

/// Named methods supported by the indexed or native stateful random APIs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(Deserialize, Serialize),
    serde(rename_all = "snake_case")
)]
pub enum RngMethod {
    /// Schedule-independent SplitMix64 coordinate mapping, version one.
    IndexedSplitMix64,
    /// PCG64 stateful method identity.
    Pcg64,
    /// Multiplicative PCG64 stateful method identity.
    Pcg64Mcg,
    /// rand SmallRng stateful method identity.
    SmallRng,
    /// ChaCha with 8 rounds; stateful stream identity.
    ChaCha8,
    /// ChaCha with 12 rounds; stateful stream identity.
    ChaCha12,
    /// ChaCha with 20 rounds; stateful stream identity.
    ChaCha20,
}

impl RngMethod {
    /// Stable method identifier for scientific provenance.
    pub const fn name(self) -> &'static str {
        match self {
            Self::IndexedSplitMix64 => "splitmix64_indexed",
            Self::Pcg64 => "pcg64",
            Self::Pcg64Mcg => "pcg64_mcg",
            Self::SmallRng => "small_rng",
            Self::ChaCha8 => "chacha8",
            Self::ChaCha12 => "chacha12",
            Self::ChaCha20 => "chacha20",
        }
    }

    /// Sequence-affecting implementation version.
    pub const fn version(self) -> &'static str {
        match self {
            Self::IndexedSplitMix64 => "1",
            Self::Pcg64 | Self::Pcg64Mcg => "rand_pcg-0.10.3",
            Self::SmallRng => "rand-0.10.4",
            Self::ChaCha8 | Self::ChaCha12 | Self::ChaCha20 => "rand_chacha-0.10",
        }
    }

    /// Stable encoding used for the root seed.
    pub const fn seed_encoding(self) -> &'static str {
        "u64_decimal"
    }

    /// Parses a user-facing method name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "indexed" | "splitmix64" | "splitmix64_indexed" => Some(Self::IndexedSplitMix64),
            "pcg64" => Some(Self::Pcg64),
            "pcg64mcg" | "pcg64_mcg" | "pcg64-fast" | "pcg64fast" => Some(Self::Pcg64Mcg),
            "small" | "small_rng" | "smallrng" => Some(Self::SmallRng),
            "chacha8" | "chacha8rng" => Some(Self::ChaCha8),
            "chacha12" | "chacha12rng" => Some(Self::ChaCha12),
            "chacha20" | "chacha20rng" | "chacha" => Some(Self::ChaCha20),
            _ => None,
        }
    }
}

/// A concrete seed and RNG method accepted by every PiP stochastic API.
///
/// This type contains no defaults or unresolved options. In a workflow-driven
/// application, adapt the workflow seed into this type at the application
/// boundary and retain the value as part of the run provenance.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(Deserialize, Serialize),
    serde(deny_unknown_fields)
)]
pub struct ResolvedRng {
    seed: u64,
    method: RngMethod,
}

impl ResolvedRng {
    /// Constructs reproducible randomness from an explicit seed and method.
    pub const fn new(seed: u64, method: RngMethod) -> Self {
        Self { seed, method }
    }

    /// Explicitly chooses a seed from host entropy.
    pub fn from_entropy(method: RngMethod) -> std::io::Result<Self> {
        use std::io::Read;
        let mut bytes = [0; 8];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        Ok(Self::new(u64::from_ne_bytes(bytes), method))
    }

    /// Explicit root seed.
    pub const fn seed(self) -> u64 {
        self.seed
    }

    /// Explicit algorithm identity.
    pub const fn method(self) -> RngMethod {
        self.method
    }

    /// Returns the seed in the stable encoding reported by the method.
    pub fn encode_seed(self) -> String {
        self.seed.to_string()
    }

    /// Validates that a component implements this resolved method.
    pub fn ensure_supported(
        self,
        component: &'static str,
        supported_methods: &[RngMethod],
    ) -> Result<Self, RngError> {
        if supported_methods.contains(&self.method) {
            Ok(self)
        } else {
            Err(RngError::UnsupportedMethod {
                component,
                method: self.method,
            })
        }
    }
}

/// Invalid use of a resolved RNG method.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RngError {
    /// The explicitly selected method has no implementation in this operation.
    UnsupportedMethod {
        /// Mathematical operation rejecting this method.
        component: &'static str,
        /// Rejected method, retained for provenance.
        method: RngMethod,
    },
}

impl fmt::Display for RngError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedMethod { component, method } => write!(
                formatter,
                "RNG method `{}` is not supported by {component}",
                method.name()
            ),
        }
    }
}

impl std::error::Error for RngError {}

/// Application calculations propagate RNG capability failures through the common
/// mathematical error boundary; direct RNG callers retain the structured error.
impl From<RngError> for crate::Error {
    fn from(error: RngError) -> Self {
        Self::new(crate::ErrorKind::Unsupported, error.to_string())
    }
}

/// Schedule-independent indexed randomness.
///
/// Each value is a pure function of the resolved RNG and the five supplied
/// coordinates, so results do not depend on Rayon scheduling.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize), serde(transparent))]
pub struct IndexedRng(ResolvedRng);

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for IndexedRng {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(ResolvedRng::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

impl IndexedRng {
    /// Validates that the resolved method implements indexed randomness.
    /// Deserialization applies the same validation and retains the wire format.
    pub fn new(rng: ResolvedRng) -> Result<Self, RngError> {
        rng.ensure_supported("IndexedRng", &[RngMethod::IndexedSplitMix64])
            .map(Self)
    }

    /// Fully resolved identity underlying these coordinates.
    pub const fn resolved_rng(self) -> ResolvedRng {
        self.0
    }

    /// Maps one random coordinate to a uniform floating-point value in `[0, 1)`.
    fn unit_f64(self, step: u64, domain: u64, item: u64, component: u64, draw: u64) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.indexed_word(step, domain, item, component, draw) >> 11) as f64) * SCALE
    }

    /// Maps the high 24 bits of the same indexed word into `[0, 1)` in f32.
    fn unit_f32(self, step: u64, domain: u64, item: u64, component: u64, draw: u64) -> f32 {
        ((self.indexed_word(step, domain, item, component, draw) >> 40) as f32)
            * (1.0 / (1_u32 << 24) as f32)
    }

    /// Native single-precision Box-Muller mapping on the same indexed coordinates.
    fn standard_normal_f32(self, step: u64, domain: u64, item: u64, component: u64) -> f32 {
        let word = self.indexed_word(step, domain, item, component, 0) >> 41;
        let u1 = (word as f32 + 0.5) / (1_u32 << 23) as f32;
        let u2 = self.unit_f32(step, domain, item, component, 1);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Representation-specific uniform mapping, specialized at compile time.
    pub fn unit_as<F: RandomReal>(
        self,
        step: u64,
        domain: u64,
        item: u64,
        component: u64,
        draw: u64,
    ) -> F {
        F::unit(self, step, domain, item, component, draw)
    }

    /// Representation-specific normal mapping, specialized at compile time.
    pub fn standard_normal_as<F: RandomReal>(
        self,
        step: u64,
        domain: u64,
        item: u64,
        component: u64,
    ) -> F {
        F::normal(self, step, domain, item, component)
    }

    /// Maps indexed words uniformly into `0..upper` using Lemire rejection.
    pub fn uniform_index(
        self,
        step: u64,
        domain: u64,
        item: u64,
        component: u64,
        upper: usize,
    ) -> Option<usize> {
        self.integer_below(step, domain, item, component, upper as u128)
            .ok()
            .and_then(|ordinal| usize::try_from(ordinal).ok())
    }

    /// Exact nonnegative Integer mass uses the same indexed word mapping without narrowing to pointer width.
    /// Sampling algorithms share this implementation; it creates no advancing stream or worker pool.
    pub(in crate::algorithm) fn integer_below(
        self,
        iteration: u64,
        stream: u64,
        item: u64,
        component: u64,
        upper: u128,
    ) -> crate::Result<u128> {
        super::range::below(upper, 0, |draw| {
            self.indexed_word(iteration, stream, item, component, draw)
        })
    }

    /// Returns one deterministic standard-normal sample via Box-Muller.
    fn standard_normal(self, step: u64, domain: u64, item: u64, component: u64) -> f64 {
        const DENOMINATOR: f64 = (1_u64 << 53) as f64;
        let word = self.indexed_word(step, domain, item, component, 0) >> 11;
        let u1 = ((word as f64) + 0.5) / DENOMINATOR;
        let u2 = self.unit_f64(step, domain, item, component, 1);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub(crate) fn indexed_word(
        self,
        step: u64,
        domain: u64,
        item: u64,
        component: u64,
        draw: u64,
    ) -> u64 {
        self.prepare(step, domain).word(item, component, draw)
    }

    /// Hoists the shared seed, step and domain without changing coordinate mixing.
    fn prepare(self, step: u64, domain: u64) -> PreparedIndexedRng {
        let state = splitmix64(self.0.seed ^ 0x6a09_e667_f3bc_c909);
        PreparedIndexedRng(mix_coordinate(mix_coordinate(state, step), domain))
    }
}

/// Operation-local prefix; never serialized or used as a different RNG method.
#[derive(Clone, Copy)]
struct PreparedIndexedRng(u64);
impl PreparedIndexedRng {
    fn word(self, item: u64, component: u64, draw: u64) -> u64 {
        mix_coordinate(
            mix_coordinate(mix_coordinate(self.0, item), component),
            draw,
        )
    }
}

#[inline]
fn mix_coordinate(state: u64, coordinate: u64) -> u64 {
    splitmix64(state ^ splitmix64(coordinate.wrapping_add(0x9e37_79b9_7f4a_7c15)))
}

#[inline]
const fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Supported native random component; precision is selected once at the object boundary.
/// The implementation is sealed to f32/f64 and has no implicit precision conversion.
pub trait RandomReal:
    crate::scalar::Representation<Domain = crate::domain::Real> + sealed::Random
{
}
mod sealed {
    use super::IndexedRng;
    pub trait Random: Sized {
        fn unit(
            rng: IndexedRng,
            step: u64,
            domain: u64,
            item: u64,
            component: u64,
            draw: u64,
        ) -> Self;
        fn normal(rng: IndexedRng, step: u64, domain: u64, item: u64, component: u64) -> Self;
    }
    impl Random for f32 {
        fn unit(
            rng: IndexedRng,
            step: u64,
            domain: u64,
            item: u64,
            component: u64,
            draw: u64,
        ) -> Self {
            rng.unit_f32(step, domain, item, component, draw)
        }
        fn normal(rng: IndexedRng, step: u64, domain: u64, item: u64, component: u64) -> Self {
            rng.standard_normal_f32(step, domain, item, component)
        }
    }
    impl Random for f64 {
        fn unit(
            rng: IndexedRng,
            step: u64,
            domain: u64,
            item: u64,
            component: u64,
            draw: u64,
        ) -> Self {
            rng.unit_f64(step, domain, item, component, draw)
        }
        fn normal(rng: IndexedRng, step: u64, domain: u64, item: u64, component: u64) -> Self {
            rng.standard_normal(step, domain, item, component)
        }
    }
}
impl RandomReal for f32 {}
impl RandomReal for f64 {}
