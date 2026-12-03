//! Explicit random identities, indexed coordinates and deferred initialization.
mod identity;
mod range;
pub use identity::{IndexedRng, RandomReal, ResolvedRng, RngError, RngMethod, domain};

#[cfg(all(test, feature = "cpu"))]
mod binding_tests;
mod initialization;
pub use initialization::{IndexedBernoulli, IndexedNormal, IndexedUniform, RandomCoordinates};
#[cfg(feature = "random-streams")]
mod stream;
#[cfg(feature = "random-streams")]
pub use stream::{NativeDistribution, NativeRandomStream, RandomSample, RandomStreamLayout};
#[cfg(feature = "random-streams")]
mod seeded;
#[cfg(feature = "random-streams")]
pub use seeded::{
    SeededBernoulli, SeededNormal, SeededUniform, SeededUniformInteger, seeded_bernoulli,
    seeded_normal, seeded_uniform, seeded_uniform_integer,
};
