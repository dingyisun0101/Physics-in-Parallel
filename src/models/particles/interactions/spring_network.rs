//! Validated undirected spring interactions for canonical particle state.

use crate::math::scalar::RealScalar;
use core::fmt;
use std::collections::HashSet;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::engines::soa::interaction::InteractionOrder;
use crate::engines::soa::phys_obj::PhysObj;
use crate::engines::soa::{Interaction, InteractionError};
use crate::models::laws::{Spring, SpringLawError};
use crate::models::particles::attrs::{ATTR_A, ATTR_R, ParticleSelection};
use crate::models::particles::state::{
    BorrowedMasks, ParticleStateError, mask_labels, validate_scalar_shape, validate_vector_attr,
};

/// Errors returned by spring-network operations.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SpringNetworkError {
    State(ParticleStateError),
    Law(SpringLawError),
    SelfPair {
        particle: usize,
    },
    ParticleCountOverflow {
        particle: usize,
    },
    DuplicatePair {
        pair: (usize, usize),
    },
    EndpointOutOfBounds {
        particle: usize,
        particle_count: usize,
    },
    InvalidInverseMass {
        particle: usize,
        value: f64,
    },
    InternalInvariant {
        message: String,
    },
}

impl From<ParticleStateError> for SpringNetworkError {
    fn from(error: ParticleStateError) -> Self {
        Self::State(error)
    }
}

impl From<SpringLawError> for SpringNetworkError {
    fn from(error: SpringLawError) -> Self {
        Self::Law(error)
    }
}

impl fmt::Display for SpringNetworkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => write!(formatter, "invalid particle state: {error}"),
            Self::Law(error) => write!(formatter, "invalid spring law: {error}"),
            Self::SelfPair { particle } => {
                write!(formatter, "spring pair cannot repeat particle {particle}")
            }
            Self::ParticleCountOverflow { particle } => write!(
                formatter,
                "spring endpoint {particle} cannot be represented as a particle-count bound"
            ),
            Self::DuplicatePair { pair } => {
                write!(formatter, "spring batch contains duplicate pair {pair:?}")
            }
            Self::EndpointOutOfBounds {
                particle,
                particle_count,
            } => write!(
                formatter,
                "spring endpoint {particle} is outside particle state with {particle_count} particles"
            ),
            Self::InvalidInverseMass { particle, value } => write!(
                formatter,
                "inverse mass at particle {particle} must be finite and non-negative; got {value}"
            ),
            Self::InternalInvariant { message } => {
                write!(formatter, "spring-network invariant failed: {message}")
            }
        }
    }
}

impl std::error::Error for SpringNetworkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            Self::Law(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: RealScalar"))]
struct SpringRecord<F: RealScalar> {
    pair: (usize, usize),
    law: Spring<F>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields, bound(deserialize = "F: RealScalar"))]
struct SpringNetworkDocument<F: RealScalar> {
    springs: Vec<SpringRecord<F>>,
}

/// Sparse undirected collection keyed by particle pairs.
#[derive(Debug, Clone)]
pub struct SpringNetwork<F: RealScalar = f64> {
    springs: Interaction<Spring<F>>,
}

impl<F: RealScalar> Default for SpringNetwork<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: RealScalar> Serialize for SpringNetwork<F> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        SpringNetworkDocument {
            springs: self
                .iter()
                .map(|(pair, law)| SpringRecord { pair, law: *law })
                .collect(),
        }
        .serialize(serializer)
    }
}

impl<'de, F: RealScalar> Deserialize<'de> for SpringNetwork<F> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let document = SpringNetworkDocument::<F>::deserialize(deserializer)?;
        let mut seen = HashSet::with_capacity(document.springs.len());
        let mut network = Self::with_capacity(document.springs.len());
        for record in document.springs {
            let pair = canonical_pair(record.pair);
            if !seen.insert(pair) {
                return Err(serde::de::Error::custom(
                    SpringNetworkError::DuplicatePair { pair },
                ));
            }
            network
                .insert(pair, record.law)
                .map_err(serde::de::Error::custom)?;
        }
        Ok(network)
    }
}

impl<F: RealScalar> SpringNetwork<F> {
    pub fn new() -> Self {
        Self {
            springs: Interaction::new(0, InteractionOrder::Unordered),
        }
    }

    /// Reserves edge storage without imposing a particle count.
    pub fn with_capacity(edge_capacity: usize) -> Self {
        let mut network = Self::new();
        network.springs.reserve(edge_capacity);
        network
    }

    pub fn len(&self) -> usize {
        self.springs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.springs.is_empty()
    }

    /// Smallest particle count capable of containing every current endpoint.
    pub fn minimum_particle_count(&self) -> usize {
        self.iter()
            .map(|((i, j), _)| i.max(j))
            .max()
            .map_or(0, |particle| particle + 1)
    }

    /// Inserts or replaces one pair after validating the complete request.
    pub fn insert(
        &mut self,
        pair: (usize, usize),
        law: Spring<F>,
    ) -> Result<Option<Spring<F>>, SpringNetworkError> {
        law.validate()?;
        let pair = validate_pair(pair)?;
        let needed = pair
            .1
            .checked_add(1)
            .ok_or(SpringNetworkError::ParticleCountOverflow { particle: pair.1 })?;
        let previous = self.get(pair).copied();
        self.ensure_particle_bound(needed)?;
        self.springs
            .set_pair(pair.0, pair.1, law)
            .map_err(invariant)?;
        Ok(previous)
    }

    /// Applies a batch atomically. Duplicate pairs in the batch are rejected.
    pub fn insert_many(
        &mut self,
        entries: impl IntoIterator<Item = ((usize, usize), Spring<F>)>,
    ) -> Result<(), SpringNetworkError> {
        let mut checked = Vec::new();
        let mut seen = HashSet::new();
        let mut needed = self.springs.n_objects();
        for (pair, law) in entries {
            law.validate()?;
            let pair = validate_pair(pair)?;
            if !seen.insert(pair) {
                return Err(SpringNetworkError::DuplicatePair { pair });
            }
            needed = needed.max(
                pair.1
                    .checked_add(1)
                    .ok_or(SpringNetworkError::ParticleCountOverflow { particle: pair.1 })?,
            );
            checked.push((pair, law));
        }

        self.ensure_particle_bound(needed)?;
        self.springs.reserve(checked.len());
        for (pair, law) in checked {
            self.springs
                .set_pair(pair.0, pair.1, law)
                .map_err(invariant)?;
        }
        Ok(())
    }

    pub fn get(&self, pair: (usize, usize)) -> Option<&Spring<F>> {
        let pair = canonical_pair(pair);
        if pair.1 >= self.springs.n_objects() || pair.0 == pair.1 {
            return None;
        }
        self.springs.get_pair(pair.0, pair.1).ok().flatten()
    }

    pub fn remove(
        &mut self,
        pair: (usize, usize),
    ) -> Result<Option<Spring<F>>, SpringNetworkError> {
        let pair = canonical_pair(pair);
        if pair.1 >= self.springs.n_objects() || pair.0 == pair.1 {
            return Ok(None);
        }
        Ok(self
            .springs
            .remove_pair(pair.0, pair.1)
            .map_err(invariant)?
            .map(|(_, law)| law))
    }

    pub fn iter(&self) -> impl Iterator<Item = ((usize, usize), &Spring<F>)> + '_ {
        self.springs
            .iter()
            .filter(|(_, nodes, _)| nodes.nodes.len() == 2)
            .map(|(_, nodes, law)| ((nodes.nodes[0], nodes.nodes[1]), law))
    }

    pub fn clear(&mut self) {
        self.springs.clear();
    }

    /// Adds Hooke-law acceleration contributions to canonical particle state.
    /// Accumulates contributions directly in stable edge-slot order after
    /// validating all endpoints and inverse masses. Dense state needs no full
    /// scratch. Adding each edge to existing acceleration can round differently
    /// from summing a temporary contribution column first. Shared destinations
    /// are updated serially; no per-worker full-system buffers are allocated.
    pub fn apply(
        &self,
        objects: &mut PhysObj,
        selection: ParticleSelection,
    ) -> Result<(), SpringNetworkError> {
        let positions = objects
            .core
            .get::<F>(ATTR_R)
            .map_err(ParticleStateError::from)?;
        let (dim, particle_count) = (positions.dim(), positions.num_vectors());
        validate_vector_attr::<F>(objects, ATTR_A, dim, particle_count)?;
        let flags = mask_labels(objects, selection);
        let ([positions, mass, output], flags) = objects
            .core
            .get_mixed_mut::<F, u8, 3, 2>([ATTR_R, super::super::attrs::ATTR_M_INV, ATTR_A], flags)
            .map_err(ParticleStateError::from)?;
        validate_scalar_shape(
            super::super::attrs::ATTR_M_INV,
            mass.dim(),
            mass.num_vectors(),
            particle_count,
        )?;
        let inverse_mass = mass.borrow_values();
        let positions = positions.borrow_values();
        let masks = BorrowedMasks::new(flags, particle_count)?;
        for (particle, &value) in inverse_mass.iter().enumerate() {
            if !value.is_finite() || value < F::from_f64(0.0) {
                return Err(SpringNetworkError::InvalidInverseMass {
                    particle,
                    value: value.as_f64(),
                });
            }
        }

        for ((i, j), _) in self.iter() {
            for endpoint in [i, j] {
                if endpoint >= particle_count {
                    return Err(SpringNetworkError::EndpointOutOfBounds {
                        particle: endpoint,
                        particle_count,
                    });
                }
            }
        }
        output.edit_values(|acceleration| {
            for ((i, j), law) in self.iter() {
                if !masks.alive(i) || !masks.alive(j) {
                    continue;
                }
                let i_base = i * dim;
                let j_base = j * dim;
                // Validate each coordinate range once per edge. Keeping concrete
                // slices removes repeated component bounds checks in every width.
                let i_position = &positions[i_base..i_base + dim];
                let j_position = &positions[j_base..j_base + dim];
                let norm_squared = i_position
                    .iter()
                    .zip(j_position)
                    .map(|(&i, &j)| {
                        let delta = i - j;
                        delta * delta
                    })
                    .sum::<F>();
                if !norm_squared.is_finite() || norm_squared <= F::EPSILON {
                    continue;
                }
                let norm = norm_squared.sqrt();
                if law
                    .cutoff()
                    .is_some_and(|(minimum, maximum)| norm < minimum || norm > maximum)
                {
                    continue;
                }
                let scale = -law.spring_constant() * (norm - law.rest_length()) / norm;
                let i_rigid = masks.rigid(i);
                let j_rigid = masks.rigid(j);
                // Unordered interaction pairs are canonical (i < j), so these
                // output vectors are disjoint and retain the same update order.
                let (before_j, from_j) = acceleration.split_at_mut(j_base);
                let i_acceleration = &mut before_j[i_base..i_base + dim];
                let j_acceleration = &mut from_j[..dim];
                let (i_mass, j_mass) = (inverse_mass[i], inverse_mass[j]);
                for (((&i_position, &j_position), i_output), j_output) in i_position
                    .iter()
                    .zip(j_position)
                    .zip(i_acceleration)
                    .zip(j_acceleration)
                {
                    let force = (i_position - j_position) * scale;
                    if !i_rigid {
                        *i_output += force * i_mass;
                    }
                    if !j_rigid {
                        *j_output -= force * j_mass;
                    }
                }
            }
        });
        Ok(())
    }

    /// Consumes this immutable-law collection into a new real representation.
    pub fn try_cast<G: RealScalar>(self) -> Result<SpringNetwork<G>, crate::math::ScalarCastError> {
        self.try_clone_as()
    }
    /// Converts all laws together, retaining the edge arithmetic order.
    pub fn try_clone_as<G: RealScalar>(
        &self,
    ) -> Result<SpringNetwork<G>, crate::math::ScalarCastError> {
        let mut target = SpringNetwork::with_capacity(self.len());
        target
            .ensure_particle_bound(self.springs.n_objects())
            .expect("existing endpoint bound");
        for (pair, law) in self.iter() {
            target
                .insert(pair, law.try_clone_as()?)
                .expect("existing valid simple topology");
        }
        Ok(target)
    }

    fn ensure_particle_bound(&mut self, needed: usize) -> Result<(), SpringNetworkError> {
        if needed > self.springs.n_objects() {
            self.springs.set_n_objects(needed).map_err(invariant)?;
        }
        Ok(())
    }
}

fn canonical_pair((i, j): (usize, usize)) -> (usize, usize) {
    if i <= j { (i, j) } else { (j, i) }
}

fn validate_pair(pair: (usize, usize)) -> Result<(usize, usize), SpringNetworkError> {
    let pair = canonical_pair(pair);
    if pair.0 == pair.1 {
        return Err(SpringNetworkError::SelfPair { particle: pair.0 });
    }
    Ok(pair)
}

fn invariant(error: InteractionError) -> SpringNetworkError {
    SpringNetworkError::InternalInvariant {
        message: error.to_string(),
    }
}
