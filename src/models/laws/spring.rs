/*!
Hooke-law spring parameter payload.

Purpose:
`Spring` stores the parameters for a pairwise Hooke-law interaction. It is only
data plus validation. It does not know whether the endpoints are particles,
lattice sites, graph nodes, or any future model object.
*/

use crate::math::scalar::RealScalar;
use core::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Optional distance window `(min, max)` where this spring is active.
pub type SpringCutoff<F = f64> = (F, F);

/// Per-edge spring payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spring<F: RealScalar = f64> {
    /// Spring constant.
    k: F,
    /// Unstretched length.
    l_0: F,
    /// Optional pair-distance cutoff `(min, max)`.
    cutoff: Option<SpringCutoff<F>>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SpringSerde<F> {
    k: F,
    l_0: F,
    cutoff: Option<SpringCutoff<F>>,
}

impl<F: RealScalar> Serialize for Spring<F> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.validate().map_err(serde::ser::Error::custom)?;
        SpringSerde {
            k: self.k,
            l_0: self.l_0,
            cutoff: self.cutoff,
        }
        .serialize(serializer)
    }
}

impl<'de, F: RealScalar> Deserialize<'de> for Spring<F> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = SpringSerde::<F>::deserialize(deserializer)?;
        Self::new(value.k, value.l_0, value.cutoff).map_err(serde::de::Error::custom)
    }
}

impl<F: RealScalar> Spring<F> {
    /// Builds a validated spring payload.
    pub fn new(k: F, l_0: F, cutoff: Option<SpringCutoff<F>>) -> Result<Self, SpringLawError> {
        let spring = Self { k, l_0, cutoff };
        spring.validate()?;
        Ok(spring)
    }

    pub const fn spring_constant(&self) -> F {
        self.k
    }

    pub const fn rest_length(&self) -> F {
        self.l_0
    }

    pub const fn cutoff(&self) -> Option<SpringCutoff<F>> {
        self.cutoff
    }

    /// Consumes this law into a new real representation.
    pub fn try_cast<G: RealScalar>(self) -> Result<Spring<G>, crate::math::ScalarCastError> {
        self.try_clone_as()
    }
    /// Clones this law into a new real representation.
    pub fn try_clone_as<G: RealScalar>(&self) -> Result<Spring<G>, crate::math::ScalarCastError> {
        let cutoff = self
            .cutoff
            .map(|(min, max)| Ok((min.try_cast()?, max.try_cast()?)))
            .transpose()?;
        Ok(
            Spring::new(self.k.try_cast()?, self.l_0.try_cast()?, cutoff)
                .expect("monotone finite casts preserve spring-law validity"),
        )
    }

    /// Validates physical spring parameters.
    pub fn validate(&self) -> Result<(), SpringLawError> {
        if !self.k.is_finite() {
            return Err(SpringLawError::InvalidSpringConstant { k: self.k.as_f64() });
        }
        if !self.l_0.is_finite() || self.l_0 < F::from_f64(0.0) {
            return Err(SpringLawError::InvalidRestLength {
                l_0: self.l_0.as_f64(),
            });
        }
        if let Some((min, max)) = self.cutoff
            && (!min.is_finite() || !max.is_finite() || min < F::from_f64(0.0) || max < min)
        {
            return Err(SpringLawError::InvalidCutoff {
                min: min.as_f64(),
                max: max.as_f64(),
            });
        }
        Ok(())
    }
}

/// Errors returned by spring-law validation.
#[derive(Debug, Clone, PartialEq)]
pub enum SpringLawError {
    /// Spring constant is not finite.
    InvalidSpringConstant {
        /// Invalid spring constant.
        k: f64,
    },
    /// Rest length is not finite or is negative.
    InvalidRestLength {
        /// Invalid rest length.
        l_0: f64,
    },
    /// Cutoff bounds are not finite, negative, or ordered incorrectly.
    InvalidCutoff {
        /// Lower active distance.
        min: f64,
        /// Upper active distance.
        max: f64,
    },
}

impl fmt::Display for SpringLawError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpringConstant { k } => {
                write!(f, "spring constant must be finite; got {k}")
            }
            Self::InvalidRestLength { l_0 } => {
                write!(
                    f,
                    "spring rest length must be finite and non-negative; got {l_0}"
                )
            }
            Self::InvalidCutoff { min, max } => write!(
                f,
                "spring cutoff must satisfy finite 0 <= min <= max; got min={min}, max={max}"
            ),
        }
    }
}

impl std::error::Error for SpringLawError {}
