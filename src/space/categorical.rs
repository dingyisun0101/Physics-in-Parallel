//! Categorical lattice representation selected from the category domain.
use super::{SquareLattice, SquareLatticeGeometry};
use crate::math::{ConservedCounts, Scalar, ScalarCastError, UnsignedPairKernel, UnsignedValues};
use crate::rng::ResolvedRng;
use num_traits::{PrimInt, Unsigned};
use serde::{Deserialize, Deserializer, Serialize};

/// A lattice of nonnegative category IDs, stored in the smallest unsigned width
/// covering its category domain. Geometry and RNG provenance are independent
/// of the selected site representation. Direct Serde keeps the lattice format.
#[derive(Clone, Debug, Serialize)]
pub struct CategoricalLattice {
    geometry: SquareLatticeGeometry,
    #[serde(serialize_with = "crate::math::serialize_unsigned_values")]
    values: UnsignedValues,
    initialization_rng: Option<ResolvedRng>,
}

impl CategoricalLattice {
    /// Binds a newly restored mathematical state to its complete category domain.
    /// This consuming conversion returns a new object if the saved domain differs.
    pub fn bind_categories(self, categories: usize) -> Result<Self, ScalarCastError> {
        if categories == 0 {
            return Err(ScalarCastError::RealPartOutOfRange {
                source: "empty category domain",
                target: "categorical lattice",
            });
        }
        Ok(Self {
            values: self.values.with_maximum((categories - 1) as u128)?,
            ..self
        })
    }
    pub fn try_cast<T: Scalar + PrimInt + Unsigned>(
        self,
    ) -> Result<SquareLattice<T>, ScalarCastError> {
        let values = self.values.try_cast::<T>()?;
        Ok(SquareLattice::from_parts(
            self.geometry,
            values,
            self.initialization_rng,
        ))
    }
    pub fn try_clone_as<T: Scalar + PrimInt + Unsigned>(
        &self,
    ) -> Result<SquareLattice<T>, ScalarCastError> {
        Ok(SquareLattice::from_parts(
            self.geometry.clone(),
            self.values.try_clone_as::<T>()?,
            self.initialization_rng,
        ))
    }
    pub fn from_lattice<T: Scalar + PrimInt + Unsigned>(
        lattice: SquareLattice<T>,
        categories: usize,
    ) -> Result<Self, ScalarCastError> {
        if categories == 0 {
            return Err(ScalarCastError::RealPartOutOfRange {
                source: "empty category domain",
                target: "categorical lattice",
            });
        }
        let (geometry, values, initialization_rng) = lattice.into_parts();
        let values = UnsignedValues::new(values, (categories - 1) as u128)?;
        Ok(Self {
            geometry,
            values,
            initialization_rng,
        })
    }
    pub fn geometry(&self) -> &SquareLatticeGeometry {
        &self.geometry
    }
    pub fn data(&self) -> &UnsignedValues {
        &self.values
    }
    /// Dispatches a bounded event kernel once over concrete site/count slices.
    /// The kernel must conserve population and retain valid category IDs. It
    /// cannot resize buffers or replace their selected representations.
    pub fn with_counts_mut<K: UnsignedPairKernel>(
        &mut self,
        counts: &mut ConservedCounts,
        kernel: K,
    ) -> K::Output {
        counts.with_labels_mut(&mut self.values, kernel)
    }
    pub fn num_sites(&self) -> usize {
        self.geometry.num_sites()
    }
    pub fn rank(&self) -> usize {
        self.geometry.rank()
    }
    pub fn shape(&self) -> &[usize] {
        self.geometry.shape()
    }
    pub fn initialization_resolved_rng(&self) -> Option<ResolvedRng> {
        self.initialization_rng
    }
}

impl<'de> Deserialize<'de> for CategoricalLattice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Document {
            geometry: SquareLatticeGeometry,
            values: Vec<u128>,
            initialization_rng: Option<ResolvedRng>,
        }
        let document = Document::deserialize(deserializer)?;
        if document.values.len() != document.geometry.num_sites() {
            return Err(serde::de::Error::custom(
                "categorical lattice value count differs from geometry",
            ));
        }
        let maximum = document.values.iter().copied().max().unwrap_or(0);
        let values =
            UnsignedValues::new(document.values, maximum).map_err(serde::de::Error::custom)?;
        Ok(Self {
            geometry: document.geometry,
            values,
            initialization_rng: document.initialization_rng,
        })
    }
}
