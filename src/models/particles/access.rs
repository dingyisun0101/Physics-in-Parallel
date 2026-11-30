//! Semantic access to canonical particle columns. No attribute keys at call sites.
use super::attrs::{ATTR_A, ATTR_ALIVE, ATTR_M, ATTR_M_INV, ATTR_R, ATTR_RIGID, ATTR_V};
use crate::math::VectorList;
use crate::math::scalar::RealScalar;
use crate::models::{ParticleSelection, ParticleStateError, PhysObj};

/// Borrowed particle columns with real precision selected at this boundary.
///
/// Column access borrows existing storage. It does not cast or copy values.
/// Canonical dynamics currently use f64; a typed view does not generalize those
/// dynamics or change the stored representation.
pub struct ParticleColumns<'a, F = f64> {
    objects: &'a PhysObj,
    real: core::marker::PhantomData<F>,
}

macro_rules! real_columns {
    ($(($name:ident, $mutable:ident, $label:ident, $doc:literal)),* $(,)?) => {
        impl<'a, F: RealScalar> ParticleColumns<'a, F> {
            $(#[doc = $doc]
            #[inline]
            pub fn $name(&self) -> Result<&'a VectorList<F>, ParticleStateError> {
                self.objects.attribute($label)
            })*
        }
        impl PhysObj {
            $(#[doc = $doc]
            #[inline]
            pub fn $name(&self) -> Result<&VectorList<f64>, ParticleStateError> {
                self.attribute($label)
            }
            /// Mutably borrows the corresponding canonical particle column.
            #[inline]
            pub fn $mutable(&mut self) -> Result<&mut VectorList<f64>, ParticleStateError> {
                self.attribute_mut($label)
            })*
        }
    };
}
real_columns!(
    (
        positions,
        positions_mut,
        ATTR_R,
        "Particle positions in the stored coordinate units."
    ),
    (velocities, velocities_mut, ATTR_V, "Particle velocities."),
    (
        accelerations,
        accelerations_mut,
        ATTR_A,
        "Particle accelerations, including accumulated force contributions."
    ),
);

impl PhysObj {
    /// Replaces one particle position without exposing its attribute key.
    #[inline]
    pub fn set_position(
        &mut self,
        particle: usize,
        position: &[f64],
    ) -> Result<(), ParticleStateError> {
        self.set_attribute_vector(ATTR_R, particle, position)
    }
    /// Replaces one particle velocity without exposing its attribute key.
    #[inline]
    pub fn set_velocity(
        &mut self,
        particle: usize,
        velocity: &[f64],
    ) -> Result<(), ParticleStateError> {
        self.set_attribute_vector(ATTR_V, particle, velocity)
    }
    /// Visits one selection flag per particle in stable slot order.
    /// Dense masks are borrowed; the iterator does not allocate or copy them.
    /// The flags required by the selection must exist and have scalar shape.
    /// Missing canonical masks are reported before returning an iterator.
    pub fn selection_flags(
        &self,
        selection: ParticleSelection,
    ) -> Result<impl ExactSizeIterator<Item = bool> + '_, ParticleStateError> {
        let count = self.num_objects().unwrap_or(0);
        let alive = (!selection.includes_dead())
            .then(|| self.alive_flags())
            .transpose()?;
        let rigid = matches!(selection, ParticleSelection::AliveAndMovable)
            .then(|| self.rigid_flags())
            .transpose()?;
        let masks = super::state::BorrowedMasks::new([alive, rigid], count)?;
        Ok((0..count).map(move |i| !masks.should_skip(i)))
    }
    /// Borrows canonical real columns at the requested precision without conversion.
    pub fn particle_columns<F: RealScalar>(&self) -> ParticleColumns<'_, F> {
        ParticleColumns {
            objects: self,
            real: core::marker::PhantomData,
        }
    }
    /// Clears every acceleration slot before assembling a new set of forces.
    /// Alive and rigid flags do not change which slots are cleared.
    #[inline]
    pub fn clear_acceleration(&mut self) -> Result<(), ParticleStateError> {
        self.accelerations_mut()?.fill(0.0);
        Ok(())
    }
    /// Borrows masses. Use `set_mass` to update mass and reciprocal together.
    pub fn masses(&self) -> Result<&VectorList<f64>, ParticleStateError> {
        self.attribute(ATTR_M)
    }
    /// Borrows inverse masses. Use `set_mass` for consistent updates.
    pub fn inverse_masses(&self) -> Result<&VectorList<f64>, ParticleStateError> {
        self.attribute(ATTR_M_INV)
    }
    /// Borrows the canonical alive flags (nonzero means alive).
    pub fn alive_flags(&self) -> Result<&VectorList<u8>, ParticleStateError> {
        self.attribute(ATTR_ALIVE)
    }
    /// Borrows the canonical rigid flags (nonzero means rigid).
    pub fn rigid_flags(&self) -> Result<&VectorList<u8>, ParticleStateError> {
        self.attribute(ATTR_RIGID)
    }
}
impl<'a, F: RealScalar> ParticleColumns<'a, F> {
    /// Borrows masses in the selected representation.
    pub fn masses(&self) -> Result<&'a VectorList<F>, ParticleStateError> {
        self.objects.attribute(ATTR_M)
    }
    /// Borrows inverse masses in the selected representation.
    pub fn inverse_masses(&self) -> Result<&'a VectorList<F>, ParticleStateError> {
        self.objects.attribute(ATTR_M_INV)
    }
}

/// Mutable semantic view of an object's already-selected real representation.
/// Access never changes representation or converts values.
pub struct ParticleColumnsMut<'a, F> {
    objects: &'a mut PhysObj,
    real: core::marker::PhantomData<F>,
}
impl PhysObj {
    pub fn particle_columns_mut<F: crate::math::scalar::RealScalar>(
        &mut self,
    ) -> ParticleColumnsMut<'_, F> {
        ParticleColumnsMut {
            objects: self,
            real: core::marker::PhantomData,
        }
    }
}
impl<F: crate::math::scalar::RealScalar> ParticleColumnsMut<'_, F> {
    pub fn positions_mut(&mut self) -> Result<&mut VectorList<F>, ParticleStateError> {
        self.objects.attribute_mut(ATTR_R)
    }
    pub fn velocities_mut(&mut self) -> Result<&mut VectorList<F>, ParticleStateError> {
        self.objects.attribute_mut(ATTR_V)
    }
    pub fn accelerations_mut(&mut self) -> Result<&mut VectorList<F>, ParticleStateError> {
        self.objects.attribute_mut(ATTR_A)
    }
    pub fn set_position(
        &mut self,
        particle: usize,
        position: &[F],
    ) -> Result<(), ParticleStateError> {
        self.objects
            .set_attribute_vector(ATTR_R, particle, position)
    }
    pub fn set_velocity(
        &mut self,
        particle: usize,
        velocity: &[F],
    ) -> Result<(), ParticleStateError> {
        self.objects
            .set_attribute_vector(ATTR_V, particle, velocity)
    }
    pub fn clear_acceleration(&mut self) -> Result<(), ParticleStateError> {
        self.accelerations_mut()?.fill(F::zero());
        Ok(())
    }
}

impl PhysObj {
    /// Converts all canonical real columns together. Flags and custom attributes
    /// retain their own representations. This creates a new object; an existing
    /// object never changes type during execution.
    pub fn try_cast<F: RealScalar>(self) -> Result<Self, crate::math::ScalarCastError> {
        let mut converted = self;
        for label in [ATTR_R, ATTR_V, ATTR_A, ATTR_M, ATTR_M_INV] {
            if !converted.core.contains(label) {
                continue;
            }
            let column = if let Ok(value) = converted.core.get::<f64>(label) {
                value.cast::<F>()?
            } else if let Ok(value) = converted.core.get::<f32>(label) {
                value.cast::<F>()?
            } else {
                return Err(crate::math::ScalarCastError::RealPartOutOfRange {
                    source: "particle real column",
                    target: core::any::type_name::<F>(),
                });
            };
            converted
                .core
                .replace_column(label, column)
                .expect("cast preserves row count and slot identity");
        }
        Ok(converted)
    }
    pub fn try_clone_as<F: RealScalar>(&self) -> Result<Self, crate::math::ScalarCastError> {
        self.clone().try_cast::<F>()
    }
}
