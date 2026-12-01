//! Mathematical progression recipes keep scalar precision unresolved until binding.
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, NumericDomain},
    object::ObjectDefinition,
    preparation::{ArithmeticProgression as ProgressionPrimitive, CapturedObject},
    scalar::Scalar,
};

/// Deferred arithmetic progression in the declared order of one mathematical axis.
///
/// The first term is used unchanged. Each subsequent term adds the common
/// difference once in the selected representation. Other axes repeat this same
/// progression. Construction and preparation never fill numerical buffers.
#[derive(Clone, Debug)]
pub struct ArithmeticProgression<D: NumericDomain> {
    /// Scalar dependencies remain ordinary mathematical definitions.
    first: Scalar<D>,
    /// Shares the result's representation through normal first-binding constraints.
    difference: Scalar<D>,
    /// A single-axis signature is unambiguous; higher order requires an explicit name.
    axis_name: Option<String>,
}

/// Describes first term `a` and recurrence `a_next = a_current + difference`.
///
/// A one-axis object uses that axis. Call `along_axis` when initializing a
/// higher-order object. Terms follow declared index order, including reversed
/// integer labels or component names; label magnitudes do not change the terms.
pub fn arithmetic_progression<D: NumericDomain>(
    first: Scalar<D>,
    difference: Scalar<D>,
) -> ArithmeticProgression<D> {
    ArithmeticProgression {
        first,
        difference,
        axis_name: None,
    }
}

impl<D: NumericDomain> ArithmeticProgression<D> {
    /// Selects the progression axis explicitly; all other index arguments repeat it.
    /// Unknown names and ambiguous omitted axes error when the recipe is defined.
    pub fn along_axis(mut self, name: impl Into<String>) -> Self {
        self.axis_name = Some(name.into());
        self
    }

    /// Builds only shared graph machinery; higher layers own their object adapters.
    pub(crate) fn definition(self, axes: &[Axis]) -> Result<ObjectDefinition<D>> {
        let length = crate::domain::validate_axes(axes)?;
        let selected = match self.axis_name {
            Some(name) => axes
                .iter()
                .position(|axis| axis.name() == name)
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Indices,
                        format!("unknown arithmetic progression axis {name:?}"),
                    )
                })?,
            None if axes.len() == 1 => 0,
            None => {
                return Err(Error::new(
                    ErrorKind::Indices,
                    format!(
                        "arithmetic progression received {} axes; select its progression axis with along_axis",
                        axes.len()
                    ),
                ));
            }
        };
        ObjectDefinition::primitive(
            axes.to_vec().into(),
            vec![
                CapturedObject::new(self.first.definition),
                CapturedObject::new(self.difference.definition),
            ],
            ProgressionPrimitive {
                axis: selected,
                terms: if length == 0 { 0 } else { axes[selected].len() },
            },
        )
    }
}
