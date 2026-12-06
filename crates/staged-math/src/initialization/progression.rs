//! Mathematical progression recipes keep scalar precision unresolved until binding.
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    object::InferredDefinition,
    preparation::{ArithmeticProgression as ProgressionPrimitive, CapturedObject},
    scalar::ScalarSource,
};

/// Deferred arithmetic progression in the declared order of one mathematical axis.
///
/// The first term is used unchanged. Each subsequent term adds the common
/// difference once in the selected representation. Other axes repeat this same
/// progression. Construction and preparation never fill numerical buffers.
#[derive(Clone, Debug)]
pub struct ArithmeticProgression {
    /// Scalar dependencies remain ordinary mathematical definitions.
    first: Option<ScalarSource>,
    /// Shares the result's representation through normal first-binding constraints.
    difference: Option<ScalarSource>,
    /// A single-axis signature is unambiguous; higher order requires an explicit name.
    axis_name: Option<crate::domain::AxisSelector>,
}

/// Describes first term `a` and recurrence `a_next = a_current + difference`.
///
/// A one-axis object uses that axis. Call `along_axis` when initializing a
/// higher-order object. Terms follow declared index order, including reversed
/// integer labels or component names; label magnitudes do not change the terms.
pub fn arithmetic_progression() -> ArithmeticProgression {
    ArithmeticProgression {
        first: None,
        difference: None,
        axis_name: None,
    }
}

impl ArithmeticProgression {
    /// Declares the first mathematical term without filling a numerical object.
    pub fn first_term(mut self, first: impl crate::scalar::ScalarOperand) -> Self {
        self.first = Some(crate::scalar::scalar_source(first));
        self
    }
    /// Declares the difference added once between successive terms.
    pub fn common_difference(mut self, difference: impl crate::scalar::ScalarOperand) -> Self {
        self.difference = Some(crate::scalar::scalar_source(difference));
        self
    }
    /// Selects the progression axis explicitly; all other index arguments repeat it.
    /// Unknown names and ambiguous omitted axes error when the recipe is defined.
    pub fn along_axis(mut self, name: impl Into<crate::domain::AxisSelector>) -> Self {
        self.axis_name = Some(name.into());
        self
    }

    /// Builds only shared graph machinery; higher layers own their object adapters.
    pub(crate) fn definition(self, axes: &[Axis]) -> Result<InferredDefinition> {
        let first = self
            .first
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Domain,
                    "arithmetic progression requires first_term",
                )
            })?
            .into_expression()?;
        let difference = self
            .difference
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Domain,
                    "arithmetic progression requires common_difference",
                )
            })?
            .into_expression()?;
        let length = crate::domain::validate_axes(axes)?;
        let selected = match self.axis_name {
            Some(name) => name.resolve(axes)?,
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
        InferredDefinition::primitive(
            axes.to_vec().into(),
            vec![
                CapturedObject::new(first.definition),
                CapturedObject::new(difference.definition),
            ],
            ProgressionPrimitive {
                axis: selected,
                terms: if length == 0 { 0 } else { axes[selected].len() },
            },
        )
    }
}

impl From<ArithmeticProgression> for super::Initializer {
    fn from(recipe: ArithmeticProgression) -> Self {
        Self::composed(move |axes| recipe.clone().definition(axes))
    }
}
