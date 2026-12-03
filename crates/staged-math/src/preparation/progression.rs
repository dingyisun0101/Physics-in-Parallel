//! Typed arithmetic recurrences fill final storage without a numerical index grid.
use super::{element::Element, general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::{ComplexValue, IntegerBounds},
};

/// The selected axis varies by repeated addition; other arguments repeat its terms.
#[derive(Debug)]
pub(crate) struct ArithmeticProgression {
    /// Logical argument selected before storage or representation is bound.
    pub(crate) axis: usize,
    /// Executed term count is zero when any Cartesian argument is empty.
    pub(crate) terms: usize,
}

impl Primitive for ArithmeticProgression {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn name(&self) -> &'static str {
        "arithmetic progression initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        // Enclose every prefix, not only the final term. Metadata arithmetic is
        // exact sign/magnitude arithmetic and never converts through a field.
        inputs[0]?.addition(inputs[1]?.summation(self.terms.saturating_sub(1))?)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        let length = crate::domain::validate_axes(&output.axes)?;
        let terms = output
            .axes
            .get(self.axis)
            .map(|axis| if length == 0 { 0 } else { axis.len() });
        if inputs.len() != 2
            || inputs.iter().any(|input| !input.axes.is_empty())
            || terms != Some(self.terms)
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "arithmetic progression requires two scalars and its declared progression axis",
            ));
        }
        macro_rules! select {($($native:ty),*)=>{$(
            if output.representation == std::any::type_name::<$native>() {
                return progression::<$native>(output,self.axis);
            }
        )*};}
        select!(
            i8,
            i16,
            i32,
            i64,
            i128,
            isize,
            u8,
            u16,
            u32,
            u64,
            u128,
            usize,
            f32,
            f64,
            ComplexValue<f32>,
            ComplexValue<f64>
        );
        Err(Error::new(
            ErrorKind::Domain,
            "arithmetic progression requires a numeric domain",
        ))
    }
}

/// Selects representation, shape and storage once, before executing any recurrence.
fn progression<R: Element>(output: &ObjectMetadata, axis: usize) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let length = crate::domain::validate_axes(&axes)?;
    let terms = axes[axis].len();
    // An empty Cartesian product performs no recurrence and need not multiply
    // otherwise unused, potentially enormous nonempty axis cardinalities.
    let trailing = if length == 0 {
        0
    } else {
        crate::domain::validate_axes(&axes[axis + 1..])?
    };
    let leading = if length == 0 {
        0
    } else {
        length / terms / trailing
    };
    Ok(Box::new(move |context, inputs| {
        let first = inputs[0].storage.read::<R>(context)?.get(0);
        let difference = inputs[1].storage.read::<R>(context)?.get(0);
        produce_native!(R, context, storage, &axes, |values| {
            for prefix in 0..leading {
                let mut current = first;
                for term in 0..terms {
                    for _ in 0..trailing {
                        values.push_checked(current)?;
                    }
                    // Do not evaluate an unused extra term: a one-term signed
                    // maximum is valid even when adding its difference would overflow.
                    if term + 1 < terms {
                        current = current.checked_addition(difference).map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "arithmetic progression initialization",
                                (prefix * terms + term + 1) * trailing,
                                &axes,
                            ))
                        })?;
                    }
                }
            }
            Ok(())
        })
    }))
}
