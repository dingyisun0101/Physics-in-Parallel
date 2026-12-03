//! Destination-dependent magnitudes reuse the same integer and field controllers.
use super::{MetricPrimitive, UnaryPrimitive, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    domain::{DomainKind, DomainSet},
    object::{BindingRelation, PreparedPrimitive, Primitive, UnaryArithmetic},
};

/// A supplied result domain is explicit through its existing destination object.
#[derive(Debug)]
pub(crate) struct DestinationUnary(pub(crate) UnaryArithmetic);
impl DestinationUnary {
    fn magnitude(&self) -> bool {
        matches!(
            self.0,
            UnaryArithmetic::AbsoluteValue | UnaryArithmetic::SquaredMagnitude
        )
    }
}
impl Primitive for DestinationUnary {
    fn name(&self) -> &'static str {
        "unary operation into a supplied destination"
    }
    fn binding(&self) -> BindingRelation {
        if self.magnitude() {
            BindingRelation::Magnitude(0)
        } else {
            BindingRelation::SameRepresentation
        }
    }
    fn result_domains(&self) -> DomainSet {
        if self.magnitude() {
            DomainSet::ORDERED
        } else {
            self.0.domains()
        }
    }
    fn operand_domains(&self, _: usize) -> DomainSet {
        if self.magnitude() {
            DomainSet::NUMERIC
        } else {
            self.0.domains()
        }
    }
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        UnaryPrimitive(self.0).integer_bounds(inputs)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if self.magnitude()
            && super::representation_domain(output.representation)? == DomainKind::Real
        {
            MetricPrimitive {
                reduction: false,
                squared: matches!(self.0, UnaryArithmetic::SquaredMagnitude),
                maximum: false,
            }
            .prepare(output, inputs)
        } else {
            if inputs[0].representation != output.representation {
                return Err(Error::new(
                    ErrorKind::Representation,
                    "supplied destination does not authorize changing an existing numerical width; request an explicit conversion",
                ));
            }
            UnaryPrimitive(self.0).prepare(output, inputs)
        }
    }
}
