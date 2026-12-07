//! A field operand retains topology for existing fields and inherits it for fresh value recipes.
use super::Field;
use crate::{Result, initialization::InitializerRecipe, tensor::Tensor};
/// An existing deferred field or a value recipe on the receiver's complete ordered signature.
/// Existing fields preserve identity and must agree in lattice periodicity as well as axes.
pub trait FieldOperand: sealed::Source {}
mod sealed {
    use super::*;
    /// The upper layer owns topology validation; scalar/tensor initialization does not depend on fields.
    #[doc(hidden)]
    pub trait Source {
        fn field(self, expected: &Field) -> Result<Field>;
    }
    impl Source for Field {
        fn field(self, expected: &Field) -> Result<Field> {
            super::super::operations::compatible_lattices(self.topology(), expected.topology())?;
            crate::domain::compatible_axes(expected.values().axes(), self.values().axes())?;
            Ok(self)
        }
    }
    impl Source for &Field {
        fn field(self, expected: &Field) -> Result<Field> {
            self.clone().field(expected)
        }
    }
    impl<Recipe: InitializerRecipe<Tensor>> Source for Recipe {
        fn field(self, expected: &Field) -> Result<Field> {
            let values = self.define_operand(expected.values().axes())?;
            Field::from_tensor(expected.topology().clone(), &values)
        }
    }
}
impl FieldOperand for Field {}
impl FieldOperand for &Field {}
impl<Recipe: InitializerRecipe<Tensor>> FieldOperand for Recipe {}
/// Resolves an operand once during construction, without materializing or copying values.
pub(in crate::formulation) fn field_operand(
    source: impl FieldOperand,
    expected: &Field,
) -> Result<Field> {
    sealed::Source::field(source, expected)
}
