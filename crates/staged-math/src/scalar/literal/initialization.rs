//! Scalar expressions compose as initializer recipes just as tensor expressions do.
use crate::{
    Error, ErrorKind, Result, domain::Axis, initialization::InitializerRecipe, scalar::Scalar,
};

impl InitializerRecipe<Scalar> for Scalar {
    fn define_operand(self, axes: &[Axis]) -> Result<Scalar> {
        crate::domain::compatible_axes(axes, &[])?;
        Ok(self)
    }
    /// Retains the expression and requests independent values without selecting precision.
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        if !axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "a scalar expression initializer requires no axes",
            ));
        }
        Ok(Scalar::from_definition(self.definition.independent_copy()?))
    }
}

impl InitializerRecipe<Scalar> for &Scalar {
    fn define_operand(self, axes: &[Axis]) -> Result<Scalar> {
        self.clone().define_operand(axes)
    }
    /// Borrowing the recipe retains its dependencies without aliasing initialized values.
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        self.clone().define(axes)
    }
}

impl InitializerRecipe<Scalar> for &crate::initialization::Initializer {
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        self.clone().define(axes)
    }
}
