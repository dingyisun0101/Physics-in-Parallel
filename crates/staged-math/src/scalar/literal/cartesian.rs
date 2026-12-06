use crate::{Result, scalar::Scalar};

impl Scalar {
    /// Defines i without selecting a component precision or allocating a numerical payload.
    pub fn imaginary_unit() -> Self {
        Self::from_definition(
            crate::object::InferredDefinition::primitive(
                std::sync::Arc::from([]),
                Vec::new(),
                crate::preparation::ImaginaryUnit,
            )
            .expect("scalar indices are valid"),
        )
    }
    /// Defines Cartesian components directly, preserving signed zero and leaving precision unresolved.
    /// Already represented real components must agree; no silent widening is permitted.
    pub fn from_cartesian(
        real: impl super::super::ScalarOperand,
        imaginary: impl super::super::ScalarOperand,
    ) -> Result<Self> {
        let real = crate::scalar::scalar_operand(real)?;
        let imaginary = crate::scalar::scalar_operand(imaginary)?;
        Ok(Self::from_definition(
            crate::object::InferredDefinition::primitive(
                std::sync::Arc::from([]),
                vec![
                    crate::preparation::CapturedObject::new(real.definition.clone()),
                    crate::preparation::CapturedObject::new(imaginary.definition.clone()),
                ],
                crate::preparation::CartesianComponents,
            )?,
        ))
    }
}
