use crate::{
    Result,
    domain::{Complex, Real},
    scalar::Scalar,
};

impl Scalar<Complex> {
    /// Defines i without selecting a component precision or allocating a numerical payload.
    pub fn imaginary_unit() -> Self {
        Self::from_definition(
            crate::object::ObjectDefinition::primitive(
                std::sync::Arc::from([]),
                Vec::new(),
                crate::preparation::ImaginaryUnit,
            )
            .expect("scalar indices are valid"),
        )
    }
    /// Defines Cartesian components directly, preserving signed zero and leaving precision unresolved.
    /// Already represented real components must agree; no silent widening is permitted.
    pub fn from_cartesian(real: &Scalar<Real>, imaginary: &Scalar<Real>) -> Result<Self> {
        Ok(Self::from_definition(
            crate::object::ObjectDefinition::primitive(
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
