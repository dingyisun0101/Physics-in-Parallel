use super::ScalarState;
use crate::Result;
impl ScalarState {
    /// Creates an independent complex scalar from equally represented real components.
    /// Signed zeros are copied directly; mismatched fixed precisions report an error.
    pub fn from_cartesian(real: &ScalarState, imaginary: &ScalarState) -> Result<Self> {
        let mut output = real.metadata.clone();
        output.representation = if real.representation_name() == "f64" {
            std::any::type_name::<crate::scalar::ComplexValue<f64>>()
        } else {
            std::any::type_name::<crate::scalar::ComplexValue<f32>>()
        };
        Ok(Self::from_instance(crate::preparation::ready_binary(
            &real.instance,
            &real.metadata,
            &imaginary.instance,
            &imaginary.metadata,
            output,
            crate::preparation::CartesianComponents,
        )?))
    }
}
