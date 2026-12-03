use super::ScalarState;
use crate::{
    CodomainDestination, NewObject, Result, ResultWriter, domain::Real,
    preparation::MetricPrimitive,
};

impl ResultWriter<&ScalarState, CodomainDestination<NewObject, Real>> {
    /// Computes real-valued absolute magnitude while preserving the source component width.
    pub fn absolute_value(self) -> Result<ScalarState> {
        self.metric(false)
    }
    /// Computes real-valued squared magnitude and rejects an unrepresentable result.
    pub fn squared_magnitude(self) -> Result<ScalarState> {
        self.metric(true)
    }
    /// Derives a real result directly from resident data, without an observation/refill cycle.
    fn metric(self, squared: bool) -> Result<ScalarState> {
        let mut output = self.source.metadata.clone();
        output.representation = if self.source.representation_name() == "f64"
            || self.source.representation_name()
                == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
        {
            "f64"
        } else {
            "f32"
        };
        Ok(ScalarState::from_instance(crate::preparation::ready_unary(
            &self.source.instance,
            &self.source.metadata,
            output,
            MetricPrimitive {
                reduction: false,
                squared,
                maximum: false,
            },
        )?))
    }
}
impl ResultWriter<ScalarState, CodomainDestination<NewObject, Real>> {
    /// Consumes on success; magnitude failure returns the original owner.
    pub fn absolute_value(
        self,
    ) -> std::result::Result<ScalarState, Box<crate::OperationFailure<ScalarState>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .absolute_value()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
    /// Consumes on success; squared-magnitude failure returns the original owner.
    pub fn squared_magnitude(
        self,
    ) -> std::result::Result<ScalarState, Box<crate::OperationFailure<ScalarState>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .squared_magnitude()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
