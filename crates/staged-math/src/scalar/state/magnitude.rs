use super::ScalarState;
use crate::{
    CodomainDestination, NewObject, Result, ResultWriter,
    domain::{FieldDomain, Real},
    preparation::MetricPrimitive,
};

impl ScalarState<crate::domain::Integer> {
    /// The immediate result is newly represented with the documented f32 default.
    fn metric_in_real_domain(&self) -> Result<ScalarState<Real>> {
        self.embedded_as::<Real>("f32")
    }
}
crate::object::integer_metrics!(ScalarState;
    absolute_value()=>ScalarState<Real>,
    squared_magnitude()=>ScalarState<Real>,
);

impl<D: FieldDomain> ResultWriter<&ScalarState<D>, CodomainDestination<NewObject, Real>> {
    /// Computes real-valued absolute magnitude while preserving the source component width.
    pub fn absolute_value(self) -> Result<ScalarState<Real>> {
        self.metric(false)
    }
    /// Computes real-valued squared magnitude and rejects an unrepresentable result.
    pub fn squared_magnitude(self) -> Result<ScalarState<Real>> {
        self.metric(true)
    }
    /// Derives a real result directly from resident data, without an observation/refill cycle.
    fn metric(self, squared: bool) -> Result<ScalarState<Real>> {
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
impl<D: FieldDomain> ResultWriter<ScalarState<D>, CodomainDestination<NewObject, Real>> {
    /// Consumes on success; magnitude failure returns the original owner.
    pub fn absolute_value(
        self,
    ) -> std::result::Result<ScalarState<Real>, Box<crate::OperationFailure<ScalarState<D>>>> {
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
    ) -> std::result::Result<ScalarState<Real>, Box<crate::OperationFailure<ScalarState<D>>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .squared_magnitude()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ScalarState<crate::domain::Integer> {
    /// The explicit destination selects a new field width before numerical conversion.
    fn metric_in_real_domain_as(&self, representation: &'static str) -> Result<ScalarState<Real>> {
        self.embedded_as::<Real>(representation)
    }
}
use crate::scalar::{Scalar, ScalarUpdate};
crate::object::metric_supplied!([] crate::domain::Complex;Scalar,ScalarState=>Scalar,ScalarState,ScalarUpdate;field;absolute_value());
crate::object::metric_supplied!([] crate::domain::Complex;Scalar,ScalarState=>Scalar,ScalarState,ScalarUpdate;field;squared_magnitude());
crate::object::metric_supplied!([] crate::domain::Integer;Scalar,ScalarState=>Scalar,ScalarState,ScalarUpdate;integer;absolute_value());
crate::object::metric_supplied!([] crate::domain::Integer;Scalar,ScalarState=>Scalar,ScalarState,ScalarUpdate;integer;squared_magnitude());
