//! Vector metrics use real codomains without adding a second numerical kernel.
use super::{Vector, VectorState, VectorUpdate};
use crate::{
    CodomainDestination, NewObject, Result, ResultWriter,
    domain::{Complex, FieldDomain, Integer, Real},
    scalar::{Scalar, ScalarState, ScalarUpdate},
};

impl VectorState<Integer> {
    /// An existing real destination fixes the new field representation before conversion.
    fn metric_in_real_domain_as(&self, representation: &'static str) -> Result<VectorState<Real>> {
        Ok(VectorState {
            tensor: self.tensor.embedded_as::<Real>(representation)?,
        })
    }
}
/// Integer norms use explicit Real inclusion and normal deferred binding rules.
macro_rules! integer_norm {($($method:ident),*)=>{$(
    impl ResultWriter<&Vector<Integer>,CodomainDestination<NewObject,Real>> {
        #[doc=concat!("Defines ",stringify!($method)," in an explicitly selected real codomain.")]
        pub fn $method(self)->Result<Scalar<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.$method()}
    }
    impl ResultWriter<&VectorState<Integer>,CodomainDestination<NewObject,Real>> {
        #[doc=concat!("Computes ",stringify!($method)," in a new real object with the default field precision.")]
        pub fn $method(self)->Result<ScalarState<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.$method()}
    }
)*};}
integer_norm!(euclidean_norm, squared_euclidean_norm);

/// Generates wrappers for fields and explicitly included integers.
macro_rules! vector_entry_metrics {([$($generic:tt)*] $domain:ty)=>{
    impl<$($generic)*> ResultWriter<&Vector<$domain>,CodomainDestination<NewObject,Real>> {
        /// Defines an independent real vector of component magnitudes.
        pub fn absolute_value(self)->Result<Vector<Real>> {Ok(Vector{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.absolute_value()?})}
        /// Defines component squared magnitudes with the same mathematical labels.
        pub fn squared_magnitude(self)->Result<Vector<Real>> {Ok(Vector{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_magnitude()?})}
        /// Defines the largest component magnitude; an empty vector reports an error.
        pub fn maximum_absolute_magnitude(self)->Result<Scalar<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.maximum_absolute_magnitude()}
    }
    impl<$($generic)*> ResultWriter<&VectorState<$domain>,CodomainDestination<NewObject,Real>> {
        /// Computes an independent real vector of component magnitudes.
        pub fn absolute_value(self)->Result<VectorState<Real>> {Ok(VectorState{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.absolute_value()?})}
        /// Computes component squared magnitudes without observing the source.
        pub fn squared_magnitude(self)->Result<VectorState<Real>> {Ok(VectorState{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_magnitude()?})}
        /// Computes the largest component magnitude in the real result precision.
        pub fn maximum_absolute_magnitude(self)->Result<ScalarState<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.maximum_absolute_magnitude()}
    }
};}
vector_entry_metrics!([D:FieldDomain] D);
vector_entry_metrics!([] Integer);

/// Completes scalar metric destinations while retaining the established real kernels.
macro_rules! scalar_metrics {($generics:tt $domain:ty;$mode:ident;$($method:ident),*)=>{$(
    crate::object::metric_supplied!($generics $domain;Vector,VectorState=>Scalar,ScalarState,ScalarUpdate;$mode;$method());
    crate::object::metric_owned!($generics $domain;Vector,VectorState=>Scalar,ScalarState;$method());
)*};}
scalar_metrics!([D:FieldDomain] D;field;euclidean_norm,squared_euclidean_norm,maximum_absolute_magnitude);
scalar_metrics!([] Integer;integer;euclidean_norm,squared_euclidean_norm,maximum_absolute_magnitude);
crate::object::metric_supplied!([] Complex;Vector,VectorState=>Vector,VectorState,VectorUpdate;field;absolute_value());
crate::object::metric_supplied!([] Complex;Vector,VectorState=>Vector,VectorState,VectorUpdate;field;squared_magnitude());
crate::object::metric_supplied!([] Integer;Vector,VectorState=>Vector,VectorState,VectorUpdate;integer;absolute_value());
crate::object::metric_supplied!([] Integer;Vector,VectorState=>Vector,VectorState,VectorUpdate;integer;squared_magnitude());
crate::object::metric_owned!([D:FieldDomain] D;Vector,VectorState=>Vector,VectorState;absolute_value());
crate::object::metric_owned!([D:FieldDomain] D;Vector,VectorState=>Vector,VectorState;squared_magnitude());
crate::object::metric_owned!([] Integer;Vector,VectorState=>Vector,VectorState;absolute_value());
crate::object::metric_owned!([] Integer;Vector,VectorState=>Vector,VectorState;squared_magnitude());
