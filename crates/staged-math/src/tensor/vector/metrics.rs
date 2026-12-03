//! Vector metrics use real codomains without adding a second numerical kernel.
use super::{Vector, VectorState};
use crate::{
    CodomainDestination, NewObject, Result, ResultWriter,
    domain::Real,
    scalar::{Scalar, ScalarState, ScalarUpdate},
};

impl VectorState {
    /// An existing real destination fixes the new field representation before conversion.
    fn metric_in_real_domain_as(&self, representation: &'static str) -> Result<VectorState> {
        Ok(VectorState {
            tensor: self.tensor.embedded_as::<Real>(representation)?,
        })
    }
}
/// Generates wrappers for fields and explicitly included integers.
macro_rules! vector_entry_metrics {([$($generic:tt)*] $domain:ty)=>{
    impl<$($generic)*> ResultWriter<&Vector,CodomainDestination<NewObject,Real>> {
        /// Defines an independent real vector of component magnitudes.
        pub fn absolute_value(self)->Result<Vector> {Ok(Vector{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.absolute_value()?})}
        /// Defines component squared magnitudes with the same mathematical labels.
        pub fn squared_magnitude(self)->Result<Vector> {Ok(Vector{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_magnitude()?})}
        /// Defines the largest component magnitude; an empty vector reports an error.
        pub fn maximum_absolute_magnitude(self)->Result<Scalar> {ResultWriter{source:&self.source.tensor,destination:self.destination}.maximum_absolute_magnitude()}
    }
    impl<$($generic)*> ResultWriter<&VectorState,CodomainDestination<NewObject,Real>> {
        /// Computes an independent real vector of component magnitudes.
        pub fn absolute_value(self)->Result<VectorState> {Ok(VectorState{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.absolute_value()?})}
        /// Computes component squared magnitudes without observing the source.
        pub fn squared_magnitude(self)->Result<VectorState> {Ok(VectorState{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_magnitude()?})}
        /// Computes the largest component magnitude in the real result precision.
        pub fn maximum_absolute_magnitude(self)->Result<ScalarState> {ResultWriter{source:&self.source.tensor,destination:self.destination}.maximum_absolute_magnitude()}
    }
};}
vector_entry_metrics!([] crate::domain::Inferred);

/// Completes scalar metric destinations while retaining the established real kernels.
macro_rules! scalar_metrics {($generics:tt $domain:ty;$mode:ident;$($method:ident),*)=>{$(
    crate::object::metric_supplied!($generics $domain;Vector,VectorState=>Scalar,ScalarState,ScalarUpdate;$mode;$method());
    crate::object::metric_owned!($generics $domain;Vector,VectorState=>Scalar,ScalarState;$method());
)*};}
scalar_metrics!([] crate::domain::Inferred;field;euclidean_norm,squared_euclidean_norm,maximum_absolute_magnitude);

crate::object::metric_owned!([] crate::domain::Inferred;Vector,VectorState=>Vector,VectorState;absolute_value());
crate::object::metric_owned!([] crate::domain::Inferred;Vector,VectorState=>Vector,VectorState;squared_magnitude());
