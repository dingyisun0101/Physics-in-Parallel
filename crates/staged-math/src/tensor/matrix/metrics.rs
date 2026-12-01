//! Frobenius metrics describe all matrix entries; no spectral/operator norm is implied.
use super::{Matrix, MatrixState};
use crate::{
    CodomainDestination, NewObject, Result, ResultWriter,
    domain::{Complex, FieldDomain, Integer, Real},
    scalar::{Scalar, ScalarState, ScalarUpdate},
};

/// Scalar reductions forward unchanged numerical algorithms from the tensor layer.
macro_rules! matrix_metrics {([$($generic:tt)*] $domain:ty)=>{
    impl<$($generic)*> ResultWriter<&Matrix<$domain>,CodomainDestination<NewObject,Real>> {
        /// Defines the square root of the sum of entry squared magnitudes, using scaled accumulation.
        pub fn frobenius_norm(self)->Result<Scalar<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.euclidean_norm()}
        /// Defines the sum of entry squared magnitudes; an unrepresentable result is an error.
        pub fn squared_frobenius_norm(self)->Result<Scalar<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_euclidean_norm()}
        /// Defines the largest individual entry magnitude; an empty matrix reports an error.
        pub fn maximum_absolute_magnitude(self)->Result<Scalar<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.maximum_absolute_magnitude()}
        /// Defines entrywise magnitudes in the real component domain.
        pub fn absolute_value(self)->Result<Matrix<Real>> {Ok(Matrix{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.absolute_value()?})}
        /// Defines entrywise real squared magnitudes.
        pub fn squared_magnitude(self)->Result<Matrix<Real>> {Ok(Matrix{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_magnitude()?})}
    }
    impl<$($generic)*> ResultWriter<&MatrixState<$domain>,CodomainDestination<NewObject,Real>> {
        /// Computes the Frobenius norm directly from resident matrix entries.
        pub fn frobenius_norm(self)->Result<ScalarState<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.euclidean_norm()}
        /// Computes the squared Frobenius norm in the real component precision.
        pub fn squared_frobenius_norm(self)->Result<ScalarState<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_euclidean_norm()}
        /// Computes the largest entry magnitude without taking an operator norm.
        pub fn maximum_absolute_magnitude(self)->Result<ScalarState<Real>> {ResultWriter{source:&self.source.tensor,destination:self.destination}.maximum_absolute_magnitude()}
        /// Computes an independent real matrix of entry magnitudes.
        pub fn absolute_value(self)->Result<MatrixState<Real>> {Ok(MatrixState{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.absolute_value()?})}
        /// Computes an independent real matrix of entry squared magnitudes.
        pub fn squared_magnitude(self)->Result<MatrixState<Real>> {Ok(MatrixState{tensor:ResultWriter{source:&self.source.tensor,destination:self.destination}.squared_magnitude()?})}
    }
};}
matrix_metrics!([D:FieldDomain] D);
matrix_metrics!([] Integer);
impl MatrixState<Integer> {
    /// An explicit existing Real destination fixes the new field width before arithmetic.
    fn metric_in_real_domain_as(&self, representation: &'static str) -> Result<MatrixState<Real>> {
        Ok(MatrixState {
            tensor: self.tensor.embedded_as::<Real>(representation)?,
        })
    }
}

/// Completes scalar metric ownership for both fields and explicitly embedded integers.
macro_rules! scalar_metrics {($generics:tt $domain:ty;$mode:ident;$($method:ident),*)=>{$(
    crate::object::metric_supplied!($generics $domain;Matrix,MatrixState=>Scalar,ScalarState,ScalarUpdate;$mode;$method());
    crate::object::metric_owned!($generics $domain;Matrix,MatrixState=>Scalar,ScalarState;$method());
)*};}
scalar_metrics!([D:FieldDomain] D;field;frobenius_norm,squared_frobenius_norm,maximum_absolute_magnitude);
scalar_metrics!([] Integer;integer;frobenius_norm,squared_frobenius_norm,maximum_absolute_magnitude);

// Existing real destinations state the intrinsic codomain explicitly.
use super::MatrixUpdate;
crate::object::metric_supplied!([] Complex;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;field;absolute_value());
crate::object::metric_supplied!([] Complex;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;field;squared_magnitude());
crate::object::metric_supplied!([] Integer;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;integer;absolute_value());
crate::object::metric_supplied!([] Integer;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;integer;squared_magnitude());
crate::object::metric_owned!([D:FieldDomain] D;Matrix,MatrixState=>Matrix,MatrixState;absolute_value());
crate::object::metric_owned!([D:FieldDomain] D;Matrix,MatrixState=>Matrix,MatrixState;squared_magnitude());
crate::object::metric_owned!([] Integer;Matrix,MatrixState=>Matrix,MatrixState;absolute_value());
crate::object::metric_owned!([] Integer;Matrix,MatrixState=>Matrix,MatrixState;squared_magnitude());
