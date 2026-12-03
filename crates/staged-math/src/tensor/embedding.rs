use super::Tensor;
use super::TensorState;
impl Tensor<crate::domain::Integer> {
    /// Expresses Integer metrics through the shared field kernels with deferred precision.
    fn metric_in_real_domain(&self) -> Result<Tensor<crate::domain::Real>> {
        Ok(Tensor::from_definition(
            self.definition.embedding::<crate::domain::Real>()?,
        ))
    }
}
impl TensorState<crate::domain::Integer> {
    /// Immediate field results select the documented f32 default once.
    fn metric_in_real_domain(&self) -> Result<TensorState<crate::domain::Real>> {
        self.embedded_as::<crate::domain::Real>("f32")
    }
}
crate::object::integer_metrics!(Tensor;
    absolute_value()=>Tensor<crate::domain::Real>,
    squared_magnitude()=>Tensor<crate::domain::Real>,
    euclidean_norm()=>crate::scalar::Scalar<crate::domain::Real>,
    squared_euclidean_norm()=>crate::scalar::Scalar<crate::domain::Real>,
    maximum_absolute_magnitude()=>crate::scalar::Scalar<crate::domain::Real>,
    axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>)=>Tensor<crate::domain::Real>,
    axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>)=>Tensor<crate::domain::Real>,
);
crate::object::integer_metrics!(TensorState;
    absolute_value()=>TensorState<crate::domain::Real>,
    squared_magnitude()=>TensorState<crate::domain::Real>,
    euclidean_norm()=>crate::scalar::ScalarState<crate::domain::Real>,
    squared_euclidean_norm()=>crate::scalar::ScalarState<crate::domain::Real>,
    maximum_absolute_magnitude()=>crate::scalar::ScalarState<crate::domain::Real>,
    axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>)=>TensorState<crate::domain::Real>,
    axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>)=>TensorState<crate::domain::Real>,
);
use crate::{
    Result,
    domain::{EmbedsInto, NumericDomain},
    preparation::DomainEmbedding,
};
impl<D: NumericDomain> TensorState<D> {
    /// Creates a separately admitted result without exposing transfers or rebinding the source.
    pub(in crate::tensor) fn embedded_as<E: NumericDomain>(
        &self,
        representation: &'static str,
    ) -> Result<TensorState<E>>
    where
        D: EmbedsInto<E>,
    {
        self.derived(
            self.axes().to_vec(),
            representation,
            DomainEmbedding::<D, E>::new(),
        )
    }
}
crate::object::ready_embedding_grammar!(TensorState;
    tensor_addition:NumericDomain,
    tensor_subtraction:NumericDomain,
    hadamard_product:NumericDomain,
    entrywise_division:FieldDomain,
);

/// Scalar actions preserve the tensor's argument signature while embedding both domains explicitly.
macro_rules! scalar_actions {($($method:ident=>$operation:ident:$bound:ident),*)=>{$(
    impl<D:NumericDomain,E:NumericDomain> crate::ResultWriter<&Tensor<D>,crate::CodomainDestination<crate::NewObject,E>>
    where D:EmbedsInto<E> {
        #[doc=concat!("Defines ",stringify!($method)," by a scalar in the explicitly requested codomain, without a broadcast temporary.")]
        pub fn $method<R>(self,right:&crate::scalar::Scalar<R>)->Result<Tensor<E>>
        where R:EmbedsInto<E>,E:crate::domain::$bound {
            let left=self.source.definition.operand_in_domain::<E>()?;
            let right=right.definition.operand_in_domain::<E>()?;
            Ok(Tensor::from_definition(left.binary(&right,crate::object::BinaryArithmetic::$operation,true)?))
        }
    }
    impl<D:NumericDomain,E:NumericDomain> crate::ResultWriter<&TensorState<D>,crate::CodomainDestination<crate::NewObject,E>>
    where D:EmbedsInto<E> {
        #[doc=concat!("Computes ",stringify!($method)," in the explicit codomain without changing either source binding.")]
        pub fn $method<R>(self,right:&crate::scalar::ScalarState<R>)->Result<TensorState<E>>
        where R:EmbedsInto<E>,E:crate::domain::$bound {
            let representation=crate::preparation::embedding_representation::<D,R,E>(self.source.representation_name(),right.representation_name())?;
            let left=self.source.embedded_as::<E>(representation)?;
            let right=right.embedded_as::<E>(representation)?;
            crate::ResultWriter{source:&left,destination:crate::NewObject}.$method(&right)
        }
    }
    impl<D:NumericDomain,E:NumericDomain> crate::ResultWriter<Tensor<D>,crate::CodomainDestination<crate::NewObject,E>>
    where D:EmbedsInto<E> {
        #[doc=concat!("Consumes the definition for ",stringify!($method),"; an error returns its unchanged source.")]
        pub fn $method<R>(self,right:&crate::scalar::Scalar<R>)->std::result::Result<Tensor<E>,Box<crate::OperationFailure<Tensor<D>>>>
        where R:EmbedsInto<E>,E:crate::domain::$bound {
            crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl<D:NumericDomain,E:NumericDomain> crate::ResultWriter<TensorState<D>,crate::CodomainDestination<crate::NewObject,E>>
    where D:EmbedsInto<E> {
        #[doc=concat!("Consumes the owner for ",stringify!($method),"; an error returns its unchanged source.")]
        pub fn $method<R>(self,right:&crate::scalar::ScalarState<R>)->std::result::Result<TensorState<E>,Box<crate::OperationFailure<TensorState<D>>>>
        where R:EmbedsInto<E>,E:crate::domain::$bound {
            crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
)*};}
scalar_actions!(scalar_addition=>Addition:NumericDomain,scalar_multiplication=>Multiplication:NumericDomain,scalar_division=>Division:FieldDomain);

/// Ranked wrappers forward domain-changing operations without creating a parallel numerical implementation.
macro_rules! ranked_embedding {
    ($object:ident; $($method:ident:$bound:ident),*)=>{
        impl<D:NumericDomain,E:NumericDomain> crate::ResultWriter<&super::$object<D>,crate::CodomainDestination<crate::NewObject,E>> where D:EmbedsInto<E> {
            /// Creates an independent canonical embedding with unchanged mathematical indices.
            pub fn domain_embedding(self)->Result<super::$object<E>> {
                Ok(super::$object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:self.destination}.domain_embedding()?})
            }
            /// Computes the principal square root in the explicitly requested field.
            pub fn square_root(self)->Result<super::$object<E>> where E:crate::domain::FieldDomain {
                Ok(super::$object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:self.destination}.square_root()?})
            }
            $(
                #[doc=concat!("Computes ",stringify!($method)," through the shared tensor embedding contract.")]
                pub fn $method<R>(self,right:&super::$object<R>)->Result<super::$object<E>> where R:EmbedsInto<E>,E:crate::domain::$bound {
                    Ok(super::$object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:self.destination}.$method(&right.tensor)?})
                }
            )*
        }
        impl<D:NumericDomain,E:NumericDomain> crate::ResultWriter<super::$object<D>,crate::CodomainDestination<crate::NewObject,E>> where D:EmbedsInto<E> {
            /// Consumes on success; a failed embedding returns the original ranked owner or definition.
            pub fn domain_embedding(self)->std::result::Result<super::$object<E>,Box<crate::OperationFailure<super::$object<D>>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.domain_embedding().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            /// Consumes on success; a failed square root returns the original ranked owner or definition.
            pub fn square_root(self)->std::result::Result<super::$object<E>,Box<crate::OperationFailure<super::$object<D>>>> where E:crate::domain::FieldDomain {
                crate::ResultWriter{source:&self.source,destination:self.destination}.square_root().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            $(
                #[doc=concat!("Consumes for ",stringify!($method),"; failure returns the unchanged ranked source.")]
                pub fn $method<R>(self,right:&super::$object<R>)->std::result::Result<super::$object<E>,Box<crate::OperationFailure<super::$object<D>>>> where R:EmbedsInto<E>,E:crate::domain::$bound {
                    crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
                }
            )*
        }
    };
}
ranked_embedding!(Vector; tensor_addition:NumericDomain,tensor_subtraction:NumericDomain,hadamard_product:NumericDomain,entrywise_division:FieldDomain);
ranked_embedding!(Matrix; tensor_addition:NumericDomain,tensor_subtraction:NumericDomain,hadamard_product:NumericDomain,entrywise_division:FieldDomain);
ranked_embedding!(VectorState; tensor_addition:NumericDomain,tensor_subtraction:NumericDomain,hadamard_product:NumericDomain,entrywise_division:FieldDomain);
ranked_embedding!(MatrixState; tensor_addition:NumericDomain,tensor_subtraction:NumericDomain,hadamard_product:NumericDomain,entrywise_division:FieldDomain);

// Supplied real results determine their field width; no provisional f32 copy is needed.
impl TensorState<crate::domain::Integer> {
    fn metric_in_real_domain_as(
        &self,
        representation: &'static str,
    ) -> Result<TensorState<crate::domain::Real>> {
        self.embedded_as::<crate::domain::Real>(representation)
    }
}
use super::TensorUpdate;
use crate::scalar::{Scalar, ScalarState, ScalarUpdate};
/// Scalar metrics retain the same implementation across result ownership choices.
macro_rules! tensor_scalar_metrics {($generics:tt $domain:ty;$mode:ident;$($method:ident),*)=>{$(
    crate::object::metric_supplied!($generics $domain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;$mode;$method());
)*};}
tensor_scalar_metrics!([D:crate::domain::FieldDomain] D;field;euclidean_norm,squared_euclidean_norm,maximum_absolute_magnitude);
tensor_scalar_metrics!([] crate::domain::Integer;integer;euclidean_norm,squared_euclidean_norm,maximum_absolute_magnitude);
/// Existing field metrics also admit consuming their source.
macro_rules! tensor_owned_metrics {($($method:ident),*)=>{$(
    crate::object::metric_owned!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Scalar,ScalarState;$method());
)*};}
tensor_owned_metrics!(
    euclidean_norm,
    squared_euclidean_norm,
    maximum_absolute_magnitude
);
crate::object::metric_owned!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Tensor,TensorState;absolute_value());
crate::object::metric_owned!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Tensor,TensorState;squared_magnitude());
crate::object::metric_owned!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Tensor,TensorState;axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_owned!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Tensor,TensorState;axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;field;axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([D:crate::domain::FieldDomain] D;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;field;axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([] crate::domain::Integer;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;integer;axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([] crate::domain::Integer;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;integer;axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([] crate::domain::Complex;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;field;absolute_value());
crate::object::metric_supplied!([] crate::domain::Complex;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;field;squared_magnitude());
crate::object::metric_supplied!([] crate::domain::Integer;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;integer;absolute_value());
crate::object::metric_supplied!([] crate::domain::Integer;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;integer;squared_magnitude());
