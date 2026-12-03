use super::Tensor;
use super::TensorState;

use crate::{Result, domain::NumericDomain, preparation::DomainInclusion};
impl TensorState {
    /// Creates a separately admitted result without exposing transfers or rebinding the source.
    pub(in crate::tensor) fn embedded_as<E: NumericDomain>(
        &self,
        representation: &'static str,
    ) -> Result<TensorState> {
        self.derived(
            self.axes().to_vec(),
            representation,
            DomainInclusion::new::<E>()?,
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
    impl<E:NumericDomain> crate::ResultWriter<&Tensor,crate::CodomainDestination<crate::NewObject,E>>
    {
        #[doc=concat!("Defines ",stringify!($method)," by a scalar in the explicitly requested codomain, without a broadcast temporary.")]
        pub fn $method(self,right:&crate::scalar::Scalar)->Result<Tensor>
        where E:crate::domain::$bound {
            let left=self.source.definition.operand_inclusion::<E>()?;
            let right=right.definition.operand_inclusion::<E>()?;
            Ok(Tensor::from_definition(left.binary(&right,crate::object::BinaryArithmetic::$operation,true)?))
        }
    }
    impl<E:NumericDomain> crate::ResultWriter<&TensorState,crate::CodomainDestination<crate::NewObject,E>>
    {
        #[doc=concat!("Computes ",stringify!($method)," in the explicit codomain without changing either source binding.")]
        pub fn $method(self,right:&crate::scalar::ScalarState)->Result<TensorState>
        where E:crate::domain::$bound {
            let representation=crate::preparation::embedding_representation::<E>(self.source.representation_name(),right.representation_name())?;
            let left=self.source.embedded_as::<E>(representation)?;
            let right=right.embedded_as::<E>(representation)?;
            crate::ResultWriter{source:&left,destination:crate::NewObject}.$method(&right)
        }
    }
    impl<E:NumericDomain> crate::ResultWriter<Tensor,crate::CodomainDestination<crate::NewObject,E>>
    {
        #[doc=concat!("Consumes the definition for ",stringify!($method),"; an error returns its unchanged source.")]
        pub fn $method(self,right:&crate::scalar::Scalar)->std::result::Result<Tensor,Box<crate::OperationFailure<Tensor>>>
        where E:crate::domain::$bound {
            crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl<E:NumericDomain> crate::ResultWriter<TensorState,crate::CodomainDestination<crate::NewObject,E>>
    {
        #[doc=concat!("Consumes the owner for ",stringify!($method),"; an error returns its unchanged source.")]
        pub fn $method(self,right:&crate::scalar::ScalarState)->std::result::Result<TensorState,Box<crate::OperationFailure<TensorState>>>
        where E:crate::domain::$bound {
            crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
)*};}
scalar_actions!(scalar_addition=>Addition:NumericDomain,scalar_multiplication=>Multiplication:NumericDomain,scalar_division=>Division:FieldDomain);

/// Ranked wrappers forward domain-changing operations without creating a parallel numerical implementation.
macro_rules! ranked_embedding {
    ($object:ident; $($method:ident:$bound:ident),*)=>{
        impl<E:NumericDomain> crate::ResultWriter<&super::$object,crate::CodomainDestination<crate::NewObject,E>> {
            /// Creates an independent canonical embedding with unchanged mathematical indices.
            pub fn domain_embedding(self)->Result<super::$object> {
                Ok(super::$object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:self.destination}.domain_embedding()?})
            }
            /// Computes the principal square root in the explicitly requested field.
            pub fn square_root(self)->Result<super::$object> where E:crate::domain::FieldDomain {
                Ok(super::$object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:self.destination}.square_root()?})
            }
            $(
                #[doc=concat!("Computes ",stringify!($method)," through the shared tensor embedding contract.")]
                pub fn $method(self,right:&super::$object)->Result<super::$object> where E:crate::domain::$bound {
                    Ok(super::$object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:self.destination}.$method(&right.tensor)?})
                }
            )*
        }
        impl<E:NumericDomain> crate::ResultWriter<super::$object,crate::CodomainDestination<crate::NewObject,E>> {
            /// Consumes on success; a failed embedding returns the original ranked owner or definition.
            pub fn domain_embedding(self)->std::result::Result<super::$object,Box<crate::OperationFailure<super::$object>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.domain_embedding().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            /// Consumes on success; a failed square root returns the original ranked owner or definition.
            pub fn square_root(self)->std::result::Result<super::$object,Box<crate::OperationFailure<super::$object>>> where E:crate::domain::FieldDomain {
                crate::ResultWriter{source:&self.source,destination:self.destination}.square_root().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            $(
                #[doc=concat!("Consumes for ",stringify!($method),"; failure returns the unchanged ranked source.")]
                pub fn $method(self,right:&super::$object)->std::result::Result<super::$object,Box<crate::OperationFailure<super::$object>>> where E:crate::domain::$bound {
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
impl TensorState {
    fn metric_in_real_domain_as(&self, representation: &'static str) -> Result<TensorState> {
        self.embedded_as::<crate::domain::Real>(representation)
    }
}
use super::TensorUpdate;
use crate::scalar::{Scalar, ScalarState, ScalarUpdate};
/// Scalar metrics retain the same implementation across result ownership choices.
macro_rules! tensor_scalar_metrics {($generics:tt $domain:ty;$mode:ident;$($method:ident),*)=>{$(
    crate::object::metric_supplied!($generics $domain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;$mode;$method());
)*};}
tensor_scalar_metrics!([] crate::domain::Inferred;field;euclidean_norm,squared_euclidean_norm,maximum_absolute_magnitude);
/// Existing field metrics also admit consuming their source.
macro_rules! tensor_owned_metrics {($($method:ident),*)=>{$(
    crate::object::metric_owned!([] crate::domain::Inferred;Tensor,TensorState=>Scalar,ScalarState;$method());
)*};}
tensor_owned_metrics!(
    euclidean_norm,
    squared_euclidean_norm,
    maximum_absolute_magnitude
);
crate::object::metric_owned!([] crate::domain::Inferred;Tensor,TensorState=>Tensor,TensorState;absolute_value());
crate::object::metric_owned!([] crate::domain::Inferred;Tensor,TensorState=>Tensor,TensorState;squared_magnitude());
crate::object::metric_owned!([] crate::domain::Inferred;Tensor,TensorState=>Tensor,TensorState;axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_owned!([] crate::domain::Inferred;Tensor,TensorState=>Tensor,TensorState;axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([] crate::domain::Inferred;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;field;axis_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
crate::object::metric_supplied!([] crate::domain::Inferred;Tensor,TensorState=>Tensor,TensorState,TensorUpdate;field;axis_squared_euclidean_norms(name:impl Into<crate::domain::AxisSelector>));
