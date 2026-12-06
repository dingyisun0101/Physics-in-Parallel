//! Ranked ownership forwarding; numerical algorithms remain in the tensor layer.
/// Defines every ownership form while forwarding the same checked mathematical operation.
macro_rules! ranked_method {
    ($object:ident,$state:ident,$update:ident; [$($generic:tt)*] $domain:ty; $method:ident($($argument:ident: $definition_type:ty => $state_type:ty; $forward:expr),*)) => {
        super::ranked_operations::ranked_method!(@forward $object,$state,$update;[$($generic)*] $domain;$method=>$method($($argument:$definition_type=>$state_type;$forward),*));
    };

    (@forward $object:ident,$state:ident,$update:ident; [$($generic:tt)*] $domain:ty; $method:ident=>$tensor_method:ident($($argument:ident: $definition_type:ty => $state_type:ty; $forward:expr),*)) => {
        impl<$($generic)*> crate::ResultWriter<&$object,crate::NewObject> {
            /// Defines the operation using the tensor layer's mathematical contract.
            pub fn $method(self,$($argument:$definition_type),*) -> crate::Result<$object> {
                Ok($object { tensor: crate::ResultWriter { source: &self.source.tensor, destination: crate::NewObject }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&mut $object,crate::ThisObject> {
            /// Describes an update without retaining this construction-time borrow.
            pub fn $method(self,$($argument:$definition_type),*) -> crate::Result<$update> {
                Ok($update { tensor: crate::ResultWriter { source: &mut self.source.tensor, destination: crate::ThisObject }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$object,&mut $object> {
            /// Describes an update into an existing compatible object without rebinding.
            pub fn $method(self,$($argument:$definition_type),*) -> crate::Result<$update> {
                Ok($update { tensor: crate::ResultWriter { source: &self.source.tensor, destination: &mut self.destination.tensor }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$state,crate::NewObject> {
            /// Executes into an independent owner through the shared checked tensor kernel.
            pub fn $method(self,$($argument:$state_type),*) -> crate::Result<$state> {
                Ok($state { tensor: crate::ResultWriter { source: &self.source.tensor, destination: crate::NewObject }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&mut $state,crate::ThisObject> {
            /// Writes in place after complete validation, preserving the original binding.
            pub fn $method(self,$($argument:$state_type),*) -> crate::Result<()> {
                crate::ResultWriter { source: &mut self.source.tensor, destination: crate::ThisObject }.$tensor_method($($forward),*)
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$state,&mut $state> {
            /// Writes into supplied storage; numerical failure preserves the destination.
            pub fn $method(self,$($argument:$state_type),*) -> crate::Result<()> {
                crate::ResultWriter { source: &self.source.tensor, destination: &mut self.destination.tensor }.$tensor_method($($forward),*)
            }
        }
        impl<$($generic)*> crate::ResultWriter<$object,crate::NewObject> {
            /// Consumes on success; failure recovers the unchanged source definition.
            pub fn $method(self,$($argument:$definition_type),*) -> std::result::Result<$object,Box<crate::OperationFailure<$object>>> {
                crate::ResultWriter { source: &self.source, destination: crate::NewObject }.$method($($argument),*)
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
        impl<$($generic)*> crate::ResultWriter<$state,crate::NewObject> {
            /// Consumes on success; failure recovers the source owner and its fixed binding.
            pub fn $method(self,$($argument:$state_type),*) -> std::result::Result<$state,Box<crate::OperationFailure<$state>>> {
                crate::ResultWriter { source: &self.source, destination: crate::NewObject }.$method($($argument),*)
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
/// Admits operations by mathematical domain, uniformly across machine representations.
macro_rules! ranked_operations {
    ($object:ident,$state:ident,$update:ident) => {
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; independent_copy());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; constant_assignment(value:impl crate::scalar::ScalarOperand => &crate::scalar::ScalarState; value));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; tensor_addition(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; tensor_subtraction(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; hadamard_product(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; entrywise_division(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; scalar_addition(right:impl crate::scalar::ScalarOperand => &crate::scalar::ScalarState; right));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; scalar_multiplication(right:impl crate::scalar::ScalarOperand => &crate::scalar::ScalarState; right));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; scalar_division(right:impl crate::scalar::ScalarOperand => &crate::scalar::ScalarState; right));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; negation());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; conjugation());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; absolute_value());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; squared_magnitude());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Inferred; square_root());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Integer; floor_division(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Integer; euclidean_division(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Integer; euclidean_remainder(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Boolean; logical_conjunction(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Boolean; logical_disjunction(right:&$object => &$state; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Boolean; logical_negation());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; floor());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; ceiling());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; truncation());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; nearest_integer());
    };
}
pub(super) use {ranked_method, ranked_operations};
