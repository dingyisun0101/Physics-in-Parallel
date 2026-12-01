//! Ranked ownership forwarding; numerical algorithms remain in the tensor layer.
/// Defines every ownership form while forwarding the same checked mathematical operation.
macro_rules! ranked_method {
    ($object:ident,$state:ident,$update:ident; [$($generic:tt)*] $domain:ty; $method:ident($($argument:ident: $definition_type:ty => $state_type:ty; $forward:expr),*)) => {
        super::ranked_operations::ranked_method!(@forward $object,$state,$update;[$($generic)*] $domain;$method=>$method($($argument:$definition_type=>$state_type;$forward),*));
    };

    (@forward $object:ident,$state:ident,$update:ident; [$($generic:tt)*] $domain:ty; $method:ident=>$tensor_method:ident($($argument:ident: $definition_type:ty => $state_type:ty; $forward:expr),*)) => {
        impl<$($generic)*> crate::ResultWriter<&$object<$domain>,crate::NewObject> {
            /// Defines the operation using the tensor layer's mathematical contract.
            pub fn $method(self,$($argument:$definition_type),*) -> crate::Result<$object<$domain>> {
                Ok($object { tensor: crate::ResultWriter { source: &self.source.tensor, destination: crate::NewObject }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&mut $object<$domain>,crate::ThisObject> {
            /// Describes an update without retaining this construction-time borrow.
            pub fn $method(self,$($argument:$definition_type),*) -> crate::Result<$update<$domain>> {
                Ok($update { tensor: crate::ResultWriter { source: &mut self.source.tensor, destination: crate::ThisObject }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$object<$domain>,&mut $object<$domain>> {
            /// Describes an update into an existing compatible object without rebinding.
            pub fn $method(self,$($argument:$definition_type),*) -> crate::Result<$update<$domain>> {
                Ok($update { tensor: crate::ResultWriter { source: &self.source.tensor, destination: &mut self.destination.tensor }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$state<$domain>,crate::NewObject> {
            /// Executes into an independent owner through the shared checked tensor kernel.
            pub fn $method(self,$($argument:$state_type),*) -> crate::Result<$state<$domain>> {
                Ok($state { tensor: crate::ResultWriter { source: &self.source.tensor, destination: crate::NewObject }.$tensor_method($($forward),*)? })
            }
        }
        impl<$($generic)*> crate::ResultWriter<&mut $state<$domain>,crate::ThisObject> {
            /// Writes in place after complete validation, preserving the original binding.
            pub fn $method(self,$($argument:$state_type),*) -> crate::Result<()> {
                crate::ResultWriter { source: &mut self.source.tensor, destination: crate::ThisObject }.$tensor_method($($forward),*)
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$state<$domain>,&mut $state<$domain>> {
            /// Writes into supplied storage; numerical failure preserves the destination.
            pub fn $method(self,$($argument:$state_type),*) -> crate::Result<()> {
                crate::ResultWriter { source: &self.source.tensor, destination: &mut self.destination.tensor }.$tensor_method($($forward),*)
            }
        }
        impl<$($generic)*> crate::ResultWriter<$object<$domain>,crate::NewObject> {
            /// Consumes on success; failure recovers the unchanged source definition.
            pub fn $method(self,$($argument:$definition_type),*) -> std::result::Result<$object<$domain>,Box<crate::OperationFailure<$object<$domain>>>> {
                crate::ResultWriter { source: &self.source, destination: crate::NewObject }.$method($($argument),*)
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
        impl<$($generic)*> crate::ResultWriter<$state<$domain>,crate::NewObject> {
            /// Consumes on success; failure recovers the source owner and its fixed binding.
            pub fn $method(self,$($argument:$state_type),*) -> std::result::Result<$state<$domain>,Box<crate::OperationFailure<$state<$domain>>>> {
                crate::ResultWriter { source: &self.source, destination: crate::NewObject }.$method($($argument),*)
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
/// Admits operations by mathematical domain, uniformly across machine representations.
macro_rules! ranked_operations {
    ($object:ident,$state:ident,$update:ident) => {
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::Domain] D; independent_copy());
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::Domain] D; constant_assignment(value:&crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>; value));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; tensor_addition(right:&$object<D> => &$state<D>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; tensor_subtraction(right:&$object<D> => &$state<D>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; hadamard_product(right:&$object<D> => &$state<D>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::FieldDomain] D; entrywise_division(right:&$object<D> => &$state<D>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; scalar_addition(right:&crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>; right));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; scalar_multiplication(right:&crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>; right));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::FieldDomain] D; scalar_division(right:&crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>; right));
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; negation());
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::NumericDomain] D; conjugation());
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::OrderedNumericDomain] D; absolute_value());
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::OrderedNumericDomain] D; squared_magnitude());
        super::ranked_operations::ranked_method!($object,$state,$update; [D:crate::domain::FieldDomain] D; square_root());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Integer; floor_division(right:&$object<crate::domain::Integer> => &$state<crate::domain::Integer>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Integer; euclidean_division(right:&$object<crate::domain::Integer> => &$state<crate::domain::Integer>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Integer; euclidean_remainder(right:&$object<crate::domain::Integer> => &$state<crate::domain::Integer>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Boolean; logical_conjunction(right:&$object<crate::domain::Boolean> => &$state<crate::domain::Boolean>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Boolean; logical_disjunction(right:&$object<crate::domain::Boolean> => &$state<crate::domain::Boolean>; &right.tensor));
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Boolean; logical_negation());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; floor());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; ceiling());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; truncation());
        super::ranked_operations::ranked_method!($object,$state,$update; [] crate::domain::Real; nearest_integer());
    };
}
pub(super) use {ranked_method, ranked_operations};
