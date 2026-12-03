//! Ranked Fourier adapters preserve role and tensor ownership through the public tensor views.
use super::FourierDomains;
use super::{
    Axis, CodomainDestination, Complex, DomainKind, DomainSet, FourierNormalization, NewObject,
    Real, Result, ResultWriter, ThisObject, definition, ready, ready_for_destination,
};
use crate::tensor::{Matrix, MatrixState, MatrixUpdate, Vector, VectorState, VectorUpdate};

/// Role-preserving borrowed and consuming operations share the tensor descriptor.
macro_rules! ranked_transform {
    ($object:ident,$state:ident,$destination:ty,$target:expr,$complex_only:expr,$method:ident,$inverse:expr) => {
        impl ResultWriter<&$object, $destination> {
            /// Defines the checked transform while retaining the vector/matrix argument role.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<$object> {
                $object::from_tensor(&definition(
                    self.source.as_tensor(),
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $target,
                    $complex_only,
                )?)
            }
        }
        impl ResultWriter<&$state, $destination> {
            /// Computes into an independent owner with the existing component precision.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<$state> {
                $state::from_tensor_state(ready(
                    self.source.as_tensor(),
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $target,
                    $complex_only,
                )?)
            }
        }
        impl ResultWriter<$object, $destination> {
            /// Consumes on success; a descriptor failure returns the unchanged ranked definition.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> std::result::Result<$object, Box<crate::OperationFailure<$object>>> {
                ResultWriter {
                    source: &self.source,
                    destination: self.destination,
                }
                .$method(axis, result_axis, normalization)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<$state, $destination> {
            /// Consumes on success; numerical or binding failure returns the unchanged ranked owner.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> std::result::Result<$state, Box<crate::OperationFailure<$state>>> {
                ResultWriter {
                    source: &self.source,
                    destination: self.destination,
                }
                .$method(axis, result_axis, normalization)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}

/// Supplied and in-place effects validate roles without exposing mutable tensor internals.
macro_rules! ranked_destinations {
    ($object:ident,$state:ident,$update:ident,$method:ident,$inverse:expr,$domains:expr) => {
        impl ResultWriter<&$object, &mut $object> {
            /// Defines a transactional transform into an existing compatible ranked destination.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<$update> {
                let values = $object::from_tensor(&definition(
                    self.source.as_tensor(),
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    $domains,
                    false,
                )?)?;
                $update::from_assignment(self.destination, values)
            }
        }
        impl ResultWriter<&$state, &mut $state> {
            /// Validates destination indices/domain/precision before computing a complete result.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<()> {
                let values = $state::from_tensor_state(ready_for_destination(
                    self.source.as_tensor(),
                    self.destination.as_tensor(),
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    FourierDomains {
                        allowed_results: $domains,
                        complex_source_only: false,
                    },
                )?)?;
                self.destination.assign_result(&values)
            }
        }
        impl ResultWriter<&mut $object, ThisObject> {
            /// Defines a full unchanged-domain Complex transform into this ranked object.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<$update> {
                let values = $object::from_tensor(&definition(
                    self.source.as_tensor(),
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    DomainKind::Complex.admissible(),
                    true,
                )?)?;
                $update::from_assignment(self.source, values)
            }
        }
        impl ResultWriter<&mut $state, ThisObject> {
            /// Computes and validates a full Complex transform before modifying this owner.
            pub fn $method(
                self,
                axis: impl Into<crate::domain::AxisSelector>,
                result_axis: Axis,
                normalization: FourierNormalization,
            ) -> Result<()> {
                let values = $state::from_tensor_state(ready_for_destination(
                    self.source.as_tensor(),
                    self.source.as_tensor(),
                    axis,
                    result_axis,
                    $inverse,
                    normalization,
                    FourierDomains {
                        allowed_results: DomainKind::Complex.admissible(),
                        complex_source_only: true,
                    },
                )?)?;
                self.source.assign_result(&values)
            }
        }
    };
}

macro_rules! ranked {
    ($object:ident,$state:ident,$update:ident) => {
        ranked_transform!($object,$state,NewObject,DomainKind::Complex.admissible(),true,discrete_fourier_transform,false);
        ranked_transform!($object,$state,NewObject,DomainKind::Complex.admissible(),true,inverse_discrete_fourier_transform,true);
        ranked_transform!($object,$state,CodomainDestination<NewObject,Complex>,DomainKind::Complex.admissible(),false,discrete_fourier_transform,false);
        ranked_transform!($object,$state,CodomainDestination<NewObject,Complex>,DomainKind::Complex.admissible(),true,inverse_discrete_fourier_transform,true);
        ranked_transform!($object,$state,CodomainDestination<NewObject,Real>,DomainKind::Real.admissible(),true,inverse_discrete_fourier_transform,true);
        ranked_destinations!($object,$state,$update,discrete_fourier_transform,false,DomainKind::Complex.admissible());
        ranked_destinations!($object,$state,$update,inverse_discrete_fourier_transform,true,DomainSet::FIELD);
    };
}
ranked!(Vector, VectorState, VectorUpdate);
ranked!(Matrix, MatrixState, MatrixUpdate);
