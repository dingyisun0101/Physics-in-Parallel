//! Shared destination grammar for scalar and tensor definitions.
/// Generates one mathematical operation for borrowed and deferred write destinations.
macro_rules! binary_method {
    ($object:ident,$update:ident,$bound:path,$method:ident,$operation:ident,$doc:literal) => {
        crate::object::binary_method!(@select $object,$update,$bound,$method,$operation,$doc);
    };
    (@select Scalar,$update:ident,$bound:path,$method:ident,$operation:ident,$doc:literal) => {
        crate::object::binary_method!(@emit Scalar,$update,$bound,$method,$operation,$doc,
            right, impl crate::scalar::ScalarOperand, [let right = crate::scalar::scalar_operand(right)?;]);
    };
    (@select $object:ident,$update:ident,$bound:path,$method:ident,$operation:ident,$doc:literal) => {
        crate::object::binary_method!(@emit $object,$update,$bound,$method,$operation,$doc,
            right, &$object, []);
    };
    (@emit $object:ident,$update:ident,$bound:path,$method:ident,$operation:ident,$doc:literal,$right:ident,$argument:ty,[$($normalize:tt)*]) => {
        impl crate::ResultWriter<&$object, crate::NewObject> {
            #[doc=$doc]
            pub fn $method(self, $right: $argument) -> crate::Result<$object> {
                $($normalize)*
                Ok($object::from_definition(self.source.definition.binary(
                    &$right.definition,
                    crate::object::BinaryArithmetic::$operation,
                    false,
                )?))
            }
        }
        impl crate::ResultWriter<&mut $object, crate::ThisObject> {
            #[doc=$doc]
            pub fn $method(self, $right: $argument) -> crate::Result<$update> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$method($right)?;
                Ok($update {
                    materialized: Default::default(),
                    destination: self.source.clone(),
                    values,
                })
            }
        }
        impl crate::ResultWriter<&$object, &mut $object> {
            #[doc=$doc]
            pub fn $method(self, $right: $argument) -> crate::Result<$update> {
                crate::domain::compatible_axes(
                    self.source.definition.axes(),
                    self.destination.definition.axes(),
                )?;
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$method($right)?;
                Ok($update {
                    materialized: Default::default(),
                    destination: self.destination.clone(),
                    values,
                })
            }
        }
    };
}
/// Generates domain-admitted unary operations with the same destination choices.
macro_rules! unary_method {
    ($object:ident,$update:ident,$bound:path,$method:ident,$operation:ident,$doc:literal) => {
        impl crate::ResultWriter<&$object, crate::NewObject> {
            #[doc=$doc]
            pub fn $method(self) -> crate::Result<$object> {
                Ok($object::from_definition(
                    self.source
                        .definition
                        .unary(crate::object::UnaryArithmetic::$operation)?,
                ))
            }
        }
        impl crate::ResultWriter<&mut $object, crate::ThisObject> {
            #[doc=$doc]
            pub fn $method(self) -> crate::Result<$update> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$method()?;
                Ok($update {
                    materialized: Default::default(),
                    destination: self.source.clone(),
                    values,
                })
            }
        }
        impl crate::ResultWriter<&$object, &mut $object> {
            #[doc=$doc]
            pub fn $method(self) -> crate::Result<$update> {
                crate::domain::compatible_axes(
                    self.source.definition.axes(),
                    self.destination.definition.axes(),
                )?;
                let values = $object::from_definition(
                    self.source
                        .definition
                        .unary_for_destination(crate::object::UnaryArithmetic::$operation)?,
                );
                Ok($update {
                    materialized: Default::default(),
                    destination: self.destination.clone(),
                    values,
                })
            }
        }
    };
}
/// The target is explicit at an object-creating conversion boundary.
macro_rules! definition_copies {
    ($object:ident) => {
        impl crate::ResultWriter<&$object, crate::NewObject> {
            /// Describes an independent numerical copy with the unchanged representation.
            pub fn independent_copy(self) -> crate::Result<$object> {
                Ok($object::from_definition(
                    self.source.definition.independent_copy()?,
                ))
            }
            /// Describes an explicit conversion into a new object with the chosen type.
            pub fn conversion<T: crate::scalar::Representation>(self) -> crate::Result<$object> {
                Ok($object::from_definition(
                    self.source.definition.converted::<T>(false)?,
                ))
            }
            /// Describes a conversion that fails unless every entry survives a native round trip.
            pub fn exact_conversion<T: crate::scalar::Representation>(
                self,
            ) -> crate::Result<$object> {
                Ok($object::from_definition(
                    self.source.definition.converted::<T>(true)?,
                ))
            }
        }
    };
}
pub(crate) use {binary_method, definition_copies, unary_method};

/// Same-role consuming unary results recover their entire source on failure.
macro_rules! consuming_unary {
    ($object:ident,$bound:path,$method:ident) => {
        impl crate::ResultWriter<$object, crate::NewObject> {
            /// Consumes on success; a failed unary operation returns the unchanged original source.
            pub fn $method(
                self,
            ) -> std::result::Result<$object, Box<crate::OperationFailure<$object>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
/// Ready unary operations share one private typed kernel and transactional assignment boundary.
macro_rules! ready_unary_method {
    ($object:ident,$bound:path,$method:ident,$operation:ident) => {
        impl crate::ResultWriter<&$object, crate::NewObject> {
            /// Computes a checked unary result in the unchanged domain and representation.
            pub fn $method(self) -> crate::Result<$object> {
                self.source
                    .unary_operation(crate::object::UnaryArithmetic::$operation)
            }
        }
        impl crate::ResultWriter<&$object, &mut $object> {
            /// Writes a fully checked result into compatible fixed storage.
            pub fn $method(self) -> crate::Result<()> {
                let result = self.source.unary_operation_to(
                    crate::object::UnaryArithmetic::$operation,
                    self.destination.representation_name(),
                )?;
                self.destination.assign_result(&result)
            }
        }
        impl crate::ResultWriter<&mut $object, crate::ThisObject> {
            /// Updates in place after validation; numerical failure preserves the source.
            pub fn $method(self) -> crate::Result<()> {
                let result = self
                    .source
                    .unary_operation(crate::object::UnaryArithmetic::$operation)?;
                self.source.assign_result(&result)
            }
        }
        crate::object::consuming_unary!($object, $bound, $method);
    };
}
pub(crate) use {consuming_unary, ready_unary_method};
/// Supplied-destination assignment copies values without a fabricated arithmetic operation.
macro_rules! assignments {
    ($definition:ident, $state:ident, $update:ident) => {
        impl crate::ResultWriter<&$definition, &mut $definition> {
            /// Describes assigning source values to this existing destination with unchanged indices and binding.
            pub fn assignment(self) -> crate::Result<$update> {
                $update::from_assignment(self.destination, self.source.clone())
            }
        }
        impl crate::ResultWriter<&$state, &mut $state> {
            /// Assigns only after complete shape, representation and value validation; failure preserves the destination.
            pub fn assignment(self) -> crate::Result<()> {
                self.destination.assign_result(self.source)
            }
        }
    };
}
pub(crate) use assignments;
