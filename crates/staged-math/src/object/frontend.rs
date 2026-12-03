//! Shared destination grammar for scalar and tensor definitions.
/// Generates one mathematical operation for borrowed and deferred write destinations.
macro_rules! binary_method {
    ($object:ident,$update:ident,$bound:path,$method:ident,$operation:ident,$doc:literal) => {
        impl<D: $bound> crate::ResultWriter<&$object<D>, crate::NewObject> {
            #[doc=$doc]
            pub fn $method(self, right: &$object<D>) -> crate::Result<$object<D>> {
                Ok($object::from_definition(self.source.definition.binary(
                    &right.definition,
                    crate::object::BinaryArithmetic::$operation,
                    false,
                )?))
            }
        }
        impl<D: $bound> crate::ResultWriter<&mut $object<D>, crate::ThisObject> {
            #[doc=$doc]
            pub fn $method(self, right: &$object<D>) -> crate::Result<$update<D>> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$method(right)?;
                Ok($update {
                    destination: self.source.clone(),
                    values,
                })
            }
        }
        impl<D: $bound> crate::ResultWriter<&$object<D>, &mut $object<D>> {
            #[doc=$doc]
            pub fn $method(self, right: &$object<D>) -> crate::Result<$update<D>> {
                crate::domain::compatible_axes(
                    self.source.definition.axes(),
                    self.destination.definition.axes(),
                )?;
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$method(right)?;
                Ok($update {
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
        impl<D: $bound> crate::ResultWriter<&$object<D>, crate::NewObject> {
            #[doc=$doc]
            pub fn $method(self) -> crate::Result<$object<D>> {
                Ok($object::from_definition(
                    self.source
                        .definition
                        .unary(crate::object::UnaryArithmetic::$operation)?,
                ))
            }
        }
        impl<D: $bound> crate::ResultWriter<&mut $object<D>, crate::ThisObject> {
            #[doc=$doc]
            pub fn $method(self) -> crate::Result<$update<D>> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$method()?;
                Ok($update {
                    destination: self.source.clone(),
                    values,
                })
            }
        }
        impl<D: $bound> crate::ResultWriter<&$object<D>, &mut $object<D>> {
            #[doc=$doc]
            pub fn $method(self) -> crate::Result<$update<D>> {
                crate::domain::compatible_axes(
                    self.source.definition.axes(),
                    self.destination.definition.axes(),
                )?;
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$method()?;
                Ok($update {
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
        impl<D: crate::domain::Domain> crate::ResultWriter<&$object<D>, crate::NewObject> {
            /// Describes an independent numerical copy with the unchanged representation.
            pub fn independent_copy(self) -> crate::Result<$object<D>> {
                Ok($object::from_definition(
                    self.source.definition.independent_copy()?,
                ))
            }
            /// Describes an explicit conversion into a new object with the chosen type.
            pub fn conversion<T: crate::scalar::Representation>(
                self,
            ) -> crate::Result<$object<T::Domain>> {
                Ok($object::from_definition(
                    self.source.definition.converted::<T>(false)?,
                ))
            }
            /// Describes a conversion that fails unless every entry survives a native round trip.
            pub fn exact_conversion<T: crate::scalar::Representation>(
                self,
            ) -> crate::Result<$object<T::Domain>> {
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
        impl<D: $bound> crate::ResultWriter<$object<D>, crate::NewObject> {
            /// Consumes on success; a failed unary operation returns the unchanged original source.
            pub fn $method(
                self,
            ) -> std::result::Result<$object<D>, Box<crate::OperationFailure<$object<D>>>> {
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
        impl<D: $bound> crate::ResultWriter<&$object<D>, crate::NewObject> {
            /// Computes a checked unary result in the unchanged domain and representation.
            pub fn $method(self) -> crate::Result<$object<D>> {
                self.source
                    .unary_operation(crate::object::UnaryArithmetic::$operation)
            }
        }
        impl<D: $bound> crate::ResultWriter<&$object<D>, &mut $object<D>> {
            /// Writes a fully checked result into compatible fixed storage.
            pub fn $method(self) -> crate::Result<()> {
                let result = self
                    .source
                    .unary_operation(crate::object::UnaryArithmetic::$operation)?;
                self.destination.assign_result(&result)
            }
        }
        impl<D: $bound> crate::ResultWriter<&mut $object<D>, crate::ThisObject> {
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
        impl<D: crate::domain::Domain> crate::ResultWriter<&$definition<D>, &mut $definition<D>> {
            /// Describes assigning source values to this existing destination with unchanged indices and binding.
            pub fn assignment(self) -> crate::Result<$update<D>> {
                $update::from_assignment(self.destination, self.source.clone())
            }
        }
        impl<D: crate::domain::Domain> crate::ResultWriter<&$state<D>, &mut $state<D>> {
            /// Assigns only after complete shape, representation and value validation; failure preserves the destination.
            pub fn assignment(self) -> crate::Result<()> {
                self.destination.assign_result(self.source)
            }
        }
    };
}
pub(crate) use assignments;
