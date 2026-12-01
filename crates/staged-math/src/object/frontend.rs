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
