//! One host-function grammar for independently usable scalar and tensor layers.
/// Generates callback APIs while keeping the actual native loop in the shared compiler.
macro_rules! host_mappings {
    ($object:ident,$state:ident,$update:ident,$unary:ident,$binary:ident $(,$field:ident)?) => {
        impl crate::ResultWriter<&$object, crate::NewObject> {
            /// Defines a checked native host callback; its input type is an explicit binding requirement.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$object> {
                let source = self.source.$($field.)?definition.clone().with_representation::<R>()?;
                Ok($object::from_definition(
                    crate::object::InferredDefinition::primitive(
                        source.axes().into(),
                        vec![crate::preparation::CapturedObject::new(source)],
                        crate::preparation::UnaryMapping {
                            function: std::sync::Arc::new(function),
                            representation: std::marker::PhantomData::<R>,
                        },
                    )?
                    .with_representation::<R>()?,
                ))
            }
            /// Defines a binary callback over equal logical index sets, with no casts or implicit broadcasting.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$object,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$object> {
                crate::domain::compatible_axes(
                    self.source.$($field.)?definition.axes(),
                    right.$($field.)?definition.axes(),
                )?;
                let left = self.source.$($field.)?definition.clone().with_representation::<R>()?;
                let right = right.$($field.)?definition.clone().with_representation::<R>()?;
                Ok($object::from_definition(
                    crate::object::InferredDefinition::primitive(
                        left.axes().into(),
                        vec![
                            crate::preparation::CapturedObject::new(left),
                            crate::preparation::CapturedObject::new(right),
                        ],
                        crate::preparation::BinaryMapping {
                            function: std::sync::Arc::new(function),
                            representation: std::marker::PhantomData::<R>,
                        },
                    )?
                    .with_representation::<R>()?,
                ))
            }
        }
        impl crate::ResultWriter<&$state, crate::NewObject> {
            /// Executes a host callback inside compute's managed scope; representation mismatch is an error.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$state> {
                let instance = self.source.$($field.)?instance()?;
                let metadata = instance.metadata();
                Ok($state::from_instance(crate::preparation::ready_unary(
                    &*instance,
                    &metadata,
                    metadata.clone(),
                    crate::preparation::UnaryMapping {
                        function: std::sync::Arc::new(function),
                        representation: std::marker::PhantomData::<R>,
                    },
                )?))
            }
            /// Executes one statically typed function per corresponding entry, with managed input access.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$state,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$state> {
                let left = self.source.$($field.)?instance()?;
                let right = right.$($field.)?instance()?;
                let left_metadata = left.metadata();
                let right_metadata = right.metadata();
                Ok($state::from_instance(crate::preparation::ready_binary(
                    &*left,
                    &left_metadata,
                    &*right,
                    &right_metadata,
                    left_metadata.clone(),
                    crate::preparation::BinaryMapping {
                        function: std::sync::Arc::new(function),
                        representation: std::marker::PhantomData::<R>,
                    },
                )?))
            }
        }
        impl crate::ResultWriter<&mut $object, crate::ThisObject> {
            /// Describes a retained custom function update without invoking the callback.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)?;
                $update::from_assignment(self.source, values)
            }
            /// Describes a retained binary custom update, evaluated only during execution.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$object,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)?;
                $update::from_assignment(self.source, values)
            }
        }
        impl crate::ResultWriter<&$object, &mut $object> {
            /// Describes a custom function result in a supplied compatible definition.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update> {
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)?;
                $update::from_assignment(self.destination, values)
            }
            /// Describes a binary callback result in supplied fixed-index storage.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$object,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update> {
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)?;
                $update::from_assignment(self.destination, values)
            }
        }
        impl crate::ResultWriter<&mut $state, crate::ThisObject> {
            /// Validates the complete callback result before modifying this fixed-binding owner.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<()> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)?;
                self.source.assign_result(&values)
            }
            /// Validates all binary callback results before modifying the original owner.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$state,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<()> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)?;
                self.source.assign_result(&values)
            }
        }
        impl crate::ResultWriter<&$state, &mut $state> {
            /// Publishes a completed custom result into compatible supplied storage.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<()> {
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)?;
                self.destination.assign_result(&values)
            }
            /// Publishes a completed binary callback result without resizing or casting.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$state,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<()> {
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)?;
                self.destination.assign_result(&values)
            }
        }
        impl crate::ResultWriter<$object, crate::NewObject> {
            /// Consumes on success; a construction error returns the source definition unchanged.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$object, Box<crate::OperationFailure<$object>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
            /// Consumes on success; a binary callback error returns the original source.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$object,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$object, Box<crate::OperationFailure<$object>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl crate::ResultWriter<$state, crate::NewObject> {
            /// Consumes on success; callback failure returns the original source owner.
            pub fn $unary<R: crate::scalar::Representation>(
                self,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$state, Box<crate::OperationFailure<$state>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
            /// Consumes on success; a binary callback error returns the original source.
            pub fn $binary<R: crate::scalar::Representation>(
                self,
                right: &$state,
                function: impl Fn(
                    crate::scalar::native::ScalarValue<R>,
                    crate::scalar::native::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::native::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$state, Box<crate::OperationFailure<$state>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
pub(crate) use host_mappings;
