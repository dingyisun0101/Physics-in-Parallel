//! One host-function grammar for independently usable scalar and tensor layers.
/// Generates callback APIs while keeping the actual native loop in the shared compiler.
macro_rules! host_mappings {
    ($object:ident,$state:ident,$update:ident,$unary:ident,$binary:ident $(,$field:ident)?) => {
        impl<D: crate::domain::Domain> crate::ResultWriter<&$object<D>, crate::NewObject> {
            /// Defines a checked native host callback; its input type is an explicit binding requirement.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$object<D>> {
                let source = self.source.$($field.)?definition.clone().with_representation::<R>()?;
                Ok($object::from_definition(
                    crate::object::ObjectDefinition::primitive(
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
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$object<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$object<D>> {
                crate::domain::compatible_axes(
                    self.source.$($field.)?definition.axes(),
                    right.$($field.)?definition.axes(),
                )?;
                let left = self.source.$($field.)?definition.clone().with_representation::<R>()?;
                let right = right.$($field.)?definition.clone().with_representation::<R>()?;
                Ok($object::from_definition(
                    crate::object::ObjectDefinition::primitive(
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
        impl<D: crate::domain::Domain> crate::ResultWriter<&$state<D>, crate::NewObject> {
            /// Executes a host callback inside compute's managed scope; representation mismatch is an error.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$state<D>> {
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
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$state<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$state<D>> {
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
        impl<D: crate::domain::Domain> crate::ResultWriter<&mut $object<D>, crate::ThisObject> {
            /// Describes a retained custom function update without invoking the callback.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update<D>> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)?;
                $update::from_assignment(self.source, values)
            }
            /// Describes a retained binary custom update, evaluated only during execution.
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$object<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update<D>> {
                let values = crate::ResultWriter {
                    source: &*self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)?;
                $update::from_assignment(self.source, values)
            }
        }
        impl<D: crate::domain::Domain> crate::ResultWriter<&$object<D>, &mut $object<D>> {
            /// Describes a custom function result in a supplied compatible definition.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update<D>> {
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)?;
                $update::from_assignment(self.destination, values)
            }
            /// Describes a binary callback result in supplied fixed-index storage.
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$object<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> crate::Result<$update<D>> {
                let values = crate::ResultWriter {
                    source: self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)?;
                $update::from_assignment(self.destination, values)
            }
        }
        impl<D: crate::domain::Domain> crate::ResultWriter<&mut $state<D>, crate::ThisObject> {
            /// Validates the complete callback result before modifying this fixed-binding owner.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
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
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$state<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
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
        impl<D: crate::domain::Domain> crate::ResultWriter<&$state<D>, &mut $state<D>> {
            /// Publishes a completed custom result into compatible supplied storage.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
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
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$state<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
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
        impl<D: crate::domain::Domain> crate::ResultWriter<$object<D>, crate::NewObject> {
            /// Consumes on success; a construction error returns the source definition unchanged.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$object<D>, Box<crate::OperationFailure<$object<D>>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
            /// Consumes on success; a binary callback error returns the original source.
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$object<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$object<D>, Box<crate::OperationFailure<$object<D>>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$binary(right, function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<D: crate::domain::Domain> crate::ResultWriter<$state<D>, crate::NewObject> {
            /// Consumes on success; callback failure returns the original source owner.
            pub fn $unary<R: crate::scalar::Representation<Domain = D>>(
                self,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$state<D>, Box<crate::OperationFailure<$state<D>>>> {
                crate::ResultWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$unary(function)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
            /// Consumes on success; a binary callback error returns the original source.
            pub fn $binary<R: crate::scalar::Representation<Domain = D>>(
                self,
                right: &$state<D>,
                function: impl Fn(
                    crate::scalar::ScalarValue<R>,
                    crate::scalar::ScalarValue<R>,
                ) -> crate::Result<crate::scalar::ScalarValue<R>>
                + Send
                + Sync
                + 'static,
            ) -> std::result::Result<$state<D>, Box<crate::OperationFailure<$state<D>>>> {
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
