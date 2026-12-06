//! Private API forwarding: ranked objects share tensor identity, storage and kernels.

/// Generates ownership-preserving wrappers, never a second numerical implementation.
macro_rules! ranked_container {
    ($definition:ident, $prepared:ident, $state:ident, $observation:ident, $update:ident, $order:literal) => {
        /// Mathematical definition with fixed index slots and optional write-once initialization.
        #[repr(transparent)]
        #[derive(Clone, Debug)]
        pub struct $definition {
            /// Shared tensor identity; construction establishes the wrapper invariant.
            pub(in crate::tensor) tensor: crate::tensor::Tensor,
        }

        impl<Source:crate::initialization::InitializerRecipe<crate::tensor::Tensor>> crate::initialization::InitializerRecipe<$definition> for Source{
            fn define(self,axes:&[crate::domain::Axis])->crate::Result<$definition>{
                let tensor=crate::tensor::Tensor::from_initializer(axes.to_vec(),self)?;
                $definition::from_tensor(&tensor)
            }
        }
        impl<Destination> crate::WriteResultTo<Destination> for $definition {
            type Writer = crate::ResultWriter<Self,Destination>;
            fn write_result_to(self,destination: Destination) -> Self::Writer { crate::ResultWriter { source:self,destination } }
        }
        impl<Destination> crate::WriteResultTo<Destination> for $state {
            type Writer = crate::ResultWriter<Self,Destination>;
            fn write_result_to(self,destination: Destination) -> Self::Writer { crate::ResultWriter { source:self,destination } }
        }
        impl $definition {
            /// Wraps a same-shape private callback result under the established order invariant.
            pub(in crate::tensor) fn from_definition<SourceDomain: crate::domain::Domain>(definition:crate::object::ObjectDefinition<SourceDomain>)->Self {
                debug_assert_eq!(definition.axes().len(),$order);
                Self{tensor:crate::tensor::Tensor::from_definition(definition)}
            }

            /// Shares a borrowed tensor definition after checking its order, without
            /// copying numerical data or changing identity, indices or representation.
            pub fn from_tensor(source: &crate::tensor::Tensor) -> crate::Result<Self> {
                if source.axes().len() != $order {
                    return Err(crate::Error::new(
                        crate::ErrorKind::Indices,
                        format!(
                            "{} requires {} logical axes; source has {}",
                            stringify!($definition),
                            $order,
                            source.axes().len()
                        ),
                    ));
                }
                Ok(Self {
                    tensor: source.clone(),
                })
            }
            /// Borrows logical axes in mathematical argument order.
            pub fn axes(&self) -> &[crate::domain::Axis] {
                self.tensor.axes()
            }
            /// Attaches a deferred recipe in place, preserving the ranked object's shared identity.
            pub fn with_initializer(&mut self, recipe: impl crate::initialization::InitializerRecipe<Self>) -> crate::Result<()> {
                self.tensor.ensure_unmaterialized()?;
                let source = recipe.define(self.axes())?;
                if source.axes() != self.axes() {
                    return Err(crate::Error::new(crate::ErrorKind::Indices, "initializer returned different logical axes or names from those requested"));
                }
                self.tensor.definition.set_initializer(source.tensor.definition)
            }
            /// Explicitly borrows the general tensor interface without copying data.
            pub fn as_tensor(&self) -> &crate::tensor::Tensor {
                &self.tensor
            }
            /// Forgets the wrapper's order constraint, moving the same definition.
            pub fn into_tensor(self) -> crate::tensor::Tensor {
                self.tensor
            }
            /// Describes a general tensor view; fixing an index can remove an axis.
            pub fn view(
                &self,
                selection: crate::tensor::Selection,
            ) -> crate::Result<crate::tensor::Tensor> {
                self.tensor.view(selection)
            }
            /// Borrows exclusive view construction access without exposing a
            /// mutable tensor handle that could replace this object's shape.
            pub fn view_mut(
                &mut self,
                selection: crate::tensor::Selection,
            ) -> crate::Result<crate::tensor::TensorViewMut<'_>> {
                self.tensor.view_mut(selection)
            }
            /// Selects physical storage before initialization.
            pub fn with_storage(self, storage: crate::tensor::Storage) -> crate::Result<Self> {
                Ok(Self { tensor: self.tensor.with_storage(storage)? })
            }
            /// Adds a hard first-binding requirement; existing values are never cast.
            pub fn with_representation<R: crate::scalar::Representation>(
                self,
            ) -> crate::Result<Self> {
                Ok(Self {
                    tensor: self.tensor.with_representation::<R>()?,
                })
            }
            /// Constrains the mathematical domain without converting values or fixing precision.
            pub fn with_domain<RequestedDomain: crate::domain::Domain>(self) -> crate::Result<Self> {
                Ok(Self { tensor: self.tensor.with_domain::<RequestedDomain>()? })
            }
            /// Resolves binding and specializes the shared tensor compiler without filling data.
            pub fn prepare(
                &self,
                context: &crate::execution::ExecutionContext,
            ) -> crate::Result<$prepared> {
                Ok($prepared {
                    tensor: self.tensor.prepare(context)?,
                })
            }
            /// Initializes this ranked object in place through its shared tensor owner.
            pub fn materialize(&mut self, context: &crate::execution::ExecutionContext) -> crate::Result<()> {
                self.tensor.materialize(context)
            }
            /// Observes this ranked object's materialized numerical values.
            pub fn observe(&self) -> crate::Result<$observation> {
                Ok($observation { tensor: self.tensor.observe()? })
            }
            /// Prepares and initializes one independent numerical owner.
            pub fn instantiate(
                &self,
                context: &crate::execution::ExecutionContext,
            ) -> crate::Result<$state> {
                self.prepare(context)?.instantiate()
            }

            /// Binds a late source and reports its requirements without numerical filling.
            pub fn prepare_from(
                &self,
                source: impl crate::initialization::InitializerRecipe<Self>,
                context: &crate::execution::ExecutionContext,
            ) -> crate::Result<$prepared> {
                let source = source.define(self.axes())?;
                let prepared = self.tensor.definition.prepare_from(source.tensor.definition, context)?;
                Ok($prepared { tensor: crate::tensor::PreparedTensor::from_prepared(prepared) })
            }
        }
        impl crate::initialization::Declarable for $definition {
            fn declare_on_axes(axes: Vec<crate::domain::Axis>) -> crate::Result<Self> {
                if axes.len() != $order {
                    return Err(crate::Error::new(crate::ErrorKind::Indices,
                        concat!(stringify!($definition), " declaration has the wrong number of arguments")));
                }
                Ok(Self::from_definition(crate::object::InferredDefinition::input(axes.into())?))
            }
        }
        impl $definition {
            /// Declares lifetime requirements for minimal checked integer binding.
            pub fn with_integer_bounds(
                self,
                bounds: crate::scalar::IntegerBounds,
            ) -> crate::Result<Self> {
                Ok(Self {
                    tensor: self.tensor.with_integer_bounds(bounds)?,
                })
            }
        }
        impl crate::execution::object::Sealed for $definition {
            #[cfg(feature = "serde")]
            fn initializer_with_axes(self, axes: &[crate::domain::Axis]) -> crate::Result<Self> {
                if self.axes() == axes { Ok(self) } else { self.reindexed_view(axes.to_vec()) }
            }
            fn observation_from(&self, observed: crate::preparation::value::NativeObservation) -> crate::Result<<Self as crate::execution::MathematicalObject>::Observation> {
                Ok(<Self as crate::execution::object::NumericalObservation>::from_observation(observed))
            }
            fn capture(&self) -> crate::preparation::CapturedObject { crate::execution::object::Sealed::capture(&self.tensor) }
            fn object_key(&self) -> usize { crate::execution::object::Sealed::object_key(&self.tensor) }
            fn object_requirements(&self) -> crate::preparation::ObjectRequirements { crate::execution::object::Sealed::object_requirements(&self.tensor) }
        }
        impl crate::execution::object::NumericalObservation for $definition {
            fn from_observation(observed: crate::preparation::value::NativeObservation) -> <Self as crate::execution::MathematicalObject>::Observation {
                $observation { tensor: <crate::tensor::Tensor as crate::execution::object::NumericalObservation>::from_observation(observed) }
            }
}
        impl crate::execution::InitializableObject for $definition {
            type InitialValues = Self;
        }
        impl crate::execution::MathematicalObject for $definition {
            type Observation = $observation;


        }

        /// Reusable preparation with the container's order and numerical bindings fixed.
        #[repr(transparent)]
        pub struct $prepared {
            /// The ordinary tensor plan; no wrapper-specific executor exists.
            pub(in crate::tensor) tensor: crate::tensor::PreparedTensor,
        }
        impl $prepared {
            /// Borrows all selected bindings before numerical initialization.
            pub fn binding_report(&self) -> &crate::execution::BindingReport {
                self.tensor.binding_report()
            }
            /// Initializes an independent owner without rebinding representation.
            pub fn instantiate(&self) -> crate::Result<$state> {
                Ok($state {
                    tensor: self.tensor.instantiate()?,
                })
            }
        }

        /// Independent ready owner with immutable logical order and representation.
        #[repr(transparent)]
        pub struct $state {
            /// Charged tensor storage is moved, never cloned into a second owner.
            pub(in crate::tensor) tensor: crate::tensor::TensorState,
        }
        impl $state {
            /// Wraps a same-index private result without observing or copying its owner.
            pub(in crate::tensor) fn from_instance(instance:staged_compute::Instance<crate::preparation::value::ResidentValue>)->Self {
                debug_assert_eq!(instance.metadata().axes.len(),$order);
                Self{tensor:crate::tensor::TensorState::from_instance(instance)}
            }

            /// Reports the immutable resident format.
            pub fn storage(&self) -> crate::tensor::Storage { self.tensor.storage() }
            /// Publishes only a checked result with matching axes, bounds and fixed representation.
            pub(crate) fn assign_result(&mut self,result:&Self)->crate::Result<()> {self.tensor.assign_result(&result.tensor)}
            /// Encodes exact current values with their fixed representation and mathematical labels.
            pub fn encoded_object(&self)->crate::Result<crate::input::EncodedObject> { self.tensor.encoded_object() }

            /// Rewraps an independent kernel result only after checking the ranked invariant.
            #[cfg(feature="algorithms")]
            pub(crate) fn from_tensor_state(tensor:crate::tensor::TensorState)->crate::Result<Self>{
                if tensor.axes().len()!=$order{return Err(crate::Error::new(crate::ErrorKind::Indices,"kernel result has the wrong tensor order"));}Ok(Self{tensor})
            }
            /// Copies into chosen physical storage while preserving its numerical binding.
            pub fn try_clone_with_storage(&self,storage:crate::tensor::Storage)->crate::Result<Self> {Ok(Self{tensor:self.tensor.try_clone_with_storage(storage)?})}
            /// Consumes on success; failure returns this unchanged owner.
            pub fn try_into_storage(self,storage:crate::tensor::Storage)->std::result::Result<Self,Box<crate::OperationFailure<Self>>> {self.try_clone_with_storage(storage).map_err(|error|Box::new(crate::OperationFailure::new(error,self)))}
            /// Makes an independent copy without selecting a new representation.
            pub fn try_clone(&self) -> crate::Result<Self> { Ok(Self { tensor: self.tensor.try_clone()? }) }
            /// Explicitly copies into a new representation and its mathematical domain.
            pub fn try_clone_as<T: crate::scalar::Representation>(&self) -> crate::Result<$state> {
                Ok($state { tensor: self.tensor.try_clone_as::<T>()? })
            }
            /// Copies only if every entry survives an exact native round trip.
            pub fn try_clone_exact_as<T: crate::scalar::Representation>(&self) -> crate::Result<$state> {
                Ok($state { tensor: self.tensor.try_clone_exact_as::<T>()? })
            }
            /// Consumes on success; numerical failure returns this unchanged owner.
            pub fn try_into_representation<T: crate::scalar::Representation>(self) -> std::result::Result<$state, Box<crate::OperationFailure<Self>>> {
                self.try_clone_as::<T>().map_err(|error| Box::new(crate::OperationFailure::new(error,self)))
            }
            /// Overwrites this fixed-shape owner after complete numerical validation.
            pub fn write_native_values<R: crate::scalar::Representation>(&mut self, values: &[R]) -> crate::Result<()> {
                self.tensor.write_native_values(values)
            }
            /// Returns a shared handle to the owner's existing admitted environment.
            pub fn execution_context(&self) -> crate::Result<crate::execution::ExecutionContext> {
                self.tensor.execution_context()
            }
            /// Borrows logical axes in mathematical argument order.
            pub fn axes(&self) -> &[crate::domain::Axis] {
                self.tensor.axes()
            }
            /// Reports the representation fixed before initialization.
            pub fn representation_name(&self) -> &'static str {
                self.tensor.representation_name()
            }
            /// Borrows declared or derived immutable integer lifetime requirements.
            pub fn integer_bounds(&self) -> Option<&crate::scalar::IntegerBounds> {
                self.tensor.integer_bounds()
            }
            /// Borrows the general tensor interface while retaining this owner's lifetime.
            pub fn as_tensor(&self) -> &crate::tensor::TensorState {
                &self.tensor
            }
            /// Moves the same numerical owner into the general tensor interface.
            pub fn into_tensor(self) -> crate::tensor::TensorState {
                self.tensor
            }
            /// Produces an independent host observation through compute.
            pub fn observe(&self) -> crate::Result<$observation> {
                Ok($observation {
                    tensor: self.tensor.observe()?,
                })
            }
            /// Borrows a general ready region; fixing an index may remove an axis.
            pub fn view(
                &self,
                selection: crate::tensor::Selection,
            ) -> crate::Result<crate::tensor::ReadyTensorView<'_>> {
                self.tensor.view(selection)
            }
            /// Borrows an exclusive ready region without allowing shape replacement.
            pub fn view_mut(
                &mut self,
                selection: crate::tensor::Selection,
            ) -> crate::Result<crate::tensor::ReadyTensorViewMut<'_>> {
                self.tensor.view_mut(selection)
            }
            /// Proves all selected regions disjoint before exposing mutable capabilities.
            pub fn split_views_mut(
                &mut self,
                selections: impl IntoIterator<Item = crate::tensor::Selection>,
            ) -> crate::Result<Vec<crate::tensor::ReadyTensorViewMut<'_>>> {
                self.tensor.split_views_mut(selections)
            }
        }

        /// Independent host observation preserving the container's index slots.
        #[repr(transparent)]
        #[derive(Debug)]
        pub struct $observation {
            /// Typed host values use the same observation representation as tensors.
            pub(in crate::tensor) tensor: crate::tensor::TensorObservation,
        }
        impl $observation {
            /// Encodes observed values and their original mathematical index signature.
            pub fn encoded_object(&self)->crate::Result<crate::input::EncodedObject> { self.tensor.encoded_object() }

            /// Borrows observed axes in mathematical argument order.
            pub fn axes(&self) -> &[crate::domain::Axis] {
                self.tensor.axes()
            }
            /// Reports the observed representation without converting values.
            pub fn representation_name(&self) -> &'static str {
                self.tensor.representation_name()
            }
            /// Borrows retained immutable integer lifetime requirements.
            pub fn integer_bounds(&self) -> Option<&crate::scalar::IntegerBounds> {
                self.tensor.integer_bounds()
            }
            /// Reports independent host payload size, excluding metadata and resident storage.
            pub fn byte_len(&self) -> usize {
                self.tensor.byte_len()
            }
            /// Borrows values in logical axis order; the requested native type must match.
            pub fn native_values<R: crate::scalar::Representation>(&self) -> crate::Result<&[R]> {
                self.tensor.native_values::<R>()
            }
            /// Counts stored values, including dense zeros and explicit sparse signed zeros.
            pub fn stored_entry_count(&self) -> usize { self.tensor.stored_entry_count() }
            /// Visits native stored entries by mathematical indices in declared argument order.
            /// The visitor may stop traversal with an error; prior side effects remain.
            pub fn for_each_stored_entry<R: crate::scalar::Representation>(
                &self, visitor: impl FnMut(&[crate::domain::Index], R) -> crate::Result<()>
            ) -> crate::Result<()> { self.tensor.for_each_stored_entry(visitor) }
            /// Collects independent coordinate/value records without expanding sparse observations.
            pub fn stored_entries<R: crate::scalar::Representation>(&self) -> crate::Result<Vec<crate::tensor::StoredEntry<R>>> {
                self.tensor.stored_entries()
            }
            /// Borrows the general observation interface without copying its payload.
            pub fn as_tensor(&self) -> &crate::tensor::TensorObservation {
                &self.tensor
            }
            /// Moves the same host payload into a general tensor observation.
            pub fn into_tensor(self) -> crate::tensor::TensorObservation {
                self.tensor
            }
        }

        /// Owned future update; construction or dropping never performs mutation.
        #[must_use = "instantiate this update or group it in an UpdatePlan"]
        #[repr(transparent)]
        #[derive(Clone, Debug)]
        pub struct $update {
            /// Existing tensor update carries destination and value identities.
            pub(in crate::tensor) tensor: crate::tensor::TensorUpdate,
        }
        impl $update {
            /// Captures written owners and transitive reads without a separate collection.
            pub fn prepare(&self, context: &crate::execution::ExecutionContext) -> crate::Result<crate::execution::PreparedUpdate<$observation>> {
                let destination = $definition::from_tensor(&self.tensor.destination)?;
                crate::execution::prepare_single_update(&destination, self.clone().into(), context)
            }
            /// Initializes the existing command and shared tensor owner in place.
            pub fn materialize(&mut self, context: &crate::execution::ExecutionContext) -> crate::Result<()> { self.tensor.materialize(context) }
            /// Applies this command once after explicit materialization.
            pub fn execute(&mut self) -> crate::Result<()> { self.tensor.execute() }
            /// Observes the retained written values with the ranked mathematical role.
            pub fn observe(&self) -> crate::Result<$observation> { Ok($observation { tensor: self.tensor.observe()? }) }
            /// Initializes independent starting state; `execute` applies the update once.
            pub fn instantiate(&self, context: &crate::execution::ExecutionContext) -> crate::Result<crate::execution::UpdateState<$observation>> {
                self.prepare(context)?.instantiate()
            }
        }
        impl From<$update> for crate::execution::Update {
            fn from(update: $update) -> Self { update.tensor.into() }
        }
        impl $update {
            /// Borrows the destination's mathematical index signature.
            pub fn destination_axes(&self) -> &[crate::domain::Axis] {
                self.tensor.destination_axes()
            }
            /// Borrows the new values' index signature without performing the update.
            pub fn value_axes(&self) -> &[crate::domain::Axis] {
                self.tensor.value_axes()
            }
        }

        impl crate::ResultWriter<&$definition,crate::NewObject> {
            /// Sums entries into a scalar in the unchanged accumulation precision.
            pub fn summation(self) -> crate::Result<crate::scalar::Scalar> {
                crate::ResultWriter { source: &self.source.tensor, destination: crate::NewObject }.summation()
            }
        }
        impl crate::ResultWriter<&$state,crate::NewObject> {
            /// Sums ready entries into an independent scalar without host observation.
            pub fn summation(self) -> crate::Result<crate::scalar::ScalarState> {
                crate::ResultWriter { source: &self.source.tensor, destination: crate::NewObject }.summation()
            }
        }

    };
}
pub(super) use ranked_container;

/// Names mathematical arguments on definitions, ready owners and observations.
macro_rules! container_axis {
    ($method:ident, $position:literal, $documentation:literal; $($container:ident $(<$domain:ident>)?),+) => {
        $(impl $(<$domain: crate::domain::Domain>)? $container $(<$domain>)? {
            #[doc = $documentation]
            pub fn $method(&self) -> &crate::domain::Axis { &self.axes()[$position] }
        })+
    };
}
pub(super) use container_axis;
