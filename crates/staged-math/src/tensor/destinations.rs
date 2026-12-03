//! Reusable ownership adapters; mathematical kernels and index rules remain shared.
/// Extends an independent tensor result with explicit update and consuming destinations.
macro_rules! tensor_destinations {
    ($bound:path; $method:ident($($argument:ident: $definition_type:ty => $state_type:ty),*)) => {
        impl<D: $bound> crate::ResultWriter<&mut crate::tensor::Tensor<D>, crate::ThisObject> {
            /// Describes a checked update; construction never mutates numerical state.
            pub fn $method(self, $($argument: $definition_type),*) -> crate::Result<crate::tensor::TensorUpdate<D>> {
                let values = crate::ResultWriter { source: &*self.source, destination: crate::NewObject }.$method($($argument),*)?;
                crate::domain::compatible_axes(self.source.axes(), values.axes())?;
                Ok(crate::tensor::TensorUpdate { destination: self.source.clone(), values })
            }
        }
        impl<D: $bound> crate::ResultWriter<&crate::tensor::Tensor<D>, &mut crate::tensor::Tensor<D>> {
            /// Describes writing into an existing compatible object without resizing or casts.
            pub fn $method(self, $($argument: $definition_type),*) -> crate::Result<crate::tensor::TensorUpdate<D>> {
                let values = crate::ResultWriter { source: self.source, destination: crate::NewObject }.$method($($argument),*)?;
                crate::domain::compatible_axes(self.destination.axes(), values.axes())?;
                Ok(crate::tensor::TensorUpdate { destination: self.destination.clone(), values })
            }
        }
        impl<D: $bound> crate::ResultWriter<crate::tensor::Tensor<D>, crate::NewObject> {
            /// Consumes on success; an error returns the unchanged source definition.
            pub fn $method(self, $($argument: $definition_type),*) -> std::result::Result<crate::tensor::Tensor<D>, Box<crate::OperationFailure<crate::tensor::Tensor<D>>>> {
                crate::ResultWriter { source: &self.source, destination: crate::NewObject }.$method($($argument),*)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
        impl<D: $bound> crate::ResultWriter<&mut crate::tensor::TensorState<D>, crate::ThisObject> {
            /// Computes and validates the complete result before writing in place.
            pub fn $method(self, $($argument: $state_type),*) -> crate::Result<()> {
                let result = crate::ResultWriter { source: &*self.source, destination: crate::NewObject }.$method($($argument),*)?;
                self.source.assign_result(&result)
            }
        }
        impl<D: $bound> crate::ResultWriter<&crate::tensor::TensorState<D>, &mut crate::tensor::TensorState<D>> {
            /// Writes a checked result into compatible existing storage, preserving its binding.
            pub fn $method(self, $($argument: $state_type),*) -> crate::Result<()> {
                let result = crate::ResultWriter { source: self.source, destination: crate::NewObject }.$method($($argument),*)?;
                self.destination.assign_result(&result)
            }
        }
        impl<D: $bound> crate::ResultWriter<crate::tensor::TensorState<D>, crate::NewObject> {
            /// Consumes on success; numerical or binding failure returns the source owner.
            pub fn $method(self, $($argument: $state_type),*) -> std::result::Result<crate::tensor::TensorState<D>, Box<crate::OperationFailure<crate::tensor::TensorState<D>>>> {
                crate::ResultWriter { source: &self.source, destination: crate::NewObject }.$method($($argument),*)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
tensor_destinations!(crate::domain::Domain; independent_copy());
tensor_destinations!(crate::domain::Domain; broadcasting(axes: impl IntoIterator<Item=crate::domain::Axis> => impl IntoIterator<Item=crate::domain::Axis>, target_arguments: impl IntoIterator<Item=impl Into<crate::domain::AxisSelector>> => impl IntoIterator<Item=impl Into<crate::domain::AxisSelector>>));
tensor_destinations!(crate::domain::Domain; axis_permutation(names: impl IntoIterator<Item=impl Into<crate::domain::AxisSelector>> => impl IntoIterator<Item=impl Into<crate::domain::AxisSelector>>));
tensor_destinations!(crate::domain::NumericDomain; axis_summation(names: impl IntoIterator<Item=impl Into<crate::domain::AxisSelector>> => impl IntoIterator<Item=impl Into<crate::domain::AxisSelector>>));
tensor_destinations!(crate::domain::NumericDomain; tensor_product(right: &crate::tensor::Tensor<D> => &crate::tensor::TensorState<D>));
tensor_destinations!(crate::domain::NumericDomain; contraction(right: &crate::tensor::Tensor<D> => &crate::tensor::TensorState<D>, pairs: impl IntoIterator<Item=(impl Into<crate::domain::AxisSelector>,impl Into<crate::domain::AxisSelector>)> => impl IntoIterator<Item=(impl Into<crate::domain::AxisSelector>,impl Into<crate::domain::AxisSelector>)>));
tensor_destinations!(crate::domain::NumericDomain; batched_contraction(right: &crate::tensor::Tensor<D> => &crate::tensor::TensorState<D>, contracted: impl IntoIterator<Item=(impl Into<crate::domain::AxisSelector>,impl Into<crate::domain::AxisSelector>)> => impl IntoIterator<Item=(impl Into<crate::domain::AxisSelector>,impl Into<crate::domain::AxisSelector>)>, batches: impl IntoIterator<Item=(impl Into<crate::domain::AxisSelector>,impl Into<crate::domain::AxisSelector>)> => impl IntoIterator<Item=(impl Into<crate::domain::AxisSelector>,impl Into<crate::domain::AxisSelector>)>));
tensor_destinations!(crate::domain::NumericDomain; scalar_addition(right: &crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>));
tensor_destinations!(crate::domain::NumericDomain; scalar_multiplication(right: &crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>));
tensor_destinations!(crate::domain::FieldDomain; scalar_division(right: &crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>));

tensor_destinations!(crate::domain::FieldDomain; euclidean_normalization());
tensor_destinations!(crate::domain::FieldDomain; axis_euclidean_normalization(name: impl Into<crate::domain::AxisSelector> => impl Into<crate::domain::AxisSelector>));

tensor_destinations!(crate::domain::Domain;constant_assignment(value:&crate::scalar::Scalar<D> => &crate::scalar::ScalarState<D>));
tensor_destinations!(crate::domain::NumericDomain;axis_scalar_multiplication(component_axis:impl Into<crate::domain::AxisSelector> => impl Into<crate::domain::AxisSelector>,scales:&crate::tensor::Tensor<D> => &crate::tensor::TensorState<D>));
