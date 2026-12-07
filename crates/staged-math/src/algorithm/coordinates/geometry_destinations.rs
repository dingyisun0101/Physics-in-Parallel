//! Ownership and supplied destinations reuse each geometric operation's sole independent-result implementation.
use super::{Basis, BasisState, LinearMap, LinearMapState, MetricTensor, MetricTensorState};
use crate::{
    NewObject, Result, ThisObject, WriteResultTo,
    destination::{
        markers,
        pending::{Complete, PendingOperation},
    },
};

/// A consumed source is recovered on failure; borrowing and all numerical checks remain in the underlying operation.
macro_rules! consuming {
    ($source:ty, $meaning:ty => $result:ty) => {
        impl<Arguments> Complete<NewObject> for PendingOperation<$source, $meaning, Arguments>
        where
            for<'source> PendingOperation<&'source $source, $meaning, Arguments>:
                Complete<NewObject, Output = Result<$result>>,
        {
            type Output = std::result::Result<$result, Box<crate::OperationFailure<$source>>>;
            fn complete(self, _: NewObject) -> Self::Output {
                PendingOperation::<&$source, $meaning, Arguments>::new(&self.source, self.arguments)
                    .complete(NewObject)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
consuming!(LinearMap,markers::Composition=>LinearMap);
consuming!(LinearMapState,markers::Composition=>LinearMapState);
consuming!(LinearMap,markers::BasisTransformation=>LinearMap);
consuming!(LinearMapState,markers::BasisTransformation=>LinearMapState);
consuming!(LinearMap,markers::Adjoint=>LinearMap);
consuming!(LinearMapState,markers::Adjoint=>LinearMapState);
consuming!(Basis,markers::BasisTransformation=>LinearMap);
consuming!(BasisState,markers::BasisTransformation=>LinearMapState);
consuming!(MetricTensor,markers::BasisTransformation=>MetricTensor);
consuming!(MetricTensorState,markers::BasisTransformation=>MetricTensorState);

/// Scalar-valued geometry may write an explicitly supplied scalar; it never changes its binding.
macro_rules! scalar_results {
 ($meaning:ty) => {
  consuming!(MetricTensor,$meaning=>crate::scalar::Scalar);
  consuming!(MetricTensorState,$meaning=>crate::scalar::ScalarState);
  impl<'source,'destination,Arguments> Complete<&'destination mut crate::scalar::Scalar> for PendingOperation<&'source MetricTensor,$meaning,Arguments>
  where Self:Complete<NewObject,Output=Result<crate::scalar::Scalar>> {
   type Output=Result<crate::scalar::ScalarUpdate>;
   fn complete(self,destination:&'destination mut crate::scalar::Scalar)->Self::Output {
    crate::scalar::ScalarUpdate::from_assignment(destination,self.complete(NewObject)?)
   }
  }
  impl<'source,'destination,Arguments> Complete<&'destination mut crate::scalar::ScalarState> for PendingOperation<&'source MetricTensorState,$meaning,Arguments>
  where Self:Complete<NewObject,Output=Result<crate::scalar::ScalarState>> {
   type Output=Result<()>;
   fn complete(self,destination:&'destination mut crate::scalar::ScalarState)->Self::Output {
    (&self.complete(NewObject)?).write_result_to(destination).assignment()
   }
  }
 };
}
scalar_results!(markers::MetricPairing);
scalar_results!(markers::SquaredNorm);
scalar_results!(markers::Norm);
scalar_results!(markers::SquaredDistance);
scalar_results!(markers::Distance);
scalar_results!(markers::Angle);

/// An in-place map operation may change coefficients only when both mathematical space signatures remain fixed.
macro_rules! map_destinations {
    ($meaning:ty) => {
        impl<'source, 'destination, Arguments> Complete<&'destination mut LinearMap>
            for PendingOperation<&'source LinearMap, $meaning, Arguments>
        where
            Self: Complete<NewObject, Output = Result<LinearMap>>,
        {
            type Output = Result<crate::tensor::MatrixUpdate>;
            fn complete(self, destination: &'destination mut LinearMap) -> Self::Output {
                let result = self.complete(NewObject)?;
                super::map::check_coordinate_indices(
                    destination.source_space(),
                    result.source_space().coordinate_axis(),
                )?;
                super::map::check_coordinate_indices(
                    destination.target_space(),
                    result.target_space().coordinate_axis(),
                )?;
                result
                    .coefficients()
                    .write_result_to(&mut destination.coefficients)
                    .assignment()
            }
        }
        impl<'source, Arguments> Complete<ThisObject>
            for PendingOperation<&'source mut LinearMap, $meaning, Arguments>
        where
            for<'borrow> PendingOperation<&'borrow LinearMap, $meaning, Arguments>:
                Complete<NewObject, Output = Result<LinearMap>>,
        {
            type Output = Result<crate::tensor::MatrixUpdate>;
            fn complete(self, _: ThisObject) -> Self::Output {
                let result = PendingOperation::<&LinearMap, $meaning, Arguments>::new(
                    &*self.source,
                    self.arguments,
                )
                .complete(NewObject)?;
                super::map::check_coordinate_indices(
                    self.source.source_space(),
                    result.source_space().coordinate_axis(),
                )?;
                super::map::check_coordinate_indices(
                    self.source.target_space(),
                    result.target_space().coordinate_axis(),
                )?;
                result
                    .coefficients()
                    .write_result_to(&mut self.source.coefficients)
                    .assignment()
            }
        }
        impl<'source, 'destination, Arguments> Complete<&'destination mut LinearMapState>
            for PendingOperation<&'source LinearMapState, $meaning, Arguments>
        where
            Self: Complete<NewObject, Output = Result<LinearMapState>>,
        {
            type Output = Result<()>;
            fn complete(self, destination: &'destination mut LinearMapState) -> Self::Output {
                let result = self.complete(NewObject)?;
                super::map::check_coordinate_indices(
                    destination.source_space(),
                    result.source_space().coordinate_axis(),
                )?;
                super::map::check_coordinate_indices(
                    destination.target_space(),
                    result.target_space().coordinate_axis(),
                )?;
                result
                    .coefficients()
                    .write_result_to(&mut destination.coefficients)
                    .assignment()
            }
        }
        impl<'source, Arguments> Complete<ThisObject>
            for PendingOperation<&'source mut LinearMapState, $meaning, Arguments>
        where
            for<'borrow> PendingOperation<&'borrow LinearMapState, $meaning, Arguments>:
                Complete<NewObject, Output = Result<LinearMapState>>,
        {
            type Output = Result<()>;
            fn complete(self, _: ThisObject) -> Self::Output {
                let result = PendingOperation::<&LinearMapState, $meaning, Arguments>::new(
                    &*self.source,
                    self.arguments,
                )
                .complete(NewObject)?;
                super::map::check_coordinate_indices(
                    self.source.source_space(),
                    result.source_space().coordinate_axis(),
                )?;
                super::map::check_coordinate_indices(
                    self.source.target_space(),
                    result.target_space().coordinate_axis(),
                )?;
                result
                    .coefficients()
                    .write_result_to(&mut self.source.coefficients)
                    .assignment()
            }
        }
    };
}
map_destinations!(markers::Composition);
map_destinations!(markers::BasisTransformation);
map_destinations!(markers::Adjoint);

/// Geometry advertises only operations with an actual completion in this layer.
macro_rules! supports {
    ($meaning:ty; $($source:ty),+ $(,)?) => {$(impl crate::destination::source::Supports<$meaning> for $source {})+};
}
supports!(markers::Composition; LinearMap,&LinearMap,&mut LinearMap,LinearMapState,&LinearMapState,&mut LinearMapState);
supports!(markers::Adjoint; LinearMap,&LinearMap,&mut LinearMap,LinearMapState,&LinearMapState,&mut LinearMapState);
supports!(markers::BasisTransformation; LinearMap,&LinearMap,&mut LinearMap,LinearMapState,&LinearMapState,&mut LinearMapState,Basis,&Basis,BasisState,&BasisState,MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
supports!(markers::MetricPairing; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
supports!(markers::SquaredNorm; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
supports!(markers::Norm; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
supports!(markers::SquaredDistance; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
supports!(markers::Distance; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
supports!(markers::Angle; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);

consuming!(MetricTensor,markers::IndependentCopy=>MetricTensor);
consuming!(MetricTensorState,markers::IndependentCopy=>MetricTensorState);
supports!(markers::IndependentCopy; MetricTensor,&MetricTensor,MetricTensorState,&MetricTensorState);
