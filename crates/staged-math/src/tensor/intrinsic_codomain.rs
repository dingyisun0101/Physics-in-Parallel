//! Intrinsically Real metrics infer their codomain without converting operands.
use crate::{
    CodomainDestination, NewObject,
    destination::{
        markers,
        pending::{Complete, PendingOperation},
    },
    domain::Real,
};

/// An omitted codomain uses the existing checked Real route. Source capability,
/// argument shape, ownership and representation checks remain exactly those of
/// that route; forwarding introduces no numerical work or runtime dispatch.
macro_rules! intrinsic_real_metric {
    ($($meaning:ident),+ $(,)?) => {$(
        impl<Source, Arguments, Workspace> Complete<NewObject>
            for PendingOperation<Source, markers::$meaning, Arguments, Workspace>
        where
            Self: Complete<CodomainDestination<NewObject, Real>>,
        {
            type Output = <Self as Complete<CodomainDestination<NewObject, Real>>>::Output;

            #[inline]
            fn complete(self, _: NewObject) -> Self::Output {
                <Self as Complete<CodomainDestination<NewObject, Real>>>::complete(
                    self, NewObject.codomain::<Real>(),
                )
            }
        }
    )+};
}

intrinsic_real_metric!(
    EuclideanNorm,
    SquaredEuclideanNorm,
    FrobeniusNorm,
    SquaredFrobeniusNorm,
    MaximumAbsoluteMagnitude,
    AxisEuclideanNorms,
    AxisSquaredEuclideanNorms,
);
