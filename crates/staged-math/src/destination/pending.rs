//! Ownership and arguments are retained until an explicit result destination completes an operation.
use std::marker::PhantomData;

/// Default operation description, without dense-workspace permission.
#[doc(hidden)]
pub struct NoWorkspace;

/// Explicit permission for admitted dense algorithm working storage.
#[cfg(feature = "algorithms")]
#[doc(hidden)]
pub struct DenseWorkspace;

/// An unfinished mathematical operation; it has no executable or observable value.
///
/// The source retains exactly the shared borrow, exclusive borrow or ownership
/// passed by the caller. Arguments remain unevaluated until destination selection.
/// Dropping a description has no mathematical effect. No buffers, closures or
/// dynamic dispatch are introduced by this adapter.
///
/// An unfinished description cannot execute or initialize:
/// ```compile_fail
/// use staged_math::{MathematicalOperations,real,scalar::Scalar,execution::ExecutionContext};
/// let source=Scalar::declare()?;
/// let mut unfinished=(&source).scalar_addition(real!(2));
/// unfinished.materialize(&ExecutionContext::cpu()?)?;
/// # Ok::<(),staged_math::Error>(())
/// ```
/// Destination-first construction is not a public alternative:
/// ```compile_fail
/// use staged_math::{MathematicalOperations,NewObject,scalar::Scalar};
/// let source=Scalar::declare()?;
/// let result=(&source).write_result_to(NewObject).square_root()?;
/// # Ok::<(),staged_math::Error>(())
/// ```
/// An operation without a mathematical meaning for its receiver is rejected
/// when it is described, even before a destination is selected:
/// ```compile_fail
/// use staged_math::{MathematicalOperations,scalar::Scalar};
/// let source=Scalar::declare()?;
/// let unfinished=(&source).transpose();
/// # Ok::<(),staged_math::Error>(())
/// ```
#[must_use = "complete the mathematical operation with write_result_to(destination)"]
pub struct PendingOperation<Source, Meaning, Arguments, Workspace = NoWorkspace> {
    pub(crate) source: Source,
    pub(crate) arguments: Arguments,
    meaning: PhantomData<fn() -> (Meaning, Workspace)>,
}

impl<Source, Meaning, Arguments, Workspace>
    PendingOperation<Source, Meaning, Arguments, Workspace>
{
    /// Retains operation meaning without performing validation dependent on its destination.
    #[inline]
    pub(crate) fn new(source: Source, arguments: Arguments) -> Self {
        Self {
            source,
            arguments,
            meaning: PhantomData,
        }
    }

    /// Completes this operation with an explicit destination and applies its normal checks.
    ///
    /// Definitions produce deferred expressions or update commands; initialized
    /// sources perform the checked operation now. Unsupported ownership, domain
    /// or result-role combinations are rejected by the type system.
    #[inline]
    pub fn write_result_to<Destination>(
        self,
        destination: Destination,
    ) -> <Self as Complete<Destination>>::Output
    where
        Self: Complete<Destination>,
    {
        self.complete(destination)
    }
}

#[cfg(feature = "algorithms")]
impl<Source, Meaning, Arguments> PendingOperation<Source, Meaning, Arguments> {
    /// Permits admitted dense algorithm workspace while preserving source storage and precision.
    #[inline]
    pub fn with_dense_workspace(
        self,
    ) -> PendingOperation<Source, Meaning, Arguments, DenseWorkspace> {
        PendingOperation::new(self.source, self.arguments)
    }
}

/// Sealed by the unexported module; implementations belong to the source's layer.
#[diagnostic::on_unimplemented(
    message = "this mathematical operation does not support these source, argument and destination types"
)]
#[doc(hidden)]
pub trait Complete<Destination> {
    /// The existing expression, update, initialized value or ownership-preserving error result.
    type Output;
    /// Performs the existing operation after the caller has made its destination explicit.
    fn complete(self, destination: Destination) -> Self::Output;
}
