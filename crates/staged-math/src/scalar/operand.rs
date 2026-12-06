//! Scalar operands lower once during graph construction without copying existing identities.
use super::Scalar;
use crate::{Result, initialization::Initializer};

/// A scalar expression or scalar initialization recipe accepted by deferred operations.
///
/// Existing objects retain their graph identity. Recipes must define an order-zero
/// value; incompatible shapes report an error. This protocol performs no numeric
/// conversion, binding or execution, and is sealed to preserve those guarantees.
pub trait ScalarOperand: sealed::Sealed {}

/// Internal scalar parameter; recipes remain recipes until the containing graph is built.
/// It stays inside the crate; the sealed protocol exposes no caller conversion method.
#[derive(Clone, Debug)]
pub(crate) struct ScalarSource {
    kind: SourceKind,
}
#[derive(Clone, Debug)]
enum SourceKind {
    Object(Scalar),
    Recipe(Box<Initializer>),
}
impl ScalarSource {
    /// Existing objects keep identity; each recipe use creates its own graph instance.
    pub(crate) fn into_expression(self) -> Result<Scalar> {
        match self.kind {
            SourceKind::Object(object) => Ok(object),
            SourceKind::Recipe(recipe) => {
                crate::initialization::InitializerRecipe::define(*recipe, &[])
            }
        }
    }
}

#[allow(
    private_interfaces,
    reason = "this private sealed protocol returns crate-only metadata; it is not a user conversion API"
)]
mod sealed {
    use super::*;
    /// Private lowering contract; callers cannot introduce eager operand adapters.
    pub trait Sealed {
        /// Retains source meaning without constructing an owner or selecting representation.
        fn source(self) -> ScalarSource;
    }
    impl Sealed for Scalar {
        fn source(self) -> ScalarSource {
            ScalarSource {
                kind: SourceKind::Object(self),
            }
        }
    }
    impl Sealed for &Scalar {
        fn source(self) -> ScalarSource {
            self.clone().source()
        }
    }
    impl Sealed for Initializer {
        fn source(self) -> ScalarSource {
            ScalarSource {
                kind: SourceKind::Recipe(Box::new(self)),
            }
        }
    }
    impl Sealed for &Initializer {
        fn source(self) -> ScalarSource {
            self.clone().source()
        }
    }
    impl<R: crate::scalar::Representation> Sealed for R {
        fn source(self) -> ScalarSource {
            Initializer::from(self).source()
        }
    }
    impl<R: crate::scalar::Representation> Sealed for Vec<R> {
        fn source(self) -> ScalarSource {
            Initializer::from(self).source()
        }
    }
}
impl ScalarOperand for Scalar {}
impl ScalarOperand for &Scalar {}
impl ScalarOperand for Initializer {}
impl ScalarOperand for &Initializer {}

/// Resolves the argument once outside execution, preserving object identity and source constraints.
pub(crate) fn scalar_operand(source: impl ScalarOperand) -> Result<Scalar> {
    scalar_source(source).into_expression()
}

/// Holds a builder parameter without giving a reusable recipe an accidental shared identity.
pub(crate) fn scalar_source(source: impl ScalarOperand) -> ScalarSource {
    sealed::Sealed::source(source)
}

impl<R: crate::scalar::Representation> ScalarOperand for R {}
impl<R: crate::scalar::Representation> ScalarOperand for Vec<R> {}
