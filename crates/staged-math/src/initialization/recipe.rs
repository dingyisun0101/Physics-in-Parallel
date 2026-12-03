use crate::{domain::Domain, scalar::Scalar};
use std::marker::PhantomData;

/// Mathematical recipe for the initial values of an independent object.
#[derive(Clone, Debug)]
pub struct Initializer<D: Domain> {
    /// Numerical meaning, with no machine representation or filled array.
    pub(crate) kind: InitializerKind<D>,
}

/// Built-in initialization meanings lowered after representation binding.
#[derive(Clone, Debug)]
pub(crate) enum InitializerKind<D: Domain> {
    /// Mathematical identity on two equal logical index sets.
    #[cfg(feature = "tensor")]
    IdentityMatrix,
    /// Additive identity of the selected mathematical domain.
    Zero(PhantomData<D>),
    /// Multiplicative identity of the selected mathematical domain.
    One(PhantomData<D>),
    /// One shared scalar definition supplies every entry.
    Constant(Scalar<D>),
    /// Already represented input; binding retains its exact dtype.
    Native(super::source::NativeValues),
}

impl<D: Domain> Initializer<D> {
    /// Converts recipe meaning into the shared object graph, without filling data.
    pub(crate) fn into_definition(
        self,
        axes: std::sync::Arc<[crate::domain::Axis]>,
    ) -> crate::Result<crate::object::ObjectDefinition<D>> {
        use crate::object::{ObjectDefinition, ObjectExpression};
        self.validate_length(crate::domain::validate_axes(&axes)?)?;
        let expression = match self.kind {
            #[cfg(feature = "tensor")]
            InitializerKind::IdentityMatrix => {
                if axes.len() != 2 || axes[0].index_set() != axes[1].index_set() {
                    return Err(crate::Error::new(
                        crate::ErrorKind::Indices,
                        "identity matrix requires identical row and column index sets",
                    ));
                }
                return ObjectDefinition::primitive(
                    axes,
                    Vec::new(),
                    crate::preparation::IdentityMatrix,
                );
            }

            InitializerKind::Zero(_) => ObjectExpression::Literal(std::sync::Arc::from("0")),
            InitializerKind::One(_) => ObjectExpression::Literal(std::sync::Arc::from("1")),
            InitializerKind::Constant(scalar) => {
                ObjectExpression::Broadcast(scalar.definition.inferred())
            }
            InitializerKind::Native(values) => ObjectExpression::Native(values),
        };
        ObjectDefinition::new(axes, expression)
    }
    /// Checks known input cardinality without decoding or creating ready state.
    pub(crate) fn validate_length(&self, expected: usize) -> crate::Result<()> {
        let length = match &self.kind {
            InitializerKind::Native(values) => Some(values.length),
            _ => None,
        };
        if length.is_some_and(|length| length != expected) {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "native input length does not match the object's logical index sets",
            ));
        }
        Ok(())
    }
}

/// Describes filling with the additive identity; no elements are filled now.
pub fn zeros<D: Domain>() -> Initializer<D> {
    Initializer {
        kind: InitializerKind::Zero(PhantomData),
    }
}
/// Describes filling with the multiplicative identity; no elements are filled now.
pub fn ones<D: Domain>() -> Initializer<D> {
    Initializer {
        kind: InitializerKind::One(PhantomData),
    }
}
/// Describes a constant initializer without binding or copying numerical values.
pub fn constant<D: Domain>(value: Scalar<D>) -> Initializer<D> {
    Initializer {
        kind: InitializerKind::Constant(value),
    }
}

/// Describes the identity operator on equal row/column index sets; no values are filled now.
#[cfg(feature = "tensor")]
pub fn identity_matrix<D: crate::domain::NumericDomain>() -> Initializer<D> {
    Initializer {
        kind: InitializerKind::IdentityMatrix,
    }
}
