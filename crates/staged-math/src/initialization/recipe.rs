use crate::scalar::Scalar;

/// Mathematical recipe for the initial values of an independent object.
#[derive(Clone, Debug)]
pub struct Initializer {
    /// Numerical meaning, with no machine representation or filled array.
    pub(crate) kind: InitializerKind,
}

/// Built-in initialization meanings lowered after representation binding.
#[derive(Clone, Debug)]
pub(crate) enum InitializerKind {
    /// Role-specific graph composition, resolved once when axes become available.
    Composed(super::composed::ComposedInitializer),
    /// Mathematical identity on two equal logical index sets.
    #[cfg(feature = "tensor")]
    IdentityMatrix,
    /// Additive identity of the selected mathematical domain.
    Zero,
    /// Multiplicative identity of the selected mathematical domain.
    One,
    /// One shared scalar definition supplies every entry.
    Constant(crate::scalar::ScalarSource),
    /// A scalar decimal literal; array repetition requires an explicit constant recipe.
    ScalarLiteral(Scalar),
    /// Already represented input; binding retains its exact dtype.
    Native(super::source::NativeValues),
}

impl Initializer {
    /// Borrows exact decimal text for a scalar literal recipe; composed/fill recipes have no token.
    pub fn literal_descriptor(&self) -> Option<&crate::scalar::Literal> {
        match &self.kind {
            InitializerKind::ScalarLiteral(source) => source.literal_descriptor(),
            _ => None,
        }
    }
    /// Converts recipe meaning into the shared object graph, without filling data.
    pub(crate) fn into_definition(
        self,
        axes: std::sync::Arc<[crate::domain::Axis]>,
    ) -> crate::Result<crate::object::InferredDefinition> {
        use crate::object::{InferredDefinition, ObjectExpression};
        self.validate_length(crate::domain::validate_axes(&axes)?)?;
        let expression = match self.kind {
            InitializerKind::Composed(recipe) => return recipe.define(&axes),
            InitializerKind::ScalarLiteral(source) => {
                if !axes.is_empty() {
                    return Err(crate::Error::new(
                        crate::ErrorKind::Indices,
                        "a scalar literal initializer requires no axes; use constant(...) to fill an array",
                    ));
                }
                // A reusable recipe has no shared mutable object identity. Each
                // use receives a fresh literal node, while immutable text is shared.
                let ObjectExpression::Literal(token) = &source.definition.node.expression else {
                    return Err(crate::Error::new(
                        crate::ErrorKind::Domain,
                        "scalar literal recipe has no literal source",
                    ));
                };
                let token = std::sync::Arc::clone(token);
                return Ok(match source.definition.node.domain {
                    crate::domain::DomainKind::Real => {
                        crate::object::ObjectDefinition::<crate::domain::Real>::literal(token)
                            .into_inferred()
                    }
                    crate::domain::DomainKind::Integer => {
                        crate::object::ObjectDefinition::<crate::domain::Integer>::literal(token)
                            .into_inferred()
                    }
                    _ => {
                        return Err(crate::Error::new(
                            crate::ErrorKind::Domain,
                            "scalar literal recipe has an invalid mathematical domain",
                        ));
                    }
                });
            }
            #[cfg(feature = "tensor")]
            InitializerKind::IdentityMatrix => {
                if axes.len() != 2 || axes[0].index_set() != axes[1].index_set() {
                    return Err(crate::Error::new(
                        crate::ErrorKind::Indices,
                        "identity matrix requires identical row and column index sets",
                    ));
                }
                return InferredDefinition::primitive(
                    axes,
                    Vec::new(),
                    crate::preparation::IdentityMatrix,
                );
            }

            InitializerKind::Zero => ObjectExpression::Literal(std::sync::Arc::from("0")),
            InitializerKind::One => ObjectExpression::Literal(std::sync::Arc::from("1")),
            InitializerKind::Constant(scalar) => {
                ObjectExpression::Broadcast(scalar.into_expression()?.definition.inferred())
            }
            InitializerKind::Native(values) => ObjectExpression::Native(values),
        };
        InferredDefinition::new(axes, expression)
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
pub fn zeros() -> Initializer {
    Initializer {
        kind: InitializerKind::Zero,
    }
}
/// Describes filling with the multiplicative identity; no elements are filled now.
pub fn ones() -> Initializer {
    Initializer {
        kind: InitializerKind::One,
    }
}
/// Describes a constant initializer without binding or copying numerical values.
pub fn constant(value: impl crate::scalar::ScalarOperand) -> Initializer {
    Initializer {
        kind: InitializerKind::Constant(crate::scalar::scalar_source(value)),
    }
}

/// Describes the identity operator on equal row/column index sets; no values are filled now.
#[cfg(feature = "tensor")]
pub fn identity_matrix() -> Initializer {
    Initializer {
        kind: InitializerKind::IdentityMatrix,
    }
}
