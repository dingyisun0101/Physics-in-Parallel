use crate::domain::{Domain, Integer, Real};
use std::sync::Arc;

/// An exact numerical token descriptor retained until first representation binding.
#[derive(Clone, Debug)]
pub struct Literal {
    /// Text is immutable source information, not an already-rounded float.
    text: Arc<str>,
}

impl Literal {
    /// Borrows the original numerical token without evaluating it as a float.
    pub fn token(&self) -> &str {
        &self.text
    }
}

/// Mathematical scalar definition with stable identity and optional write-once initialization.
#[derive(Clone, Debug)]
pub struct Scalar {
    /// Shared numerical identity; the scalar has an order-zero signature.
    pub(crate) definition: crate::object::InferredDefinition,
    /// Original token exists only for a literal, not a computed expression.
    literal: Option<Literal>,
}
impl Scalar {
    /// Declares a scalar identity without a recipe, numerical owner or selected device.
    /// Native representation requirements follow through `with_representation`;
    /// typed source values attach through `with_initializer` and do not select the object width.
    pub fn declare() -> crate::Result<Self> {
        crate::initialization::declare([])
    }
    /// Attaches one deferred recipe in place without replacing identity used by earlier equations.
    /// Duplicate sources, a changed signature or a dependency cycle leave the declaration unchanged.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Self>,
    ) -> crate::Result<()> {
        self.definition
            .attach_initializer(|axes| Ok(recipe.define(axes)?.definition))
    }
    /// Retains exact source text without selecting a machine representation.
    pub(crate) fn token<SourceDomain: Domain>(text: &str) -> Self {
        let text: Arc<str> = Arc::from(text);
        Self {
            definition: crate::object::ObjectDefinition::<SourceDomain>::literal(Arc::clone(&text))
                .into_inferred(),
            literal: Some(Literal { text }),
        }
    }
    /// Wraps a scalar result produced by a higher mathematical layer.
    pub(crate) fn from_definition<SourceDomain: Domain>(
        definition: crate::object::ObjectDefinition<SourceDomain>,
    ) -> Self {
        debug_assert!(definition.axes().is_empty());
        Self {
            definition: definition.into_inferred(),
            literal: None,
        }
    }
    /// Describes initialization without choosing a numerical representation.
    pub(crate) fn from_initializer(
        initializer: impl crate::initialization::InitializerRecipe<Self>,
    ) -> crate::Result<Self> {
        initializer.define(&[])
    }
    /// Borrows the exact source token when this definition is a literal.
    pub fn literal_descriptor(&self) -> Option<&Literal> {
        self.literal.as_ref()
    }
    /// Returns this identity's configured handle with a hard first-binding requirement.
    /// This does not fill numerical values or select immediate execution, and is never a cast.
    pub fn with_representation<R: crate::scalar::Representation>(self) -> crate::Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Ok(Self {
            definition: self.definition.with_representation::<R>()?,
            literal: self.literal,
        })
    }
    /// Constrains the mathematical domain without converting values or selecting precision.
    pub fn with_domain<RequestedDomain: Domain>(self) -> crate::Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Ok(Self {
            definition: self
                .definition
                .in_domain::<RequestedDomain>()?
                .into_inferred(),
            literal: self.literal,
        })
    }
}
impl crate::initialization::Declarable for Scalar {
    fn declare_on_axes(axes: Vec<crate::domain::Axis>) -> crate::Result<Self> {
        if !axes.is_empty() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "a scalar declaration has no index arguments",
            ));
        }
        Ok(Self::from_definition(
            crate::object::InferredDefinition::input(axes.into())?,
        ))
    }
}
impl Scalar {
    /// Supplies checked lifetime requirements for minimal integer representation.
    pub fn with_integer_bounds(self, bounds: crate::scalar::IntegerBounds) -> crate::Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Ok(Self {
            definition: self.definition.with_integer_bounds(bounds)?,
            literal: self.literal,
        })
    }
}

/// Validates decimal literal grammar at compile time, without evaluating values.
#[doc(hidden)]
pub const fn valid_token(text: &str, real: bool) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    let mut digits = 0;
    let mut exponent_digits = 0;
    let mut point = false;
    let mut exponent = false;
    let mut sign_allowed = true;
    let mut trailing_space = false;
    while index < bytes.len() {
        let character = bytes[index];
        index += 1;
        match character {
            b' ' | b'\t' | b'\n' | b'\r' => {
                // stringify! may separate the leading sign from its literal.
                // Whitespace after digits may only terminate the token.
                if digits > 0 {
                    trailing_space = true;
                }
            }
            _ if trailing_space => return false,
            b'+' | b'-' if sign_allowed => {
                sign_allowed = false;
            }
            b'0'..=b'9' => {
                if exponent {
                    exponent_digits += 1;
                } else {
                    digits += 1;
                }
                sign_allowed = false;
            }
            b'_' if digits > 0 && !sign_allowed => {}
            b'.' if real && !point && !exponent => {
                point = true;
                sign_allowed = false;
            }
            b'e' | b'E' if real && !exponent && digits > 0 => {
                exponent = true;
                sign_allowed = true;
            }
            _ => return false,
        }
    }
    digits > 0 && (!exponent || exponent_digits > 0)
}

impl crate::initialization::Initializer {
    /// Retains a validated decimal/scientific token from configuration without parsing through f64.
    /// Numerical representability is checked when preparation selects the first binding.
    pub fn from_real_decimal(text: impl AsRef<str>) -> crate::Result<Self> {
        let text = text.as_ref();
        if !valid_token(text, true) {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "real decimal source requires an unsuffixed finite decimal or scientific token",
            ));
        }
        Ok(Self {
            kind: crate::initialization::InitializerKind::ScalarLiteral(Scalar::token::<Real>(
                text,
            )),
        })
    }
    /// Creates a descriptor from validated macro tokens, with no intermediate f64.
    #[doc(hidden)]
    pub fn from_real_token(token: &'static str) -> Self {
        Self {
            kind: crate::initialization::InitializerKind::ScalarLiteral(Scalar::token::<Real>(
                token,
            )),
        }
    }
}
impl crate::initialization::Initializer {
    /// Retains an exact decimal integer from configuration without selecting a machine width.
    /// Supply lifetime bounds or an explicit representation before standalone initialization.
    pub fn from_integer_decimal(text: impl AsRef<str>) -> crate::Result<Self> {
        let text = text.as_ref();
        if !valid_token(text, false) {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "integer decimal source requires an unsuffixed decimal integer token",
            ));
        }
        Ok(Self {
            kind: crate::initialization::InitializerKind::ScalarLiteral(Scalar::token::<Integer>(
                text,
            )),
        })
    }
    /// Creates an exact integer descriptor from validated macro tokens.
    #[doc(hidden)]
    pub fn from_integer_token(token: &'static str) -> Self {
        Self {
            kind: crate::initialization::InitializerKind::ScalarLiteral(Scalar::token::<Integer>(
                token,
            )),
        }
    }
}

/// Describes a decimal real literal without selecting f32 or f64.
#[macro_export]
macro_rules! real {
    ([$($entry:tt)*]) => {
        $crate::initialization::Initializer::from_array_tokens(stringify!([$($entry)*]), true)
    };
    ($value:literal) => {{
        const _: () = assert!(
            $crate::scalar::valid_literal_token(stringify!($value), true),
            "real! requires an unsuffixed decimal literal"
        );
        $crate::initialization::Initializer::from_real_token(stringify!($value))
    }};
}

/// Describes an integer literal without selecting a signed or unsigned width.
#[macro_export]
macro_rules! integer {
    ([$($entry:tt)*]) => {
        $crate::initialization::Initializer::from_array_tokens(stringify!([$($entry)*]), false)
    };
    ($value:literal) => {{
        const _: () = assert!(
            $crate::scalar::valid_literal_token(stringify!($value), false),
            "integer! requires an unsuffixed decimal integer literal"
        );
        $crate::initialization::Initializer::from_integer_token(stringify!($value))
    }};
}

impl<Destination> crate::WriteResultTo<Destination> for Scalar {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}

impl crate::initialization::InitializerRecipe<Scalar> for crate::initialization::Initializer {
    fn define(self, axes: &[crate::domain::Axis]) -> crate::Result<Scalar> {
        if !axes.is_empty() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "a scalar initializer requires an order-zero signature",
            ));
        }
        Ok(Scalar::from_definition(
            self.into_definition(Arc::from([]))?,
        ))
    }
}

crate::execution::materializable_role!(
    Scalar,
    crate::scalar::ScalarState,
    |self| &self.definition,
    |state| Ok(state.observe()?.into_native())
);

impl Scalar {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<crate::scalar::ScalarObservation> {
        crate::execution::object::Sealed::observation_from(
            self,
            crate::execution::observe_object(self)?,
        )
    }
}
