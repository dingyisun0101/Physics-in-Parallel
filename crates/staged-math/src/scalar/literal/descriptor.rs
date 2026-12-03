use crate::domain::{Domain, Integer, Real};
use std::{marker::PhantomData, sync::Arc};

/// An exact numerical token descriptor retained until first representation binding.
#[derive(Clone, Debug)]
pub struct Literal<D: Domain> {
    /// Text is immutable source information, not an already-rounded float.
    text: Arc<str>,
    /// The mathematical domain does not select a machine representation.
    domain: PhantomData<D>,
}

impl<D: Domain> Literal<D> {
    /// Borrows the original numerical token without evaluating it as a float.
    pub fn token(&self) -> &str {
        &self.text
    }
}

/// Immutable mathematical scalar definition, distinct from a bound native value.
#[derive(Clone, Debug)]
pub struct Scalar<D: Domain> {
    /// Shared numerical identity; the scalar has an order-zero signature.
    pub(crate) definition: crate::object::ObjectDefinition<D>,
    /// Original token exists only for a literal, not a computed expression.
    literal: Option<Literal<D>>,
}
impl<D: Domain> Scalar<D> {
    /// Declares a scalar input without selecting precision or inventing an initial value.
    pub fn declare() -> crate::Result<Self> {
        crate::initialization::ObjectBuilder::new([]).declare()
    }
    /// Retains exact source text without selecting a machine representation.
    pub(crate) fn token(text: &str) -> Self {
        let text: Arc<str> = Arc::from(text);
        Self {
            definition: crate::object::ObjectDefinition::literal(Arc::clone(&text)),
            literal: Some(Literal {
                text,
                domain: PhantomData,
            }),
        }
    }
    /// Wraps a scalar result produced by a higher mathematical layer.
    pub(crate) fn from_definition(definition: crate::object::ObjectDefinition<D>) -> Self {
        debug_assert!(definition.axes().is_empty());
        Self {
            definition,
            literal: None,
        }
    }
    /// Describes initialization without choosing a numerical representation.
    pub fn from_initializer(
        initializer: impl crate::initialization::InitializerRecipe<Self>,
    ) -> crate::Result<Self> {
        initializer.define(&[])
    }
    /// Borrows the exact source token when this definition is a literal.
    pub fn literal_descriptor(&self) -> Option<&Literal<D>> {
        self.literal.as_ref()
    }
    /// Adds a hard first-binding requirement, never an implicit cast.
    pub fn with_representation<R: crate::scalar::Representation<Domain = D>>(
        self,
    ) -> crate::Result<Self> {
        Ok(Self {
            definition: self.definition.with_representation::<R>()?,
            literal: self.literal,
        })
    }
}
impl<D: Domain> crate::initialization::Declarable for Scalar<D> {
    fn signature(&self) -> &[crate::domain::Axis] {
        self.definition.axes()
    }
    fn declare_on_axes(axes: Vec<crate::domain::Axis>) -> crate::Result<Self> {
        if !axes.is_empty() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "a scalar declaration has no index arguments",
            ));
        }
        Ok(Self::from_definition(
            crate::object::ObjectDefinition::input(axes.into())?,
        ))
    }
}
impl Scalar<Integer> {
    /// Supplies checked lifetime requirements for minimal integer representation.
    pub fn with_integer_bounds(self, bounds: crate::scalar::IntegerBounds) -> crate::Result<Self> {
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

impl Scalar<Real> {
    /// Retains a validated decimal/scientific token from configuration without parsing through f64.
    /// Numerical representability is checked when preparation selects the first binding.
    pub fn from_decimal(text: impl AsRef<str>) -> crate::Result<Self> {
        let text = text.as_ref();
        if !valid_token(text, true) {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "real decimal source requires an unsuffixed finite decimal or scientific token",
            ));
        }
        Ok(Self::token(text))
    }
    /// Creates a descriptor from validated macro tokens, with no intermediate f64.
    #[doc(hidden)]
    pub fn from_real_token(token: &'static str) -> Self {
        Self::token(token)
    }
}
impl Scalar<Integer> {
    /// Retains an exact decimal integer from configuration without selecting a machine width.
    /// Supply lifetime bounds or an explicit representation before standalone initialization.
    pub fn from_decimal(text: impl AsRef<str>) -> crate::Result<Self> {
        let text = text.as_ref();
        if !valid_token(text, false) {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "integer decimal source requires an unsuffixed decimal integer token",
            ));
        }
        Ok(Self::token(text))
    }
    /// Creates an exact integer descriptor from validated macro tokens.
    #[doc(hidden)]
    pub fn from_integer_token(token: &'static str) -> Self {
        Self::token(token)
    }
}

/// Describes a decimal real literal without selecting f32 or f64.
#[macro_export]
macro_rules! real {
    ($value:literal) => {{
        const _: () = assert!(
            $crate::scalar::valid_literal_token(stringify!($value), true),
            "real! requires an unsuffixed decimal literal"
        );
        $crate::scalar::Scalar::<$crate::domain::Real>::from_real_token(stringify!($value))
    }};
}

/// Describes an integer literal without selecting a signed or unsigned width.
#[macro_export]
macro_rules! integer {
    ($value:literal) => {{
        const _: () = assert!(
            $crate::scalar::valid_literal_token(stringify!($value), false),
            "integer! requires an unsuffixed decimal integer literal"
        );
        $crate::scalar::Scalar::<$crate::domain::Integer>::from_integer_token(stringify!($value))
    }};
}

impl<D: crate::domain::Domain, Destination> crate::WriteResultTo<Destination> for Scalar<D> {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}

impl<D: Domain, Source: Into<crate::initialization::Initializer<D>>>
    crate::initialization::InitializerRecipe<Scalar<D>> for Source
{
    fn define(self, axes: &[crate::domain::Axis]) -> crate::Result<Scalar<D>> {
        if !axes.is_empty() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "a scalar initializer requires an order-zero signature",
            ));
        }
        Ok(Scalar::from_definition(
            self.into().into_definition(Arc::from([]))?,
        ))
    }
}
