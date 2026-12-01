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
    /// Exact source literal; arithmetic definition nodes are added in Phase 2.
    pub(crate) literal: Literal<D>,
}

impl<D: Domain> Scalar<D> {
    /// Retains an already validated mathematical token descriptor.
    pub(crate) fn token(text: &str) -> Self {
        Self {
            literal: Literal {
                text: Arc::from(text),
                domain: PhantomData,
            },
        }
    }
    /// Borrows the exact literal descriptor without binding its representation.
    pub fn literal(&self) -> &Literal<D> {
        &self.literal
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
    /// Creates a descriptor from validated macro tokens, with no intermediate f64.
    #[doc(hidden)]
    pub fn from_real_token(token: &'static str) -> Self {
        Self::token(token)
    }
}
impl Scalar<Integer> {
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
