//! Representation selection from numerical requirements, outside numerical loops.

use serde::{Deserialize, Serialize};

/// Numerical requirements supplied before preparing an object. Real precision
/// describes the arithmetic format, not an accumulated model-error bound.
/// Integer lifetime bounds come from the object's mathematical domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RequirementsInput")]
pub struct NumericalRequirements {
    decimal_digits: u8,
}
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RequirementsInput {
    decimal_digits: u8,
}
impl Default for RequirementsInput {
    fn default() -> Self {
        Self { decimal_digits: 6 }
    }
}
impl Default for NumericalRequirements {
    fn default() -> Self {
        Self { decimal_digits: 6 }
    }
}
impl TryFrom<RequirementsInput> for NumericalRequirements {
    type Error = PrecisionError;
    fn try_from(value: RequirementsInput) -> Result<Self, Self::Error> {
        Self::new(value.decimal_digits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecisionError {
    pub requested_digits: u8,
}
impl core::fmt::Display for PrecisionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "requested {} decimal digits; supported arithmetic precision is one to fifteen digits",
            self.requested_digits
        )
    }
}
impl std::error::Error for PrecisionError {}

impl NumericalRequirements {
    pub fn new(decimal_digits: u8) -> Result<Self, PrecisionError> {
        if !(1..=15).contains(&decimal_digits) {
            return Err(PrecisionError {
                requested_digits: decimal_digits,
            });
        }
        Ok(Self { decimal_digits })
    }
    pub const fn decimal_digits(self) -> u8 {
        self.decimal_digits
    }
    /// Resolve at the object's preparation boundary; the prepared object stores
    /// its concrete implementation and exposes no representation setter.
    /// Resolves precision for finite definition values before constructing the
    /// object. Widens when f32 cannot preserve the requested significant digits,
    /// including very small subnormal values. Model-specific constraints still
    /// need validation after binding. Nonfinite inputs are rejected by the model.
    pub fn real_precision_for(self, values: impl IntoIterator<Item = f64>) -> RealPrecision {
        if self.real_precision() == RealPrecision::Double {
            return RealPrecision::Double;
        }
        let tolerance = 10.0_f64.powi(-i32::from(self.decimal_digits));
        for value in values {
            let rounded = f64::from(value as f32);
            if value.is_finite()
                && (!rounded.is_finite()
                    || (value != 0.0 && ((rounded - value) / value).abs() > tolerance))
            {
                return RealPrecision::Double;
            }
        }
        RealPrecision::Single
    }

    pub const fn real_precision(self) -> RealPrecision {
        if self.decimal_digits <= 6 {
            RealPrecision::Single
        } else {
            RealPrecision::Double
        }
    }
}

/// Minimum precision of real arithmetic. This is a local arithmetic contract,
/// not a bound on the accumulated error of a dynamical model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealPrecision {
    /// At least six reliable decimal digits (24 binary significant bits).
    Single,
    /// At least fifteen reliable decimal digits (53 binary significant bits).
    Double,
}

impl RealPrecision {
    /// Smallest supported representation providing the requested decimal digits.
    /// Requests above fifteen digits cannot be satisfied by the CPU backend.
    pub fn for_decimal_digits(digits: u8) -> Option<Self> {
        match digits {
            0..=6 => Some(Self::Single),
            7..=15 => Some(Self::Double),
            _ => None,
        }
    }
}

/// Smallest unsigned primitive that can hold an inclusive mathematical bound.
/// The bound must cover the whole run, including future state changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UnsignedWidth {
    U8,
    U16,
    U32,
    U64,
    U128,
}

impl UnsignedWidth {
    pub const fn for_maximum(maximum: u128) -> Self {
        if maximum <= u8::MAX as u128 {
            Self::U8
        } else if maximum <= u16::MAX as u128 {
            Self::U16
        } else if maximum <= u32::MAX as u128 {
            Self::U32
        } else if maximum <= u64::MAX as u128 {
            Self::U64
        } else {
            Self::U128
        }
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
            Self::U64 => 8,
            Self::U128 => 16,
        }
    }
}
