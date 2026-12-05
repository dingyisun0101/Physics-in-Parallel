#[cfg(feature = "serde")]
mod serialization;
use super::IntegerArithmetic;
use crate::{Error, ErrorKind, Result};
use std::{any::Any, ops::RangeInclusive};

/// Inclusive requirements for an integer object's entire numerical lifetime.
/// Initial values alone are not a lifetime bound; every subsequent write must
/// preserve this requirement or fail, without changing the bound representation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        try_from = "serialization::BoundsWire",
        into = "serialization::BoundsWire"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerBounds {
    /// Exact endpoint, including integers above i128::MAX.
    minimum: Endpoint,
    /// Exact endpoint, without a floating-point intermediate.
    maximum: Endpoint,
}

/// Exact sign/magnitude metadata; negative zero is normalized away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endpoint {
    /// Magnitude of a strictly negative integer.
    Negative(u128),
    /// Magnitude of zero or a positive integer.
    Nonnegative(u128),
}

impl PartialOrd for Endpoint {
    fn partial_cmp(&self, right: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(right))
    }
}
impl Ord for Endpoint {
    fn cmp(&self, right: &Self) -> std::cmp::Ordering {
        match (self, right) {
            (Self::Negative(left), Self::Negative(right)) => right.cmp(left),
            (Self::Nonnegative(left), Self::Nonnegative(right)) => left.cmp(right),
            (Self::Negative(_), Self::Nonnegative(_)) => std::cmp::Ordering::Less,
            (Self::Nonnegative(_), Self::Negative(_)) => std::cmp::Ordering::Greater,
        }
    }
}

/// Sealed IntegerArithmetic admits exactly these primitive metadata inputs.
#[inline]
fn endpoint<R: IntegerArithmetic>(value: R) -> Endpoint {
    let value = &value as &dyn Any;
    macro_rules! signed {
        ($($kind:ty),*) => {$(if let Some(value) = value.downcast_ref::<$kind>() {
            let value = *value as i128;
            return if value < 0 { Endpoint::Negative(value.unsigned_abs()) } else { Endpoint::Nonnegative(value as u128) };
        })*};
    }
    macro_rules! unsigned {
        ($($kind:ty),*) => {$(if let Some(value) = value.downcast_ref::<$kind>() {
            return Endpoint::Nonnegative(*value as u128);
        })*};
    }
    signed!(i8, i16, i32, i64, i128, isize);
    unsigned!(u8, u16, u32, u64, u128, usize);
    unreachable!("sealed integer representation registry is exhaustive")
}

impl IntegerBounds {
    /// Exact endpoints for typed device parameters; no floating-point conversion.
    #[cfg(feature = "cuda")]
    pub(crate) fn endpoint_literals(self) -> (String, String) {
        fn literal(endpoint: Endpoint) -> String {
            match endpoint {
                Endpoint::Negative(n) => format!("-{n}"),
                Endpoint::Nonnegative(n) => n.to_string(),
            }
        }
        (literal(self.minimum), literal(self.maximum))
    }

    /// Exact nonnegative endpoint for count-summary capacity planning; no values are materialized.
    #[cfg(feature = "algorithms")]
    pub(crate) fn nonnegative_maximum(&self) -> Option<u128> {
        match self.maximum {
            Endpoint::Nonnegative(value) => Some(value),
            Endpoint::Negative(_) => None,
        }
    }
    /// Defines exact inclusive lifetime bounds; a reversed interval is an error.
    pub fn inclusive<R: IntegerArithmetic>(range: RangeInclusive<R>) -> Result<Self> {
        let bounds = Self {
            minimum: endpoint(*range.start()),
            maximum: endpoint(*range.end()),
        };
        if bounds.minimum > bounds.maximum {
            return Err(Error::new(
                ErrorKind::Domain,
                "integer lifetime bounds are reversed",
            ));
        }
        Ok(bounds)
    }

    /// Tests a native integer exactly, including u128 values above i128::MAX.
    #[inline]
    pub fn contains<R: IntegerArithmetic>(&self, value: R) -> bool {
        let value = endpoint(value);
        self.minimum <= value && value <= self.maximum
    }

    /// Reports whether this interval requires a signed integer representation.
    #[cfg(feature = "deferred")]
    pub(crate) fn includes_negative_values(&self) -> bool {
        matches!(self.minimum, Endpoint::Negative(_))
    }

    /// Encloses every partial sum, including the initial additive identity.
    #[cfg(feature = "tensor")]
    pub(crate) fn summation(self, length: usize) -> Option<Self> {
        let minimum = match self.minimum {
            Endpoint::Negative(magnitude) => {
                let magnitude = magnitude.checked_mul(length as u128)?;
                if magnitude == 0 {
                    Endpoint::Nonnegative(0)
                } else {
                    Endpoint::Negative(magnitude)
                }
            }
            _ => Endpoint::Nonnegative(0),
        };
        let maximum = match self.maximum {
            Endpoint::Nonnegative(magnitude) => {
                Endpoint::Nonnegative(magnitude.checked_mul(length as u128)?)
            }
            _ => Endpoint::Nonnegative(0),
        };
        if let Endpoint::Negative(magnitude) = minimum
            && (magnitude > (1_u128 << 127) || maximum > Endpoint::Nonnegative(i128::MAX as u128))
        {
            return None;
        }
        Some(Self { minimum, maximum })
    }

    /// Selects the smallest supported width covering this complete interval.
    /// Nonnegative intervals use unsigned storage; negative intervals use signed.
    pub fn representation_name(&self) -> &'static str {
        macro_rules! select {
            ($($kind:ty),*) => {$(if self.fits_representation(std::any::type_name::<$kind>()) { return std::any::type_name::<$kind>(); })*};
        }
        match self.minimum {
            Endpoint::Negative(_) => {
                select!(i8, i16, i32, i64, i128);
            }
            Endpoint::Nonnegative(_) => {
                select!(u8, u16, u32, u64, u128);
            }
        }
        unreachable!("native endpoint interval fits its originating representation")
    }

    /// Checks a hard representation against lifetime bounds before allocation.
    pub(crate) fn fits_representation(&self, name: &str) -> bool {
        macro_rules! check {
            ($($kind:ty),*) => {$(if name == std::any::type_name::<$kind>() {
                return endpoint(<$kind>::MIN) <= self.minimum && self.maximum <= endpoint(<$kind>::MAX);
            })*};
        }
        check!(
            i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
        );
        false
    }

    /// Encloses two proven intervals, including intermediate values of an operation.
    #[cfg(feature = "tensor")]
    pub(crate) fn enclosing(self, right: Self) -> Option<Self> {
        Self::checked(
            self.minimum.min(right.minimum),
            self.maximum.max(right.maximum),
        )
    }
    /// Exact interval propagation for checked arithmetic; inconclusive bounds stay absent.
    #[cfg(feature = "deferred")]
    pub(crate) fn binary(
        self,
        right: Self,
        operation: crate::object::BinaryArithmetic,
    ) -> Option<Self> {
        use crate::object::BinaryArithmetic as B;
        match operation {
            B::Addition => self.addition(right),
            B::Subtraction => self.addition(right.negation()?),
            B::Multiplication => {
                fn product(a: Endpoint, b: Endpoint) -> Option<Endpoint> {
                    let (an, am) = a.parts();
                    let (bn, bm) = b.parts();
                    Endpoint::from_parts(an != bn, am.checked_mul(bm)?)
                }
                let values = [
                    product(self.minimum, right.minimum)?,
                    product(self.minimum, right.maximum)?,
                    product(self.maximum, right.minimum)?,
                    product(self.maximum, right.maximum)?,
                ];
                Self::checked(*values.iter().min()?, *values.iter().max()?)
            }
            _ => None,
        }
    }
    /// Absolute value includes signed minima as nonnegative magnitudes before width selection.
    #[cfg(feature = "deferred")]
    pub(crate) fn absolute_value(self) -> Option<Self> {
        let left = self.minimum.parts().1;
        let right = self.maximum.parts().1;
        let crosses_zero =
            self.minimum <= Endpoint::Nonnegative(0) && self.maximum >= Endpoint::Nonnegative(0);
        Self::checked(
            Endpoint::Nonnegative(if crosses_zero { 0 } else { left.min(right) }),
            Endpoint::Nonnegative(left.max(right)),
        )
    }
    /// Squared magnitude has a nonnegative range, including intervals crossing zero.
    #[cfg(feature = "deferred")]
    pub(crate) fn squared_magnitude(self) -> Option<Self> {
        let absolute = self.absolute_value()?;
        Self::checked(
            Endpoint::Nonnegative(absolute.minimum.parts().1.checked_pow(2)?),
            Endpoint::Nonnegative(absolute.maximum.parts().1.checked_pow(2)?),
        )
    }
    /// Negation can change signedness and must be included before width selection.
    #[cfg(feature = "deferred")]
    pub(crate) fn negation(self) -> Option<Self> {
        fn negate(value: Endpoint) -> Option<Endpoint> {
            let (negative, magnitude) = value.parts();
            Endpoint::from_parts(!negative, magnitude)
        }
        Self::checked(negate(self.maximum)?, negate(self.minimum)?)
    }
    #[cfg(feature = "deferred")]
    fn checked(minimum: Endpoint, maximum: Endpoint) -> Option<Self> {
        if let Endpoint::Negative(magnitude) = minimum
            && (magnitude > (1_u128 << 127) || maximum > Endpoint::Nonnegative(i128::MAX as u128))
        {
            return None;
        }
        Some(Self { minimum, maximum })
    }
    /// Derives lifetime bounds for unchanged-precision addition where representable.
    #[cfg(feature = "deferred")]
    pub(crate) fn addition(self, right: Self) -> Option<Self> {
        fn sum(left: Endpoint, right: Endpoint) -> Option<Endpoint> {
            match (left, right) {
                (Endpoint::Negative(left), Endpoint::Negative(right)) => {
                    Some(Endpoint::Negative(left.checked_add(right)?))
                }
                (Endpoint::Nonnegative(left), Endpoint::Nonnegative(right)) => {
                    Some(Endpoint::Nonnegative(left.checked_add(right)?))
                }
                (Endpoint::Negative(negative), Endpoint::Nonnegative(positive))
                | (Endpoint::Nonnegative(positive), Endpoint::Negative(negative)) => {
                    Some(if negative > positive {
                        Endpoint::Negative(negative - positive)
                    } else {
                        Endpoint::Nonnegative(positive - negative)
                    })
                }
            }
        }
        let bounds = Self {
            minimum: sum(self.minimum, right.minimum)?,
            maximum: sum(self.maximum, right.maximum)?,
        };
        if let Endpoint::Negative(magnitude) = bounds.minimum
            && (magnitude > (1_u128 << 127)
                || bounds.maximum > Endpoint::Nonnegative(i128::MAX as u128))
        {
            return None;
        }
        Some(bounds)
    }
}

#[cfg(feature = "deferred")]
impl Endpoint {
    /// Sign/magnitude arithmetic never rounds integer metadata through floating point.
    fn parts(self) -> (bool, u128) {
        match self {
            Self::Negative(value) => (true, value),
            Self::Nonnegative(value) => (false, value),
        }
    }
    fn from_parts(negative: bool, magnitude: u128) -> Option<Self> {
        Some(if negative && magnitude != 0 {
            Self::Negative(magnitude)
        } else {
            Self::Nonnegative(magnitude)
        })
    }
}
