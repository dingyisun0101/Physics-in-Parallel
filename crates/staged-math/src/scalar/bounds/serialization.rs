use super::{Endpoint, IntegerBounds};
/// Decimal strings preserve full-width endpoints through JSON Value and binary formats alike.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BoundsWire {
    minimum: String,
    maximum: String,
}
fn token(endpoint: Endpoint) -> String {
    match endpoint {
        Endpoint::Negative(magnitude) => format!("-{magnitude}"),
        Endpoint::Nonnegative(magnitude) => magnitude.to_string(),
    }
}
fn endpoint(token: &str) -> crate::Result<Endpoint> {
    let (negative, digits) = token
        .strip_prefix('-')
        .map_or((false, token), |digits| (true, digits));
    let magnitude = digits.parse::<u128>().map_err(|_| {
        crate::Error::new(
            crate::ErrorKind::Domain,
            "integer lifetime endpoint is not a supported decimal integer",
        )
    })?;
    Ok(if negative && magnitude != 0 {
        Endpoint::Negative(magnitude)
    } else {
        Endpoint::Nonnegative(magnitude)
    })
}
impl From<IntegerBounds> for BoundsWire {
    fn from(bounds: IntegerBounds) -> Self {
        Self {
            minimum: token(bounds.minimum),
            maximum: token(bounds.maximum),
        }
    }
}
impl TryFrom<BoundsWire> for IntegerBounds {
    type Error = crate::Error;
    fn try_from(wire: BoundsWire) -> crate::Result<Self> {
        let minimum = endpoint(&wire.minimum)?;
        let maximum = endpoint(&wire.maximum)?;
        if minimum > maximum {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "integer lifetime bounds are reversed",
            ));
        }
        Self::checked(minimum, maximum).ok_or_else(|| {
            crate::Error::new(
                crate::ErrorKind::Representation,
                "integer lifetime endpoints cannot inhabit one supported representation",
            )
        })
    }
}
