use super::instruction::{Instruction, InstructionKind};
#[cfg(feature = "tensor")]
use crate::domain::Axis;
use crate::{
    Error, ErrorKind, Result,
    domain::{Boolean, Complex, Domain, Integer, Real},
};

/// Closed mathematical domain registry; never inspected inside a numerical loop.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DomainKind {
    Integer,
    Real,
    Complex,
    Boolean,
}
impl DomainKind {
    pub(super) fn of<D: Domain>() -> Result<Self> {
        use std::any::TypeId;
        if TypeId::of::<D>() == TypeId::of::<Integer>() {
            Ok(Self::Integer)
        } else if TypeId::of::<D>() == TypeId::of::<Real>() {
            Ok(Self::Real)
        } else if TypeId::of::<D>() == TypeId::of::<Complex>() {
            Ok(Self::Complex)
        } else if TypeId::of::<D>() == TypeId::of::<Boolean>() {
            Ok(Self::Boolean)
        } else {
            Err(Error::new(
                ErrorKind::Unsupported,
                "mathematical domain has no binding implementation",
            ))
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Integer => "Integer",
            Self::Real => "Real",
            Self::Complex => "Complex",
            Self::Boolean => "Boolean",
        }
    }
}
/// Chooses a soft default only after checking literal representability constraints.
pub(super) fn select_representation(
    instructions: &[Instruction],
    domain: DomainKind,
    required: Option<&'static str>,
) -> Result<&'static str> {
    for instruction in instructions {
        if let InstructionKind::Constant(token) = &instruction.kind
            && !crate::scalar::valid_literal_token(token, domain != DomainKind::Integer)
        {
            return Err(Error::new(
                ErrorKind::Domain,
                "invalid numerical literal descriptor",
            ));
        }
    }
    if domain == DomainKind::Integer {
        let bounds: Vec<_> = instructions
            .iter()
            .flat_map(|instruction| {
                [
                    instruction.integer_bounds,
                    instruction.intermediate_integer_bounds,
                ]
                .into_iter()
                .flatten()
            })
            .collect();
        if let Some(required) = required {
            if bounds
                .iter()
                .any(|bounds| !bounds.fits_representation(required))
            {
                return Err(Error::new(
                    ErrorKind::Representation,
                    "required integer representation cannot cover lifetime bounds",
                ));
            }
            return Ok(required);
        }
        if bounds.is_empty() {
            return Err(Error::new(
                ErrorKind::Representation,
                "integer binding requires lifetime bounds or an explicit representation; initial values alone do not prove lifetime bounds",
            ));
        }
        // Consider signed storage as well when one interval contains negatives.
        let signed = bounds
            .iter()
            .any(|bounds| bounds.includes_negative_values());
        let candidates: &[&str] = if signed {
            &["i8", "i16", "i32", "i64", "i128"]
        } else {
            &["u8", "u16", "u32", "u64", "u128"]
        };
        return candidates.iter().copied().find(|candidate| bounds.iter().all(|bounds| bounds.fits_representation(candidate))).ok_or_else(|| Error::new(ErrorKind::Representation, "no supported integer representation covers this connected component's lifetime bounds"));
    }
    if domain == DomainKind::Boolean {
        return Ok("bool");
    }
    let complex = domain == DomainKind::Complex;
    let single = if complex {
        std::any::type_name::<crate::scalar::ComplexValue<f32>>()
    } else {
        "f32"
    };
    let double = if complex {
        std::any::type_name::<crate::scalar::ComplexValue<f64>>()
    } else {
        "f64"
    };
    let mut needs_double = false;
    for instruction in instructions {
        if let InstructionKind::Constant(token) = &instruction.kind {
            if !crate::scalar::valid_literal_token(token, domain == DomainKind::Real || complex) {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "invalid numerical literal descriptor",
                ));
            }
            let token: String = token
                .chars()
                .filter(|character| !character.is_ascii_whitespace() && *character != '_')
                .collect();
            let nonzero = token.split(['e', 'E']).next().is_some_and(|significand| {
                significand
                    .bytes()
                    .any(|digit| matches!(digit, b'1'..=b'9'))
            });
            let fits_double = token
                .parse::<f64>()
                .is_ok_and(|value| value.is_finite() && (value != 0.0 || !nonzero));
            if !fits_double {
                return Err(Error::new(
                    ErrorKind::Representation,
                    format!(
                        "nonzero literal {token:?} overflows or underflows every supported finite representation"
                    ),
                ));
            }
            needs_double |= !token
                .parse::<f32>()
                .is_ok_and(|value| value.is_finite() && (value != 0.0 || !nonzero));
        }
    }
    if required == Some(single) && needs_double {
        return Err(Error::new(
            ErrorKind::Representation,
            "finite literal does not fit the required single-precision representation",
        ));
    }
    Ok(required.unwrap_or(if needs_double { double } else { single }))
}

/// Propagates operation meanings after all aliases have supplied their constraints.
pub(super) fn derive_integer_bounds(instructions: &mut [Instruction]) {
    for index in 0..instructions.len() {
        #[cfg(feature = "tensor")]
        if let InstructionKind::Sum(source) = instructions[index].kind {
            instructions[index].intermediate_integer_bounds =
                instructions[source].integer_bounds.and_then(|bounds| {
                    bounds.summation(if instructions[source].axes.iter().any(Axis::is_empty) {
                        0
                    } else if instructions[source].storage == crate::object::Storage::Diagonal
                        && instructions[source].axes.len() == 2
                    {
                        instructions[source].axes[0]
                            .len()
                            .min(instructions[source].axes[1].len())
                    } else {
                        instructions[source].axes.iter().map(Axis::len).product()
                    })
                });
        }
        if let InstructionKind::Primitive(operation, inputs) = &instructions[index].kind {
            let derived = operation.intermediate_integer_bounds_with_storage(
                &inputs
                    .iter()
                    .map(|source| instructions[*source].integer_bounds)
                    .collect::<Vec<_>>(),
                &inputs
                    .iter()
                    .map(|source| instructions[*source].storage)
                    .collect::<Vec<_>>(),
            );
            instructions[index].intermediate_integer_bounds = derived;
        }
        if instructions[index].integer_bounds.is_some() {
            continue;
        }
        instructions[index].integer_bounds = match instructions[index].kind {
            InstructionKind::Primitive(ref operation, ref inputs) => operation
                .integer_bounds_with_storage(
                    &inputs
                        .iter()
                        .map(|source| instructions[*source].integer_bounds)
                        .collect::<Vec<_>>(),
                    &inputs
                        .iter()
                        .map(|source| instructions[*source].storage)
                        .collect::<Vec<_>>(),
                ),
            InstructionKind::Addition(left, right) => instructions[left]
                .integer_bounds
                .zip(instructions[right].integer_bounds)
                .and_then(|(left, right)| left.addition(right)),
            #[cfg(feature = "tensor")]
            InstructionKind::View(source, _) => instructions[source].integer_bounds,
            InstructionKind::Broadcast(source) => instructions[source].integer_bounds,
            #[cfg(feature = "tensor")]
            InstructionKind::Sum(_) => instructions[index].intermediate_integer_bounds,
            _ => None,
        };
    }
}
