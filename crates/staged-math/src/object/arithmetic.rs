use crate::domain::{DomainKind, DomainSet};

/// Closed elementary meanings; admissibility is checked before numerical filling.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BinaryArithmetic {
    Addition,
    Subtraction,
    Multiplication,
    Division,
    FloorDivision,
    EuclideanDivision,
    EuclideanRemainder,
    Conjunction,
    Disjunction,
}
impl BinaryArithmetic {
    pub(crate) fn domains(self) -> DomainSet {
        match self {
            Self::Addition | Self::Subtraction | Self::Multiplication => DomainSet::NUMERIC,
            Self::Division => DomainSet::FIELD,
            Self::FloorDivision | Self::EuclideanDivision | Self::EuclideanRemainder => {
                DomainKind::Integer.admissible()
            }
            Self::Conjunction | Self::Disjunction => DomainKind::Boolean.admissible(),
        }
    }
}
/// Unary arithmetic is distinct from mapping metadata or changing representation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum UnaryArithmetic {
    Negation,
    Conjugation,
    AbsoluteValue,
    SquareRoot,
    Floor,
    Ceiling,
    Truncation,
    NearestInteger,
    LogicalNegation,
    SquaredMagnitude,
}
impl UnaryArithmetic {
    pub(crate) fn domains(self) -> DomainSet {
        match self {
            Self::Negation | Self::Conjugation => DomainSet::NUMERIC,
            Self::AbsoluteValue | Self::SquaredMagnitude => DomainSet::ORDERED,
            Self::SquareRoot => DomainSet::FIELD,
            Self::Floor | Self::Ceiling | Self::Truncation | Self::NearestInteger => {
                DomainKind::Real.admissible()
            }
            Self::LogicalNegation => DomainKind::Boolean.admissible(),
        }
    }
}

/// Pure pointwise meanings eligible for a statically checked exclusive chain.
#[cfg(all(feature = "cuda", feature = "tensor"))]
#[derive(Clone, Copy)]
pub(crate) enum ElementwiseMeaning {
    Unary(UnaryArithmetic),
    ScalarBinary(BinaryArithmetic),
}
