use super::{Boolean, Complex, Domain, Integer, Real, kinds::Inferred};
use crate::{Error, ErrorKind, Result};

/// Closed domain facts for definition binding; never inspected in an element loop.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DomainKind {
    Unresolved,
    Integer,
    Real,
    Complex,
    Boolean,
}

impl DomainKind {
    pub(crate) fn of<D: Domain>() -> Result<Self> {
        use std::any::TypeId;
        let kind = TypeId::of::<D>();
        if kind == TypeId::of::<Integer>() {
            Ok(Self::Integer)
        } else if kind == TypeId::of::<Real>() {
            Ok(Self::Real)
        } else if kind == TypeId::of::<Complex>() {
            Ok(Self::Complex)
        } else if kind == TypeId::of::<Boolean>() {
            Ok(Self::Boolean)
        } else if kind == TypeId::of::<Inferred>() {
            Ok(Self::Unresolved)
        } else {
            Err(Error::new(
                ErrorKind::Unsupported,
                "unregistered mathematical domain",
            ))
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Unresolved => "unresolved",
            Self::Integer => "Integer",
            Self::Real => "Real",
            Self::Complex => "Complex",
            Self::Boolean => "Boolean",
        }
    }

    pub(crate) fn admissible(self) -> DomainSet {
        match self {
            Self::Unresolved => DomainSet::ALL,
            Self::Integer => DomainSet(1),
            Self::Real => DomainSet(2),
            Self::Complex => DomainSet(4),
            Self::Boolean => DomainSet(8),
        }
    }
}

/// Object-level admissibility constraints, resolved once before numerical filling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DomainSet(u8);

impl DomainSet {
    pub(crate) const ALL: Self = Self(15);
    pub(crate) const NUMERIC: Self = Self(7);
    pub(crate) const FIELD: Self = Self(6);
    pub(crate) const ORDERED: Self = Self(3);

    pub(crate) fn intersection(self, right: Self) -> Result<Self> {
        let shared = Self(self.0 & right.0);
        if shared.0 == 0 {
            Err(Error::new(
                ErrorKind::Domain,
                "incompatible mathematical domains; request an explicit domain conversion",
            ))
        } else {
            Ok(shared)
        }
    }

    /// Real is the soft default only when no fact or operation rules it out.
    pub(crate) fn resolve(self) -> DomainKind {
        [
            DomainKind::Real,
            DomainKind::Complex,
            DomainKind::Integer,
            DomainKind::Boolean,
        ]
        .into_iter()
        .find(|kind| self.0 & kind.admissible().0 != 0)
        .expect("admissible domain sets are nonempty")
    }
}
