use super::super::kernel::{ArithmeticKernel, DivisionKernel, ValidatedPair, ValidatedScalar};
use crate::{
    Error, ErrorKind, Result,
    domain::{Boolean, Domain, Integer, Real},
};

/// Seals storage invariants to the representations implemented by this crate.
pub(in crate::scalar) mod sealed {
    /// Implemented only for supported concrete representations.
    pub trait Sealed {
        /// Canonical positive-zero or false background for optional sparse storage.
        #[cfg(feature = "tensor")]
        fn storage_default() -> Self;
        /// Signed floating zeros remain explicit entries.
        #[cfg(feature = "tensor")]
        fn is_storage_default(&self) -> bool;
        /// Checked reflected additive inverse for antisymmetric physical storage.
        #[cfg(feature = "tensor")]
        fn storage_inverse(self) -> crate::Result<Self>
        where
            Self: Sized;
        /// Exact native storage equality, preserving signed component zeros.
        #[cfg(feature = "tensor")]
        fn same_storage_value(self, right: Self) -> bool
        where
            Self: Sized;
        /// Allocation-free native finiteness predicate for deferred single-product checks.
        #[cfg(feature = "tensor")]
        fn storage_is_finite(self) -> bool;
    }
}

/// A fixed native storage representation and its mathematical domain.
pub trait Representation:
    sealed::Sealed + Copy + std::fmt::Debug + PartialEq + Send + Sync + 'static
{
    /// Mathematical value kind, not a machine width.
    type Domain: Domain;
    /// Checks value-level requirements such as finite real components.
    fn validate(self) -> Result<()>;
    /// Checks explicitly requested IEEE input; integer/Boolean rules are unchanged.
    fn validate_ieee(self) -> Result<()> {
        self.validate()
    }
}

/// Checked elementary arithmetic available across supported numerical widths.
pub trait ScalarArithmetic: Representation + ArithmeticKernel {
    /// Constructs the additive identity directly in this already selected representation.
    fn additive_identity() -> Self {
        Self::additive_identity_native()
    }
    /// Constructs the multiplicative identity without a cast or parser.
    fn multiplicative_identity() -> Self {
        Self::multiplicative_identity_native()
    }
    /// Checked additive inverse; unsigned nonzero values and signed minima can overflow.
    fn negation(self) -> Result<Self> {
        self.validate()?;
        Self::negation_validated(ValidatedScalar::new(self))
    }
    /// Checked conjugation, preserving real and integer values.
    fn conjugation(self) -> Result<Self> {
        self.validate()?;
        Self::conjugation_validated(ValidatedScalar::new(self))
    }
    /// Negation with explicit IEEE propagation where this representation supports it.
    fn ieee_negation(self) -> Result<Self> {
        self.negation()
    }
    /// Conjugation with explicit IEEE propagation where supported.
    fn ieee_conjugation(self) -> Result<Self> {
        self.conjugation()
    }

    /// Addition preserving the selected domain and representation.
    fn addition(self, right: Self) -> Result<Self> {
        self.validate()?;
        right.validate()?;
        Self::addition_validated(ValidatedPair::new(self, right))
    }
    /// Subtraction preserving the selected domain and representation.
    fn subtraction(self, right: Self) -> Result<Self> {
        self.validate()?;
        right.validate()?;
        Self::subtraction_validated(ValidatedPair::new(self, right))
    }
    /// Multiplication preserving the selected domain and representation.
    fn multiplication(self, right: Self) -> Result<Self> {
        self.validate()?;
        right.validate()?;
        Self::multiplication_validated(ValidatedPair::new(self, right))
    }
    /// Addition under explicit IEEE propagation, when this representation supports it.
    fn ieee_addition(self, right: Self) -> Result<Self> {
        self.addition(right)
    }
    /// Subtraction under explicit IEEE propagation.
    fn ieee_subtraction(self, right: Self) -> Result<Self> {
        self.subtraction(right)
    }
    /// Multiplication under explicit IEEE propagation.
    fn ieee_multiplication(self, right: Self) -> Result<Self> {
        self.multiplication(right)
    }
}

/// Division with an unchanged real or complex codomain.
pub trait ScalarDivision: ScalarArithmetic + DivisionKernel {
    /// Checked division; zero denominator is a domain error.
    fn division(self, right: Self) -> Result<Self> {
        self.validate()?;
        right.validate()?;
        Self::division_validated(ValidatedPair::new(self, right))
    }
    /// Division under explicit IEEE propagation for documented representations.
    fn ieee_division(self, right: Self) -> Result<Self> {
        self.division(right)
    }
}

/// Integer operations with explicitly integral mathematical results.
pub trait IntegerArithmetic: ScalarArithmetic {
    /// Integer quotient rounded toward negative infinity.
    fn floor_division(self, right: Self) -> Result<Self>;
    /// Euclidean quotient, with a nonnegative remainder.
    fn euclidean_division(self, right: Self) -> Result<Self>;
    /// Euclidean remainder, nonnegative and smaller than the divisor magnitude.
    fn euclidean_remainder(self, right: Self) -> Result<Self>;
}

/// Static sign information used without invalid unsigned negative comparisons.
trait IntegerSign {
    /// Whether this particular native value is negative.
    fn negative(self) -> bool;
}
/// Signed/unsigned implementations retain a single generic quotient definition.
macro_rules! sign {
    (signed; $($kind:ty),*) => {$(impl IntegerSign for $kind { fn negative(self) -> bool { self.is_negative() } })*};
    (unsigned; $($kind:ty),*) => {$(impl IntegerSign for $kind { fn negative(self) -> bool { false } })*};
}
sign!(signed; i8,i16,i32,i64,i128,isize);
sign!(unsigned; u8,u16,u32,u64,u128,usize);

/// Shared allocation-free successful path for checked integer arithmetic.
#[inline(always)]
fn overflow<T>(result: Option<T>, operation: &'static str) -> Result<T> {
    match result {
        Some(value) => Ok(value),
        None => Err(overflow_error(operation)),
    }
}

/// Constructs only an error on the cold branch, keeping successful native
/// arithmetic free of diagnostic allocation and error-result stack bookkeeping.
#[cold]
#[inline(never)]
fn overflow_error(operation: &'static str) -> Error {
    Error::new(ErrorKind::Overflow, operation)
}

/// Supplies identical semantics for every primitive integer representation.
macro_rules! integer {
    ($($representation:ty),* $(,)?) => {$(
        impl sealed::Sealed for $representation {
            #[cfg(feature="tensor")] fn storage_default()->Self { 0 }
            #[cfg(feature="tensor")] fn is_storage_default(&self)->bool { *self == 0 }
            #[cfg(feature="tensor")] fn storage_inverse(self)->Result<Self> { overflow((0 as Self).checked_sub(self), "antisymmetric reflection overflows the selected integer representation") }
            #[cfg(feature="tensor")] fn same_storage_value(self,right:Self)->bool {self==right}
            #[cfg(feature="tensor")] #[inline] fn storage_is_finite(self)->bool {true}
        }
        impl Representation for $representation {
            type Domain = Integer;
            fn validate(self) -> Result<()> { Ok(()) }
        }
        impl ScalarArithmetic for $representation {}
        impl ArithmeticKernel for $representation {
            fn additive_identity_native()->Self {0}
            fn multiplicative_identity_native()->Self {1}
            fn negation_validated(value:ValidatedScalar<Self>)->Result<Self> {overflow((0 as Self).checked_sub(value.value()),"integer negation overflow")}

            #[inline]
            fn addition_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                overflow(left.checked_add(right), "integer addition overflow")
            }
            #[inline]
            fn subtraction_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                overflow(left.checked_sub(right), "integer subtraction overflow")
            }
            #[inline]
            fn multiplication_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                overflow(left.checked_mul(right), "integer multiplication overflow")
            }
        }
        impl IntegerArithmetic for $representation {
            #[inline]
            fn floor_division(self, right: Self) -> Result<Self> {
                if right == 0 { return Err(Error::new(ErrorKind::Domain, "integer division by zero")); }
                let quotient = overflow(self.checked_div(right), "integer division overflow")?;
                // The successful checked quotient proves that this remainder
                // has neither a zero divisor nor an unrepresentable MIN/-1 pair.
                let remainder = self % right;
                if remainder != 0 && remainder.negative() != right.negative() {
                    overflow(quotient.checked_sub(1), "integer floor division overflow")
                } else { Ok(quotient) }
            }
            fn euclidean_division(self, right: Self) -> Result<Self> {
                if right == 0 { return Err(Error::new(ErrorKind::Domain, "integer division by zero")); }
                overflow(self.checked_div_euclid(right), "integer division overflow")
            }
            fn euclidean_remainder(self, right: Self) -> Result<Self> {
                if right == 0 { return Err(Error::new(ErrorKind::Domain, "integer remainder by zero")); }
                overflow(self.checked_rem_euclid(right), "integer remainder overflow")
            }
        }
    )*};
}
integer!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// Supplies native floating arithmetic while enforcing the finite-value contract.
macro_rules! real {
    ($($representation:ty),* $(,)?) => {$(
        impl sealed::Sealed for $representation {
            #[cfg(feature="tensor")] fn storage_default()->Self { 0.0 }
            #[cfg(feature="tensor")] fn is_storage_default(&self)->bool { self.to_bits() == 0 }
            #[cfg(feature="tensor")] fn storage_inverse(self)->Result<Self> {Ok(-self)}
            #[cfg(feature="tensor")] fn same_storage_value(self,right:Self)->bool {self.to_bits()==right.to_bits()}
            #[cfg(feature="tensor")] #[inline] fn storage_is_finite(self)->bool {
                let exponent_mask = <$representation>::INFINITY.to_bits();
                self.to_bits() & exponent_mask != exponent_mask
            }
        }
        impl Representation for $representation {
            type Domain = Real;
            fn validate_ieee(self) -> Result<()> { Ok(()) }
            #[inline]
            fn validate(self) -> Result<()> {
                if self.is_finite() { Ok(()) } else { Err(Error::new(ErrorKind::NonFinite, "real input must be finite")) }
            }
        }
        impl ScalarArithmetic for $representation {
            fn ieee_negation(self)->Result<Self> {Ok(-self)}
            fn ieee_conjugation(self)->Result<Self> {Ok(self)}
            fn ieee_addition(self, right: Self) -> Result<Self> { Ok(self + right) }
            fn ieee_subtraction(self, right: Self) -> Result<Self> { Ok(self - right) }
            fn ieee_multiplication(self, right: Self) -> Result<Self> { Ok(self * right) }
        }
        impl ArithmeticKernel for $representation {
            fn additive_identity_native()->Self {0.0}
            fn multiplicative_identity_native()->Self {1.0}
            fn negation_validated(value:ValidatedScalar<Self>)->Result<Self> {Ok(-value.value())}

            #[inline]
            fn addition_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                let result = left + right;
                if result.is_finite() { Ok(result) } else { Err(Error::new(ErrorKind::Overflow, "real addition overflow")) }
            }
            #[inline]
            fn subtraction_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                let result = left - right;
                if result.is_finite() { Ok(result) } else { Err(Error::new(ErrorKind::Overflow, "real subtraction overflow")) }
            }
            #[inline]
            fn multiplication_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                let result = left * right;
                if result.is_finite() { Ok(result) } else { Err(Error::new(ErrorKind::Overflow, "real multiplication overflow")) }
            }
        }
        impl ScalarDivision for $representation {
            fn ieee_division(self, right: Self) -> Result<Self> { Ok(self / right) }
        }
        impl DivisionKernel for $representation {
            #[inline]
            fn division_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                if right == 0.0 { return Err(Error::new(ErrorKind::Domain, "real division by zero")); }
                let result = left / right;
                if result.is_finite() { Ok(result) } else { Err(Error::new(ErrorKind::Overflow, "real division overflow")) }
            }
        }
    )*};
}
real!(f32, f64);
impl sealed::Sealed for bool {
    #[cfg(feature = "tensor")]
    fn storage_default() -> Self {
        false
    }
    #[cfg(feature = "tensor")]
    fn is_storage_default(&self) -> bool {
        !self
    }
    #[cfg(feature = "tensor")]
    fn storage_inverse(self) -> Result<Self> {
        if self {
            Err(Error::new(
                ErrorKind::Domain,
                "a nonzero Boolean has no additive inverse for antisymmetric storage",
            ))
        } else {
            Ok(false)
        }
    }
    #[cfg(feature = "tensor")]
    fn same_storage_value(self, right: Self) -> bool {
        self == right
    }
    #[cfg(feature = "tensor")]
    fn storage_is_finite(self) -> bool {
        true
    }
}
impl Representation for bool {
    type Domain = Boolean;
    fn validate(self) -> Result<()> {
        Ok(())
    }
}
