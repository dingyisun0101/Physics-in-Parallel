/// Prevents downstream implementations from contradicting domain invariants.
mod sealed {
    /// Closed domain marker contract.
    pub trait Sealed {}
}

/// Mathematical value kind, independent of a machine representation.
pub trait Domain: sealed::Sealed + Copy + Send + Sync + 'static {
    /// Unambiguous mathematical name used in diagnostics.
    const NAME: &'static str;
}

/// Domain admitting numerical arithmetic rather than Boolean logic.
pub trait NumericDomain: Domain {}
/// Mathematical fields supporting division without changing the domain.
pub trait FieldDomain: NumericDomain {}
/// Ordered numerical domains with an unchanged-domain absolute value.
pub trait OrderedNumericDomain: NumericDomain {}

/// Defines a zero-sized mathematical kind with no storage policy.
macro_rules! domain {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name;
        impl sealed::Sealed for $name {}
        impl Domain for $name {
            const NAME: &'static str = stringify!($name);
        }
    };
}
domain!(Integer, "The mathematical domain of integers.");
domain!(Real, "The mathematical domain of real numbers.");
domain!(Complex, "The mathematical domain of complex numbers.");
domain!(Boolean, "The mathematical domain of truth values.");
impl NumericDomain for Integer {}
impl NumericDomain for Real {}
impl NumericDomain for Complex {}
impl FieldDomain for Real {}
impl FieldDomain for Complex {}
impl OrderedNumericDomain for Real {}
impl OrderedNumericDomain for Integer {}
