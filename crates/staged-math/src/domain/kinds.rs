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
pub trait FieldDomain: NumericDomain + EmbedsInto<Complex> {}
/// Ordered numerical domains with an unchanged-domain absolute value.
pub trait OrderedNumericDomain: NumericDomain {}

/// A canonical inclusion into another numerical domain, authorized explicitly by
/// a result codomain. This never permits a real-width change or complex projection.
/// Integer includes into Integer, Real and Complex; Real includes into Real and
/// Complex; Complex includes only into Complex. Boolean is not numerical.
pub trait EmbedsInto<Target: NumericDomain>: NumericDomain {}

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
/// Internal definition descriptor with its domain resolved by graph constraints.
#[cfg(feature = "deferred")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Inferred;
#[cfg(feature = "deferred")]
impl sealed::Sealed for Inferred {}
#[cfg(feature = "deferred")]
impl Domain for Inferred {
    const NAME: &'static str = "inferred";
}
impl NumericDomain for Integer {}
impl NumericDomain for Real {}
impl NumericDomain for Complex {}
impl FieldDomain for Real {}
impl FieldDomain for Complex {}
impl OrderedNumericDomain for Real {}
impl OrderedNumericDomain for Integer {}
impl EmbedsInto<Integer> for Integer {}
impl EmbedsInto<Real> for Integer {}
impl EmbedsInto<Complex> for Integer {}
impl EmbedsInto<Real> for Real {}
impl EmbedsInto<Complex> for Real {}
impl EmbedsInto<Complex> for Complex {}
