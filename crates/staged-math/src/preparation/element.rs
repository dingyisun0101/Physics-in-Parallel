use super::bounds::Interval;
use crate::{
    Error, ErrorKind, Result,
    scalar::{ComplexValue, IntegerBounds, Representation},
};

/// Static numerical capability chosen once for the complete dense loop.
pub(crate) trait Element:
    Representation + IntegerRequirement + super::arithmetic::Arithmetic
{
    /// Addition-only finite sums cannot return to finite after nonfinite overflow.
    /// Integer wrapping has no such property and requires checked partial sums.
    #[cfg(feature = "tensor")]
    const SUM_CHECK_AT_END: bool;
    /// True only when product_for_final_validation always returns a raw field
    /// product, including nonfinite results, for mandatory validation before publication.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    const SINGLE_PRODUCT_CHECK_AT_END: bool = false;
    /// Computes a single independent product whose final value must be validated.
    /// Integer implementations retain checked multiplication; field implementations
    /// may defer finiteness because no subsequent cancellation can hide overflow.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn product_for_final_validation(self, right: Self) -> Result<Self> {
        self.multiplication(right)
    }
    /// Range facts valid only for this initialization's immutable values.
    type Bounds: Copy + Send + Sync + 'static;
    /// Initialization-local range facts may seed the owner's guarded norm path.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn normal_square_facts(_: Self::Bounds) -> bool {
        false
    }
    /// Only an initialization range for the complete owner can seed this proof.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn finite_square_facts(_: Self::Bounds) -> bool {
        false
    }

    /// Tests native zero (the false background for Boolean storage) without parsing.
    fn is_zero(self) -> bool;
    /// Parses directly into the selected representation without an f64 hub.
    fn parse_literal(token: &str) -> Result<Self>;
    /// Range of a known finite value.
    fn singleton(value: Self) -> Self::Bounds;
    /// Includes another validated source entry during its existing validation pass.
    fn include(bounds: &mut Self::Bounds, value: Self);
    /// Proves native addition cannot overflow; None retains checked execution.
    fn addition_bounds(left: Self::Bounds, right: Self::Bounds) -> Option<Self::Bounds>;
    /// Checked fallback when no range proof is available.
    fn checked_addition(self, right: Self) -> Result<Self>;
    /// Raw machine addition. Integer safety requires a range proof; finite
    /// outputs must be established before publication, including deferred sum checks.
    fn native_addition(self, right: Self) -> Self;
    /// Proves every integer partial sum representable from immutable current data.
    #[cfg(feature = "tensor")]
    fn integer_summation_bounds(_: Self::Bounds, _: usize, _: Self) -> Option<Self::Bounds> {
        None
    }
    /// Conservatively proves all entries satisfy an integer lifetime requirement.
    fn within_integer_bounds(_: Self::Bounds, _: &IntegerBounds) -> bool {
        false
    }
}

/// Static domain capability; ordinary loops never inspect a runtime domain tag.
pub(crate) trait IntegerRequirement: Representation {
    /// Checks one value against an integer-only requirement.
    fn satisfies(self, bounds: &IntegerBounds) -> bool;
}
macro_rules! integer_requirement {
    ($($representation:ty),*) => {$(impl IntegerRequirement for $representation {
        #[inline]
        fn satisfies(self, bounds: &IntegerBounds) -> bool { bounds.contains(self) }
    })*};
}
integer_requirement!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
macro_rules! noninteger_requirement {
    ($($representation:ty),*) => {$(impl IntegerRequirement for $representation {
        fn satisfies(self, _: &IntegerBounds) -> bool { false }
    })*};
}
noninteger_requirement!(f32, f64, ComplexValue<f32>, ComplexValue<f64>, bool);

/// Direct parsing is part of first binding, not an implicit cast from f64.
fn parse<R: Representation + std::str::FromStr>(token: &str) -> Result<R> {
    // Integer -0 denotes zero and can inhabit unsigned storage. Real -0 retains
    // its IEEE sign; no representation-independent token is silently changed.
    let token = if std::any::TypeId::of::<R::Domain>()
        == std::any::TypeId::of::<crate::domain::Integer>()
        && token
            .strip_prefix('-')
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|digit| digit == b'0'))
    {
        "0"
    } else {
        token
    };
    let value = token.parse::<R>().map_err(|_| {
        Error::new(
            ErrorKind::Representation,
            "literal is invalid or out of range for the bound representation",
        )
    })?;
    value.validate()?;
    Ok(value)
}

/// Integer and real intervals use monotonic addition with checked endpoints.
macro_rules! ordered {
    ($defer_sum_check:expr; $($representation:ty),* $(,)?) => {$(
        impl Element for $representation {
            #[cfg(feature = "tensor")]
    const SUM_CHECK_AT_END: bool = $defer_sum_check;
            #[cfg(all(feature="tensor",feature="cpu"))]
            const SINGLE_PRODUCT_CHECK_AT_END:bool=$defer_sum_check;
            type Bounds = Interval<Self>;
            #[cfg(all(feature="tensor",feature="cpu"))]
            fn normal_square_facts(bounds:Self::Bounds)->bool{let(min,max)=bounds.endpoints();<Self as super::arithmetic::Arithmetic>::normal_square_bounds(min,max)}
            #[cfg(all(feature="tensor",feature="cpu"))]
            fn finite_square_facts(bounds:Self::Bounds)->bool{let(min,max)=bounds.endpoints();<Self as super::arithmetic::Arithmetic>::finite_square_bounds(min,max)}

            #[cfg(all(feature="tensor",feature="cpu"))]
            #[inline]
            fn product_for_final_validation(self,right:Self)->Result<Self> {
                if $defer_sum_check {Ok(self*right)} else {super::arithmetic::Arithmetic::multiplication(self,right)}
            }
            #[inline]
            fn is_zero(self)->bool { self == <Self as crate::scalar::ScalarArithmetic>::additive_identity() }
            fn parse_literal(token: &str) -> Result<Self> { parse(token) }
            fn singleton(value: Self) -> Self::Bounds { Interval::singleton(value) }
            fn include(bounds: &mut Self::Bounds, value: Self) { bounds.include(value); }
            fn addition_bounds(left: Self::Bounds, right: Self::Bounds) -> Option<Self::Bounds> { left.addition(right) }
            fn checked_addition(self, right: Self) -> Result<Self> { crate::scalar::validated_addition(self, right) }
            #[inline]
            fn native_addition(self, right: Self) -> Self { self + right }
            #[cfg(feature = "tensor")]
            fn integer_summation_bounds(bounds: Self::Bounds, length: usize, zero: Self) -> Option<Self::Bounds> {
                if $defer_sum_check { None } else { bounds.integer_summation(length, zero) }
            }
            fn within_integer_bounds(facts: Self::Bounds, bounds: &IntegerBounds) -> bool {
                let (minimum, maximum) = facts.endpoints();
                minimum.satisfies(bounds) && maximum.satisfies(bounds)
            }
        }
    )*};
}
ordered!(false; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
ordered!(true; f32,f64);

/// Complex addition is monotonic in each independent finite component.
macro_rules! complex {
    ($($component:ty),*) => {$(
        impl Element for ComplexValue<$component> {
            #[cfg(feature = "tensor")]
    const SUM_CHECK_AT_END: bool = true;
            #[cfg(all(feature="tensor",feature="cpu"))]
            const SINGLE_PRODUCT_CHECK_AT_END:bool=true;
            #[cfg(all(feature="tensor",feature="cpu"))]
            #[inline]
            fn product_for_final_validation(self,right:Self)->Result<Self> { Ok(self*right) }
            type Bounds = (Interval<$component>, Interval<$component>);
            #[cfg(all(feature="tensor",feature="cpu"))]
            fn normal_square_facts(bounds:Self::Bounds)->bool{let(re_min,re_max)=bounds.0.endpoints();let(im_min,im_max)=bounds.1.endpoints();<Self as super::arithmetic::Arithmetic>::normal_square_bounds(Self::new(re_min,im_min),Self::new(re_max,im_max))}

            #[inline]
            fn is_zero(self)->bool { self == <Self as crate::scalar::ScalarArithmetic>::additive_identity() }
            fn parse_literal(token: &str) -> Result<Self> { parse::<$component>(token).map(|real| Self::new(real, 0.0)) }
            fn singleton(value: Self) -> Self::Bounds { (Interval::singleton(value.re), Interval::singleton(value.im)) }
            fn include(bounds: &mut Self::Bounds, value: Self) { bounds.0.include(value.re); bounds.1.include(value.im); }
            fn addition_bounds(left: Self::Bounds, right: Self::Bounds) -> Option<Self::Bounds> {
                Some((left.0.addition(right.0)?, left.1.addition(right.1)?))
            }
            fn checked_addition(self, right: Self) -> Result<Self> { crate::scalar::validated_addition(self, right) }
            #[inline]
            fn native_addition(self, right: Self) -> Self { self + right }
        }
    )*};
}
complex!(f32, f64);

impl Element for bool {
    #[cfg(feature = "tensor")]
    const SUM_CHECK_AT_END: bool = false;
    type Bounds = ();
    #[inline]
    fn is_zero(self) -> bool {
        !self
    }
    fn parse_literal(token: &str) -> Result<Self> {
        match token {
            "0" => Ok(false),
            "1" => Ok(true),
            _ => Err(Error::new(
                ErrorKind::Domain,
                "Boolean initialization requires a truth value",
            )),
        }
    }
    fn singleton(_: Self) {}
    fn include(_: &mut (), _: Self) {}
    fn addition_bounds(_: (), _: ()) -> Option<()> {
        None
    }
    fn checked_addition(self, _: Self) -> Result<Self> {
        Err(Error::new(
            ErrorKind::Domain,
            "Boolean values do not admit numerical addition",
        ))
    }
    fn native_addition(self, _: Self) -> Self {
        unreachable!("Boolean addition has no range proof")
    }
}
