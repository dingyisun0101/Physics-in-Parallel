//! Native checked capabilities selected statically before any numerical loop.
use crate::{
    Error, ErrorKind, Result,
    scalar::{self, BooleanLogic, ComplexValue, IntegerArithmetic, Representation},
};

/// Invalid capability defaults cannot fabricate a value, including for empty data.
pub(crate) trait Arithmetic: Representation {
    /// Real entrywise kernels may validate a completed native batch. Every
    /// output is checked before publication; invalid entries are replayed with
    /// checked arithmetic to preserve the first mathematical diagnostic.
    const VALIDATE_REAL_BATCH: bool = false;
    fn real_binary_candidate<const OP: u8>(self, _: Self) -> Self {
        self
    }
    fn real_unary_candidate<const OP: u8>(self) -> Self {
        self
    }
    fn valid_real_candidate(self) -> bool {
        true
    }
    /// Operations closed over finite inputs need no output rescan.
    fn real_unary_needs_check<const OP: u8>() -> bool {
        true
    }
    /// A fixed scalar may prove all represented real inputs safe.
    fn real_scalar_needs_check<const OP: u8>(self) -> bool {
        true
    }
    /// Only a normal power of two with a represented reciprocal has the same
    /// correctly rounded division and multiplication for every finite operand.
    fn exact_real_reciprocal(self) -> Option<Self> {
        None
    }

    /// Optional fused native batch; None leaves the admitted output untouched.
    fn real_binary_batch<const OP: u8>(
        _: &[Self],
        _: &[Self],
        _: Option<Self>,
        _: &mut Vec<Self>,
        _: bool,
    ) -> Option<bool> {
        None
    }
    /// Appends products starting at the additive identity, preserving zero signs
    /// in one-term contractions. A successful batch validates only its new tail.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn real_product_batch(
        _: &[Self],
        _: &[Self],
        _: Option<Self>,
        _: &mut Vec<Self>,
    ) -> Option<bool> {
        None
    }
    /// Unary counterpart with the identical private-buffer publication contract.
    fn real_unary_batch<const OP: u8>(_: &[Self], _: &mut Vec<Self>, _: bool) -> Option<bool> {
        None
    }

    /// A conservative interval proof excludes individually underflowing squares.
    /// Final candidate validation still detects overflow of products or sums.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn normal_square_bounds(_: Self, _: Self) -> bool {
        false
    }
    /// A conservative complete-input range can prove every native square finite.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn finite_square_bounds(_: Self, _: Self) -> bool {
        false
    }
    fn subtraction(self, right: Self) -> Result<Self>;
    fn multiplication(self, right: Self) -> Result<Self>;
    fn division(self, _: Self) -> Result<Self> {
        unsupported("division requires Real or Complex")
    }
    fn floor_division(self, _: Self) -> Result<Self> {
        unsupported("floor division requires Integer")
    }
    fn euclidean_division(self, _: Self) -> Result<Self> {
        unsupported("Euclidean division requires Integer")
    }
    fn euclidean_remainder(self, _: Self) -> Result<Self> {
        unsupported("Euclidean remainder requires Integer")
    }
    fn conjunction(self, _: Self) -> Result<Self> {
        unsupported("conjunction requires Boolean")
    }
    fn disjunction(self, _: Self) -> Result<Self> {
        unsupported("disjunction requires Boolean")
    }
    fn negation(self) -> Result<Self>;
    fn conjugation(self) -> Result<Self> {
        Ok(self)
    }
    /// A finite immutable owner proves conjugation infallible. Registered complex
    /// components only negate the finite imaginary part; integer/real values are unchanged.
    #[cfg(feature = "algorithms")]
    fn conjugation_of_validated(self) -> Self {
        self
    }

    fn absolute_value(self) -> Result<Self> {
        unsupported("absolute value has a different mathematical codomain")
    }
    fn square_root(self) -> Result<Self> {
        unsupported("square root requires a field domain")
    }
    fn floor_value(self) -> Result<Self> {
        unsupported("floor requires Real")
    }
    fn ceiling_value(self) -> Result<Self> {
        unsupported("ceiling requires Real")
    }
    fn truncation(self) -> Result<Self> {
        unsupported("truncation requires Real")
    }
    fn nearest_integer(self) -> Result<Self> {
        unsupported("nearest integer requires Real")
    }
    fn logical_negation(self) -> Result<Self> {
        unsupported("logical negation requires Boolean")
    }
}
fn unsupported<T>(message: &str) -> Result<T> {
    Err(Error::new(ErrorKind::Domain, message))
}

macro_rules! numeric {($($kind:ty),*)=>{$(
    impl Arithmetic for $kind {
        fn subtraction(self,right:Self)->Result<Self>{scalar::validated_subtraction(self,right)}
        fn multiplication(self,right:Self)->Result<Self>{scalar::validated_multiplication(self,right)}
        fn floor_division(self,right:Self)->Result<Self>{IntegerArithmetic::floor_division(self,right)}
        fn euclidean_division(self,right:Self)->Result<Self>{IntegerArithmetic::euclidean_division(self,right)}
        fn euclidean_remainder(self,right:Self)->Result<Self>{IntegerArithmetic::euclidean_remainder(self,right)}
        fn negation(self)->Result<Self>{scalar::validated_negation(self)}
        fn absolute_value(self)->Result<Self>{scalar::validated_absolute_value(self)}
    }
)*};}
numeric!(i8, i16, i32, i64, i128, isize);
macro_rules! unsigned {($($kind:ty),*)=>{$(
    impl Arithmetic for $kind {
        fn subtraction(self,right:Self)->Result<Self>{scalar::validated_subtraction(self,right)}
        fn multiplication(self,right:Self)->Result<Self>{scalar::validated_multiplication(self,right)}
        fn floor_division(self,right:Self)->Result<Self>{IntegerArithmetic::floor_division(self,right)}
        fn euclidean_division(self,right:Self)->Result<Self>{IntegerArithmetic::euclidean_division(self,right)}
        fn euclidean_remainder(self,right:Self)->Result<Self>{IntegerArithmetic::euclidean_remainder(self,right)}
        fn negation(self)->Result<Self>{scalar::validated_negation(self)}
        fn absolute_value(self)->Result<Self>{scalar::validated_absolute_value(self)}
    }
)*};}
unsigned!(u8, u16, u32, u64, u128, usize);
macro_rules! real {($($kind:ty, $bits:ty => $binary:ident,$unary:ident);*)=>{$(
    impl Arithmetic for $kind {
        const VALIDATE_REAL_BATCH: bool = true;
        #[cfg(all(feature="tensor",feature="cpu"))]
        fn normal_square_bounds(minimum:Self,maximum:Self)->bool{let lower=<$kind>::MIN_POSITIVE.sqrt();(minimum==0.0&&maximum==0.0)||minimum>=lower||maximum<=-lower}

        // 2^((MAX_EXP-2)/2) squares exactly to a finite power of two. Construct
        // this conservative native threshold from its exponent, without probing
        // overflow, changing the floating environment, or using an f64 hub.
        #[cfg(all(feature="tensor",feature="cpu"))]
        fn finite_square_bounds(minimum:Self,maximum:Self)->bool {
            let power=(<$kind>::MAX_EXP-2)/2;
            let bias=<$kind>::MAX_EXP-1;
            let limit=<$kind>::from_bits(((power+bias) as $bits) << (<$kind>::MANTISSA_DIGITS-1));
            minimum.abs()<=limit && maximum.abs()<=limit
        }

        #[cfg(all(feature="tensor",feature="cpu"))]
        fn real_product_batch(left:&[Self],right:&[Self],scalar:Option<Self>,output:&mut Vec<Self>)->Option<bool>{super::cpu_bulk::$binary::<{crate::object::BinaryArithmetic::Multiplication as u8},true>(left,right,scalar,output,true)}

        #[cfg(feature="cpu")]
        fn real_binary_batch<const OP:u8>(source:&[Self],right:&[Self],scalar:Option<Self>,output:&mut Vec<Self>,check:bool)->Option<bool>{super::cpu_bulk::$binary::<OP,false>(source,right,scalar,output,check)}
        #[cfg(feature="cpu")]
        fn real_unary_batch<const OP:u8>(source:&[Self],output:&mut Vec<Self>,check:bool)->Option<bool>{super::cpu_bulk::$unary::<OP>(source,output,check)}

        #[inline]
        fn real_binary_candidate<const OP: u8>(self, right: Self)->Self {
            use crate::object::BinaryArithmetic as B;
            if OP == B::Addition as u8 { self + right }
            else if OP == B::Subtraction as u8 { self - right }
            else if OP == B::Multiplication as u8 { self * right }
            else { self / right }
        }
        #[inline]
        fn real_unary_candidate<const OP: u8>(self)->Self {
            use crate::object::UnaryArithmetic as U;
            if OP == U::Negation as u8 { -self }
            else if OP == U::AbsoluteValue as u8 { self.abs() }
            else if OP == U::SquareRoot as u8 { self.sqrt() }
            else if OP == U::Floor as u8 { self.floor() }
            else if OP == U::Ceiling as u8 { self.ceil() }
            else if OP == U::Truncation as u8 { self.trunc() }
            else if OP == U::NearestInteger as u8 { self.round_ties_even() }
            else if OP == U::SquaredMagnitude as u8 { self * self }
            else { self }
        }
        #[inline]
        fn valid_real_candidate(self)->bool {
            let exponent_mask = <$kind>::INFINITY.to_bits();
            self.to_bits() & exponent_mask != exponent_mask
        }
        #[inline]
        fn real_unary_needs_check<const OP: u8>()->bool {
            use crate::object::UnaryArithmetic as U;
            OP == U::SquareRoot as u8 || OP == U::SquaredMagnitude as u8
        }
        #[inline]
        fn real_scalar_needs_check<const OP: u8>(self)->bool {
            use crate::object::BinaryArithmetic as B;
            if OP == B::Division as u8 { self.abs() < 1.0 }
            else if OP == B::Multiplication as u8 { self.abs() > 1.0 }
            else { self != 0.0 }
        }
        #[inline]
        fn exact_real_reciprocal(self)->Option<Self> {
            let fraction_mask = (1 << (<$kind>::MANTISSA_DIGITS - 1)) - 1;
            if self.is_normal() && self.to_bits() & fraction_mask == 0 {
                let reciprocal = self.recip();
                if reciprocal.is_finite() && reciprocal != 0.0 { return Some(reciprocal); }
            }
            None
        }
        fn subtraction(self,right:Self)->Result<Self>{scalar::validated_subtraction(self,right)}
        fn multiplication(self,right:Self)->Result<Self>{scalar::validated_multiplication(self,right)}
        fn division(self,right:Self)->Result<Self>{scalar::validated_division(self,right)}
        fn negation(self)->Result<Self>{scalar::validated_negation(self)}
        fn absolute_value(self)->Result<Self>{scalar::validated_absolute_value(self)}
        fn square_root(self)->Result<Self>{scalar::validated_square_root(self)}
        fn floor_value(self)->Result<Self>{Ok(self.floor())}
        fn ceiling_value(self)->Result<Self>{Ok(self.ceil())}
        fn truncation(self)->Result<Self>{Ok(self.trunc())}
        fn nearest_integer(self)->Result<Self>{Ok(self.round_ties_even())}
    }
)*};}
real!(f32, u32 => f32_binary,f32_unary; f64, u64 => f64_binary,f64_unary);
macro_rules! complex {($($component:ty),*)=>{$(
    impl Arithmetic for ComplexValue<$component> {
        #[cfg(all(feature="tensor",feature="cpu"))]
        fn normal_square_bounds(minimum:Self,maximum:Self)->bool{<$component as Arithmetic>::normal_square_bounds(minimum.re,maximum.re)&&<$component as Arithmetic>::normal_square_bounds(minimum.im,maximum.im)}

        fn subtraction(self,right:Self)->Result<Self>{scalar::validated_subtraction(self,right)}
        fn multiplication(self,right:Self)->Result<Self>{scalar::validated_multiplication(self,right)}
        fn division(self,right:Self)->Result<Self>{scalar::validated_division(self,right)}
        fn negation(self)->Result<Self>{scalar::validated_negation(self)}
        fn conjugation(self)->Result<Self>{scalar::validated_conjugation(self)}
        #[cfg(feature="algorithms")]
        fn conjugation_of_validated(self)->Self{Self::new(self.re,-self.im)}
        fn square_root(self)->Result<Self>{scalar::validated_square_root(self)}
    }
)*};}
complex!(f32, f64);
impl Arithmetic for bool {
    fn subtraction(self, _: Self) -> Result<Self> {
        unsupported("Boolean subtraction is undefined")
    }
    fn multiplication(self, _: Self) -> Result<Self> {
        unsupported("Boolean numerical multiplication is undefined")
    }
    fn negation(self) -> Result<Self> {
        unsupported("Boolean numerical negation is undefined")
    }
    fn conjunction(self, right: Self) -> Result<Self> {
        BooleanLogic::conjunction(self, right)
    }
    fn disjunction(self, right: Self) -> Result<Self> {
        BooleanLogic::disjunction(self, right)
    }
    fn logical_negation(self) -> Result<Self> {
        Ok(!self)
    }
}
