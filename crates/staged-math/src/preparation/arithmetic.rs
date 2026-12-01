//! Native checked capabilities selected statically before any numerical loop.
use crate::{
    Error, ErrorKind, Result,
    scalar::{self, BooleanLogic, ComplexValue, IntegerArithmetic, Representation},
};

/// Invalid capability defaults cannot fabricate a value, including for empty data.
pub(crate) trait Arithmetic: Representation {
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
        fn negation(self)->Result<Self>{scalar::validated_subtraction(0,self)}
        fn absolute_value(self)->Result<Self>{if self<0 {self.negation()} else {Ok(self)}}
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
        fn negation(self)->Result<Self>{scalar::validated_subtraction(0,self)}
        fn absolute_value(self)->Result<Self>{Ok(self)}
    }
)*};}
unsigned!(u8, u16, u32, u64, u128, usize);
macro_rules! real {($($kind:ty),*)=>{$(
    impl Arithmetic for $kind {
        fn subtraction(self,right:Self)->Result<Self>{scalar::validated_subtraction(self,right)}
        fn multiplication(self,right:Self)->Result<Self>{scalar::validated_multiplication(self,right)}
        fn division(self,right:Self)->Result<Self>{scalar::validated_division(self,right)}
        fn negation(self)->Result<Self>{Ok(-self)}
        fn absolute_value(self)->Result<Self>{Ok(self.abs())}
        fn square_root(self)->Result<Self>{if self<0.0 {return unsupported("real square root of a negative value");}Ok(self.sqrt())}
        fn floor_value(self)->Result<Self>{Ok(self.floor())}
        fn ceiling_value(self)->Result<Self>{Ok(self.ceil())}
        fn truncation(self)->Result<Self>{Ok(self.trunc())}
        fn nearest_integer(self)->Result<Self>{Ok(self.round_ties_even())}
    }
)*};}
real!(f32, f64);
macro_rules! complex {($($component:ty),*)=>{$(
    impl Arithmetic for ComplexValue<$component> {
        fn subtraction(self,right:Self)->Result<Self>{scalar::validated_subtraction(self,right)}
        fn multiplication(self,right:Self)->Result<Self>{scalar::validated_multiplication(self,right)}
        fn division(self,right:Self)->Result<Self>{scalar::validated_division(self,right)}
        fn negation(self)->Result<Self>{Ok(-self)}
        fn conjugation(self)->Result<Self>{Ok(self.conj())}
        fn square_root(self)->Result<Self>{let value=self.sqrt();value.validate().map_err(|_|Error::new(ErrorKind::Overflow,"complex square root overflow"))?;Ok(value)}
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
