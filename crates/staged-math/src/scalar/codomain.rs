mod embedding;
use super::{ComplexValue, ExplicitConversion, Representation, ScalarArithmetic, ScalarValue};
use crate::{
    CodomainDestination, NewObject, Result, ResultWriter,
    domain::{Complex, Domain, Real},
};
pub use embedding::ScalarEmbedding;

/// Explicit domain-changing arithmetic for a particular pair of representations.
///
/// No implementation exists for an unrelated float-width change or for Boolean
/// arithmetic. Associated output fixes a concrete representation before execution.
pub trait DomainArithmetic<Right: Representation, D: Domain>: Representation {
    /// Representation of the result in the explicitly requested domain.
    type Output: Representation<Domain = D> + ScalarArithmetic;
    /// Embeds the operands under the explicitly authorized mathematical codomain.
    fn embed(self, right: Right) -> Result<(Self::Output, Self::Output)>;
}

/// Implements a permitted domain pairing with static component conversion.
macro_rules! pairing {
    ($left:ty, $right:ty => $output:ty, $domain:ty) => {
        impl DomainArithmetic<$right, $domain> for $left {
            type Output = $output;
            fn embed(self, right: $right) -> Result<(Self::Output, Self::Output)> {
                Ok((
                    <$output>::convert_explicitly(self)?,
                    <$output>::convert_explicitly(right)?,
                ))
            }
        }
    };
}
/// Integer/real and integer/complex embeddings choose the existing real width.
macro_rules! integer_pairings {
    ($($integer:ty),*) => {$(
        pairing!($integer, f32 => f32, Real);
        pairing!(f32, $integer => f32, Real);
        pairing!($integer, f64 => f64, Real);
        pairing!(f64, $integer => f64, Real);
        pairing!($integer, ComplexValue<f32> => ComplexValue<f32>, Complex);
        pairing!(ComplexValue<f32>, $integer => ComplexValue<f32>, Complex);
        pairing!($integer, ComplexValue<f64> => ComplexValue<f64>, Complex);
        pairing!(ComplexValue<f64>, $integer => ComplexValue<f64>, Complex);
        pairing!($integer, $integer => f32, Real);
    )*};
}
integer_pairings!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
pairing!(f32,ComplexValue<f32> => ComplexValue<f32>, Complex);
pairing!(ComplexValue<f32>,f32 => ComplexValue<f32>, Complex);
pairing!(f64,ComplexValue<f64> => ComplexValue<f64>, Complex);
pairing!(ComplexValue<f64>,f64 => ComplexValue<f64>, Complex);

impl<L: Representation, D: Domain>
    ResultWriter<&ScalarValue<L>, CodomainDestination<NewObject, D>>
{
    /// Adds operands after the explicit codomain authorizes their domain embedding.
    pub fn scalar_addition<R: Representation>(
        self,
        right: &ScalarValue<R>,
    ) -> Result<ScalarValue<<L as DomainArithmetic<R, D>>::Output>>
    where
        L: DomainArithmetic<R, D>,
    {
        let _destination = self.destination.destination;
        let (left, right) = self.source.value.embed(right.value)?;
        ScalarValue::try_from_native(left.addition(right)?)
    }
    /// Subtracts operands after the explicit mathematical domain embedding.
    pub fn scalar_subtraction<R: Representation>(
        self,
        right: &ScalarValue<R>,
    ) -> Result<ScalarValue<<L as DomainArithmetic<R, D>>::Output>>
    where
        L: DomainArithmetic<R, D>,
    {
        let (left, right) = self.source.value.embed(right.value)?;
        ScalarValue::try_from_native(left.subtraction(right)?)
    }
    /// Multiplies operands after the explicit mathematical domain embedding.
    pub fn scalar_multiplication<R: Representation>(
        self,
        right: &ScalarValue<R>,
    ) -> Result<ScalarValue<<L as DomainArithmetic<R, D>>::Output>>
    where
        L: DomainArithmetic<R, D>,
    {
        let (left, right) = self.source.value.embed(right.value)?;
        ScalarValue::try_from_native(left.multiplication(right)?)
    }
    /// Divides operands in the explicitly selected real or complex codomain.
    pub fn scalar_division<R: Representation>(
        self,
        right: &ScalarValue<R>,
    ) -> Result<ScalarValue<<L as DomainArithmetic<R, D>>::Output>>
    where
        L: DomainArithmetic<R, D>,
        <L as DomainArithmetic<R, D>>::Output: super::ScalarDivision,
    {
        let (left, right) = self.source.value.embed(right.value)?;
        use super::ScalarDivision;
        ScalarValue::try_from_native(left.division(right)?)
    }
}
