use crate::{
    Result,
    domain::{Complex, Integer, NumericDomain, Real},
    scalar::{ComplexValue, ExplicitConversion, ScalarArithmetic},
};
/// Canonical native inclusion into an explicitly chosen mathematical domain.
/// Existing field component widths are preserved. An integer's newly represented
/// Real or Complex result uses f32; request a native conversion first for f64.
pub trait ScalarEmbedding<D: NumericDomain>: ScalarArithmetic {
    /// Fixed representation of the new native result.
    type Output: ScalarArithmetic<Domain = D>;
    /// Validates and includes the source without a complex projection or implicit width change.
    fn embed_in_domain(self) -> Result<Self::Output>;
}
macro_rules! inclusion {
    ($source:ty=>$target:ty,$domain:ty) => {
        impl ScalarEmbedding<$domain> for $source {
            type Output = $target;
            fn embed_in_domain(self) -> Result<Self::Output> {
                <$target>::convert_explicitly(self)
            }
        }
    };
}
macro_rules! integers {($($kind:ty),*)=>{$(
    inclusion!($kind=>$kind,Integer);
    inclusion!($kind=>f32,Real);
    inclusion!($kind=>ComplexValue<f32>,Complex);
)*};}
integers!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
inclusion!(f32=>f32,Real);
inclusion!(f64=>f64,Real);
inclusion!(f32=>ComplexValue<f32>,Complex);
inclusion!(f64=>ComplexValue<f64>,Complex);
inclusion!(ComplexValue<f32> => ComplexValue<f32>,Complex);
inclusion!(ComplexValue<f64> => ComplexValue<f64>,Complex);
