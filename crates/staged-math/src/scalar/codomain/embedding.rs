use crate::{
    CodomainDestination, NewObject, Result, ResultWriter,
    domain::{Complex, Integer, NumericDomain, Real},
    scalar::{
        ComplexValue, ExplicitConversion, ScalarArithmetic, ScalarSquareRoot, native::ScalarValue,
    },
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

impl<R: ScalarEmbedding<D>, D: NumericDomain>
    ResultWriter<&ScalarValue<R>, CodomainDestination<NewObject, D>>
{
    /// Includes a native value into the requested domain as an independent scalar.
    pub fn domain_embedding(self) -> Result<ScalarValue<R::Output>> {
        ScalarValue::try_from_native(self.source.native_value().embed_in_domain()?)
    }
    /// Computes the principal square root after the explicit domain inclusion.
    pub fn square_root(self) -> Result<ScalarValue<R::Output>>
    where
        R::Output: ScalarSquareRoot,
    {
        let value = self.domain_embedding()?;
        ResultWriter {
            source: &value,
            destination: NewObject,
        }
        .square_root()
    }
}
impl<R: ScalarEmbedding<D>, D: NumericDomain>
    ResultWriter<ScalarValue<R>, CodomainDestination<NewObject, D>>
{
    /// Consumes on success; an unrepresentable embedding returns the original value.
    pub fn domain_embedding(
        self,
    ) -> std::result::Result<ScalarValue<R::Output>, crate::OperationFailure<ScalarValue<R>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .domain_embedding()
        .map_err(|error| crate::OperationFailure::new(error, self.source))
    }
    /// Consumes on success; a failed square root returns the original value.
    pub fn square_root(
        self,
    ) -> std::result::Result<ScalarValue<R::Output>, crate::OperationFailure<ScalarValue<R>>>
    where
        R::Output: ScalarSquareRoot,
    {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .square_root()
        .map_err(|error| crate::OperationFailure::new(error, self.source))
    }
}
