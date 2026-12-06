//! Private regression adapter for the checked scalar kernels.
use crate::scalar::{DomainArithmetic, Representation, ScalarArithmetic, ScalarValue};
use crate::{CodomainDestination, NewObject, Result, ResultWriter, domain::Domain};
impl<L: Representation, D: Domain>
    ResultWriter<&ScalarValue<L>, CodomainDestination<NewObject, D>>
{
    /// Adds operands after the explicit codomain authorizes their domain embedding.
    pub(crate) fn scalar_addition<R: Representation>(
        self,
        right: &ScalarValue<R>,
    ) -> Result<ScalarValue<<L as DomainArithmetic<R, D>>::Output>>
    where
        L: DomainArithmetic<R, D>,
    {
        let _destination = self.destination._destination;
        let (left, right) = self.source.value.embed(right.value)?;
        ScalarValue::try_from_native(left.addition(right)?)
    }
    /// Subtracts operands after the explicit mathematical domain embedding.
    pub(crate) fn scalar_subtraction<R: Representation>(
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
    pub(crate) fn scalar_multiplication<R: Representation>(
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
    pub(crate) fn scalar_division<R: Representation>(
        self,
        right: &ScalarValue<R>,
    ) -> Result<ScalarValue<<L as DomainArithmetic<R, D>>::Output>>
    where
        L: DomainArithmetic<R, D>,
        <L as DomainArithmetic<R, D>>::Output: crate::scalar::ScalarDivision,
    {
        let (left, right) = self.source.value.embed(right.value)?;
        use crate::scalar::ScalarDivision;
        ScalarValue::try_from_native(left.division(right)?)
    }
}
