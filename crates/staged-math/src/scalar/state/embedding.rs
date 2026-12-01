use super::ScalarState;
use crate::{
    Result,
    domain::{EmbedsInto, NumericDomain},
    preparation::DomainEmbedding,
};
impl<D: NumericDomain> ScalarState<D> {
    /// Creates a new owner; representation compatibility is checked by the embedding primitive.
    pub(crate) fn embedded_as<E: NumericDomain>(
        &self,
        representation: &'static str,
    ) -> Result<ScalarState<E>>
    where
        D: EmbedsInto<E>,
    {
        let mut output = self.metadata.clone();
        output.representation = representation;
        Ok(ScalarState::from_instance(crate::preparation::ready_unary(
            &self.instance,
            &self.metadata,
            output,
            DomainEmbedding::<D, E>::new(),
        )?))
    }
}
crate::object::ready_embedding_grammar!(ScalarState;
    scalar_addition:NumericDomain,
    scalar_subtraction:NumericDomain,
    scalar_multiplication:NumericDomain,
    scalar_division:FieldDomain,
);
