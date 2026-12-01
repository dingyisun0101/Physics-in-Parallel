use super::Scalar;
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Domain, NumericDomain},
};

/// Owned deferred scalar update; construction and dropping never perform mutation.
#[must_use = "attach this update to a computation's transition before initialization"]
#[derive(Debug)]
pub struct ScalarUpdate<D: Domain> {
    /// Destination and value identities are independent of construction borrows.
    destination: Scalar<D>,
    /// New value read according to the enclosing ordered/simultaneous plan.
    values: Scalar<D>,
}
impl<D: Domain> ScalarUpdate<D> {
    /// Borrows the destination definition without exposing a numerical owner alias.
    pub fn destination(&self) -> &Scalar<D> {
        &self.destination
    }
    /// Borrows the deferred new value; this does not perform the update.
    pub fn values(&self) -> &Scalar<D> {
        &self.values
    }
}
impl<D: NumericDomain> ResultWriter<&Scalar<D>, NewObject> {
    /// Defines addition before either operand's representation is selected.
    pub fn scalar_addition(self, right: &Scalar<D>) -> Result<Scalar<D>> {
        Ok(Scalar::from_definition(
            self.source.definition.addition(&right.definition)?,
        ))
    }
}
impl<D: NumericDomain> ResultWriter<&mut Scalar<D>, ThisObject> {
    /// Describes an owned future update rather than mutating during construction.
    pub fn scalar_addition(self, right: &Scalar<D>) -> Result<ScalarUpdate<D>> {
        let values = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&Scalar<D>, &mut Scalar<D>> {
    /// Describes writing into an existing same-domain scalar definition.
    pub fn scalar_addition(self, right: &Scalar<D>) -> Result<ScalarUpdate<D>> {
        let values = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        Ok(ScalarUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}
