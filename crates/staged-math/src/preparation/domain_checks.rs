//! One metadata validation per primitive, shared by prepared graphs and ready operations.
use super::{resolve::representation_domain, value::ObjectMetadata};
use crate::{Error, Result, domain::DomainSet, object::Primitive};

pub(crate) fn validate_primitive_domains<P: Primitive + ?Sized>(
    operation: &P,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<()> {
    fn check(
        allowed: DomainSet,
        metadata: &ObjectMetadata,
        operation: &str,
        operand: Option<usize>,
    ) -> Result<()> {
        let actual = representation_domain(metadata.representation)?;
        allowed.intersection(actual.admissible()).map_err(|error| {
            let role = operand.map_or_else(
                || "result".to_owned(),
                |position| format!("operand {}", position + 1),
            );
            Error::new(
                error.kind(),
                format!(
                    "{operation}: {role} has inadmissible mathematical domain {}",
                    actual.name()
                ),
            )
        })?;
        Ok(())
    }
    check(operation.result_domains(), output, operation.name(), None)?;
    for (position, input) in inputs.iter().enumerate() {
        check(
            operation.operand_domains(position),
            input,
            operation.name(),
            Some(position),
        )?;
    }
    Ok(())
}
