//! Immediate operations borrow resident operands inside compute-owned scopes.
use super::{
    execution_error,
    value::{ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result, object::Primitive};
use staged_compute::Instance;
/// Lowers a unary operation once and creates an independent admitted result.
pub(crate) fn unary(
    source: &Instance<ResidentValue>,
    input: &ObjectMetadata,
    mut output: ObjectMetadata,
    operation: impl Primitive,
) -> Result<Instance<ResidentValue>> {
    output.storage = operation
        .storage()
        .resolve(&[input.storage], output.axes.len())?;
    output.integer_bounds = if super::resolve::representation_domain(output.representation)?
        == crate::domain::DomainKind::Integer
    {
        operation.integer_bounds_with_storage(&[input.integer_bounds], &[input.storage])
    } else {
        None
    };
    #[cfg(feature = "tensor")]
    if output.storage.is_packed() {
        crate::object::PackedLayout::new(output.storage, &output.axes)?;
    }
    if output
        .integer_bounds
        .is_some_and(|bounds| !bounds.fits_representation(output.representation))
    {
        return Err(Error::new(
            ErrorKind::Representation,
            "unary result lifetime bounds require another representation; explicitly convert before execution",
        ));
    }
    super::validate_primitive_domains(&operation, &output, std::slice::from_ref(input))?;
    let native = operation.lower(&output, std::slice::from_ref(input))?;
    let expected = output.clone();
    source
        .derive(output, move |context, value| {
            let storage = execute_ready(
                context,
                &operation,
                &expected,
                std::slice::from_ref(input),
                &[value],
                native,
            )?;
            Ok(ResidentValue {
                metadata: expected,
                storage,
            })
        })
        .map_err(execution_error)
}
/// No operand is observed or cast; representation equality is enforced before execution.
pub(crate) fn binary(
    left: &Instance<ResidentValue>,
    left_metadata: &ObjectMetadata,
    right: &Instance<ResidentValue>,
    right_metadata: &ObjectMetadata,
    mut output: ObjectMetadata,
    operation: impl Primitive,
) -> Result<Instance<ResidentValue>> {
    if left_metadata.representation != right_metadata.representation {
        return Err(Error::new(
            ErrorKind::Representation,
            "ready operands have different representations; request an explicit conversion",
        ));
    }
    output.storage = operation.storage().resolve(
        &[left_metadata.storage, right_metadata.storage],
        output.axes.len(),
    )?;
    output.integer_bounds = if super::resolve::representation_domain(output.representation)?
        == crate::domain::DomainKind::Integer
    {
        operation.integer_bounds_with_storage(
            &[left_metadata.integer_bounds, right_metadata.integer_bounds],
            &[left_metadata.storage, right_metadata.storage],
        )
    } else {
        None
    };
    #[cfg(feature = "tensor")]
    if output.storage.is_packed() {
        crate::object::PackedLayout::new(output.storage, &output.axes)?;
    }
    if output
        .integer_bounds
        .is_some_and(|bounds| !bounds.fits_representation(output.representation))
    {
        return Err(Error::new(
            ErrorKind::Representation,
            "result lifetime bounds require a wider representation; explicitly convert the operands before execution",
        ));
    }
    let inputs = [left_metadata.clone(), right_metadata.clone()];
    super::validate_primitive_domains(&operation, &output, &inputs)?;
    let native = operation.lower(&output, &inputs)?;
    let expected = output.clone();
    left.derive_with(right, output, move |context, left, right| {
        let storage = execute_ready(
            context,
            &operation,
            &expected,
            &inputs,
            &[left, right],
            native,
        )?;
        Ok(ResidentValue {
            metadata: expected,
            storage,
        })
    })
    .map_err(execution_error)
}
/// Commits only a fully computed result; host validation failures preserve the destination.
#[cfg(feature = "cpu")]
pub(crate) fn assign(
    destination: &mut Instance<ResidentValue>,
    metadata: &ObjectMetadata,
    result: &Instance<ResidentValue>,
    result_metadata: &ObjectMetadata,
) -> Result<()> {
    crate::domain::compatible_axes(&metadata.axes, &result_metadata.axes)?;
    if metadata.representation != result_metadata.representation {
        return Err(Error::new(
            ErrorKind::Representation,
            "result representation differs from destination; no silent cast is permitted",
        ));
    }
    destination
        .edit_using(result, |context, destination, result| {
            result
                .storage
                .copy_into(context, &destination.storage, &destination.metadata)
        })
        .map_err(execution_error)
}
#[cfg(not(feature = "cpu"))]
pub(crate) fn assign(
    _: &mut Instance<ResidentValue>,
    _: &ObjectMetadata,
    _: &Instance<ResidentValue>,
    _: &ObjectMetadata,
) -> Result<()> {
    Err(Error::new(
        ErrorKind::Unsupported,
        "ready writes require the CPU backend",
    ))
}

/// Metadata and the CPU closure have already been validated. Construct a fresh
/// accelerator alternative only when its existing model can select it. Native
/// host pointwise calls avoid device preparation; resident data and other
/// numerical families retain the complete checked dispatcher.
fn execute_ready(
    context: &staged_compute::KernelContext<'_>,
    operation: &impl Primitive,
    output: &ObjectMetadata,
    input_metadata: &[ObjectMetadata],
    values: &[&ResidentValue],
    native: crate::object::PreparedPrimitive,
) -> staged_compute::Result<super::runtime::ResidentStorage> {
    #[cfg(feature = "cuda")]
    if context.gpu_payload_limit().is_some() {
        #[cfg(feature = "tensor")]
        if operation.elementwise().is_some()
            && super::cuda::host_pointwise_is_cheaper(context, output, values)?
        {
            return native(context, values);
        }
        if let Some(device) = operation
            .cuda_lower(output, input_metadata)
            .map_err(|error| {
                staged_compute::Error::caused_by(staged_compute::Phase::Execution, error)
            })?
        {
            return super::cuda_select(output, device, native)(context, values);
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (operation, output, input_metadata);
    native(context, values)
}
