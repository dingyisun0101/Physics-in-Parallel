//! Explicit algorithm working storage, distinct from the numerical owner's representation.
use super::backend::Method;
use crate::{
    Error, ErrorKind, Result, ResultWriter,
    preparation::{WorkingStorageRequirement, value::ObjectMetadata},
};

/// One-use permission for a linear-algebra operation to allocate admitted dense working arrays.
/// The original result-destination and ownership choice remain in force.
#[must_use = "select a linear-algebra operation"]
pub(in crate::algorithm) struct DenseWorkspaceWriter<Source, Destination> {
    pub(in crate::algorithm) source: Source,
    pub(in crate::algorithm) destination: Destination,
}
impl<Source, Destination> ResultWriter<Source, Destination> {
    /// Explicitly allows dense algorithm workspace for the next linear-algebra operation.
    /// This does not convert an operand, select its precision or change its storage.
    pub(in crate::algorithm) fn with_dense_workspace(
        self,
    ) -> DenseWorkspaceWriter<Source, Destination> {
        DenseWorkspaceWriter {
            source: self.source,
            destination: self.destination,
        }
    }
}
/// Shared checked estimates are used by preparation and actual CPU admission.
pub(super) fn factor<R>(
    rows: usize,
    columns: usize,
    method: Method,
    explicit: bool,
    required: bool,
) -> Result<WorkingStorageRequirement> {
    let overflow = || {
        Error::new(
            ErrorKind::Overflow,
            "factorization working-storage estimate overflow",
        )
    };
    let entries = rows.checked_mul(columns).ok_or_else(overflow)?;
    let thin = rows.min(columns);
    let bases = rows
        .checked_add(columns)
        .and_then(|n| n.checked_mul(thin))
        .ok_or_else(overflow)?;
    let retained = match method {
        Method::Lu | Method::Qr | Method::Cholesky | Method::HermitianEigen => {
            entries.checked_mul(2)
        }
        Method::Svd => entries.checked_add(bases),
        Method::Schur | Method::Eigen => entries.checked_mul(3),
    }
    .ok_or_else(overflow)?;
    Ok(WorkingStorageRequirement {
        operation: method.name(),
        storage: "dense",
        retained_bytes: retained
            .checked_mul(std::mem::size_of::<R>())
            .and_then(|n| n.checked_add(thin.checked_mul(4 * std::mem::size_of::<usize>())?))
            .ok_or_else(overflow)?,
        temporary_bytes: entries
            .checked_add(bases)
            .and_then(|n| n.checked_mul(6 * std::mem::size_of::<R>()))
            .ok_or_else(overflow)?,
        explicit_choice_required: required,
        explicit_choice_supplied: explicit,
    })
}
pub(super) fn estimate(
    source: &ObjectMetadata,
    method: Method,
    explicit: bool,
) -> Result<WorkingStorageRequirement> {
    let rows = source.axes[0].len();
    let columns = source.axes[1].len();
    let required = source.storage != crate::object::Storage::Dense;
    macro_rules! dispatch { ($($kind:ty),*) => { $(if source.representation == std::any::type_name::<$kind>() { return factor::<$kind>(rows, columns, method, explicit, required); })* }; }
    dispatch!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Err(Error::new(
        ErrorKind::Domain,
        "factorization workspace requires Real or Complex coefficients",
    ))
}
pub(super) fn require_choice(requirement: &WorkingStorageRequirement) -> Result<()> {
    if requirement.explicit_choice_required && !requirement.explicit_choice_supplied {
        return Err(Error::new(
            ErrorKind::Workspace,
            format!(
                "{} requires explicit dense working storage: {} retained bytes plus {} temporary bytes; call with_dense_workspace() on the operation writer or factorization recipe; source storage is preserved",
                requirement.operation, requirement.retained_bytes, requirement.temporary_bytes
            ),
        ));
    }
    Ok(())
}

macro_rules! factor_operation {
    ($operation:ident,$algorithm:ident) => {
        impl DenseWorkspaceWriter<&crate::tensor::Matrix, crate::NewObject> {
            /// Defines this factorization with explicit admitted dense working storage.
            pub fn $operation(
                self,
            ) -> Result<super::definition::Factorization<super::definition::$algorithm>> {
                super::definition::Factorization::new_with_workspace(self.source, true)
            }
        }
        impl DenseWorkspaceWriter<&crate::tensor::MatrixState, crate::NewObject> {
            /// Factorizes without converting the source owner or changing its fixed binding.
            pub fn $operation(
                self,
            ) -> Result<super::definition::FactorizationState<super::definition::$algorithm>> {
                super::definition::FactorizationState::from_tensor_with_workspace(
                    self.source.as_tensor(),
                    10_000,
                    true,
                )
            }
        }
        impl DenseWorkspaceWriter<crate::tensor::Matrix, crate::NewObject> {
            /// Consumes on success and recovers the source definition on failure.
            pub fn $operation(
                self,
            ) -> std::result::Result<
                super::definition::Factorization<super::definition::$algorithm>,
                Box<crate::OperationFailure<crate::tensor::Matrix>>,
            > {
                DenseWorkspaceWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$operation()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl DenseWorkspaceWriter<crate::tensor::MatrixState, crate::NewObject> {
            /// Consumes on success and recovers the original ready owner on failure.
            pub fn $operation(
                self,
            ) -> std::result::Result<
                super::definition::FactorizationState<super::definition::$algorithm>,
                Box<crate::OperationFailure<crate::tensor::MatrixState>>,
            > {
                DenseWorkspaceWriter {
                    source: &self.source,
                    destination: crate::NewObject,
                }
                .$operation()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
factor_operation!(lu_factorization, PivotedLu);
factor_operation!(qr_factorization, HouseholderQr);
factor_operation!(cholesky_factorization, CholeskyFactorization);
factor_operation!(singular_value_decomposition, SingularValueDecomposition);
factor_operation!(hermitian_eigendecomposition, HermitianEigendecomposition);
factor_operation!(schur_decomposition, SchurDecomposition);

impl
    DenseWorkspaceWriter<
        &crate::tensor::Matrix,
        crate::CodomainDestination<crate::NewObject, crate::domain::Complex>,
    >
{
    /// Describes general complex eigenpairs with explicit dense workspace and component precision.
    pub fn eigendecomposition(
        self,
    ) -> Result<super::definition::Factorization<super::definition::GeneralEigendecomposition>>
    {
        ResultWriter {
            source: self.source,
            destination: self.destination,
        }
        .eigendecomposition()?
        .with_dense_workspace()
    }
}
impl
    DenseWorkspaceWriter<
        &crate::tensor::MatrixState,
        crate::CodomainDestination<crate::NewObject, crate::domain::Complex>,
    >
{
    /// Computes general complex eigenpairs while preserving the source owner's storage.
    pub fn eigendecomposition(
        self,
    ) -> Result<super::definition::FactorizationState<super::definition::GeneralEigendecomposition>>
    {
        super::definition::general_eigen_state(self.source, true)
    }
}
