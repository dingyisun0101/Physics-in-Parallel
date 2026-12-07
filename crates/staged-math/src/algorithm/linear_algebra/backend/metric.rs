//! Metric certification uses the existing factorization provider and storage-aware copy path.
use super::*;
use crate::object::{BindingRelation, PreparedPrimitive, Primitive, StorageRule};

/// An immutable metric snapshot: Hermitian and numerically nondegenerate, optionally positive definite.
#[derive(Debug)]
pub(in crate::algorithm) struct MetricValidation {
    pub(in crate::algorithm) positive: bool,
    pub(in crate::algorithm) dense_workspace: bool,
}
impl Primitive for MetricValidation {
    fn name(&self) -> &'static str {
        if self.positive {
            "positive-definite metric validation"
        } else {
            "nondegenerate Hermitian metric validation"
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn is_run_snapshot(&self) -> bool {
        true
    }
    fn working_storage(
        &self,
        _: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::WorkingStorageRequirement>> {
        if inputs
            .first()
            .is_some_and(|x| matches!(x.storage, crate::object::Storage::Diagonal))
        {
            return Ok(None);
        }
        Ok(Some(super::super::workspace::estimate(
            &inputs[0],
            if self.positive {
                Method::Cholesky
            } else {
                Method::Lu
            },
            self.dense_workspace,
        )?))
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 1
            || output.axes.len() != 2
            || output.axes[0].index_set() != output.axes[1].index_set()
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "a metric requires identical ordered row and column coordinate indices",
            ));
        }
        if let Some(workspace) = self.working_storage(output, inputs)? {
            super::super::workspace::require_choice(&workspace)?;
        }
        let copy = crate::preparation::CopyPrimitive.lower(output, inputs)?;
        macro_rules! select { ($($r:ty),*) => {$(
            if output.representation==std::any::type_name::<$r>() { return validation::<$r>(output, self.positive, copy); }
        )*}; }
        select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
        Err(Error::new(
            ErrorKind::Domain,
            "metrics require Real or Complex coefficients",
        ))
    }
}

/// Diagonal certification is linear in dimension; general certification reuses LU/Cholesky.
fn validation<R: Field>(
    output: &ObjectMetadata,
    positive: bool,
    copy: PreparedPrimitive,
) -> Result<PreparedPrimitive>
where
    R::RealField: Element + Copy,
{
    let output = output.clone();
    Ok(Box::new(move |context, inputs| {
        let n = output.axes[0].len();
        let values = inputs[0].storage.read::<R>(context)?;
        let zero = R::from_real(R::dimension(0));
        let mut diagonal = true;
        let mut scale = R::dimension(0);
        if matches!(output.storage, crate::object::Storage::Diagonal) {
            for row in 0..n {
                let value = values.get(row * n + row);
                scale = scale.max(value.modulus());
            }
        } else {
            for row in 0..n {
                for column in 0..=row {
                    let value = values.get(row * n + column);
                    if !value.storage_is_finite()
                        || value != values.get(column * n + row).conjugate()
                    {
                        return Err(failure(Error::new(
                            ErrorKind::Domain,
                            format!(
                                "metric is not finite Hermitian at ordered coordinate positions ({}, {})",
                                row + 1,
                                column + 1
                            ),
                        )));
                    }
                    if row != column && value != zero {
                        diagonal = false;
                    }
                    scale = scale.max(value.modulus());
                }
            }
        }
        if diagonal {
            let threshold = scale * R::epsilon() * R::dimension(n);
            for row in 0..n {
                let value = values.get(row * n + row);
                if !value.storage_is_finite() || value != value.conjugate() {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "a metric diagonal must be finite and real",
                    )));
                }
                if value.modulus() <= threshold {
                    return Err(failure(Error::new(
                        ErrorKind::Inexact,
                        "metric is numerically degenerate at its selected precision",
                    )));
                }
                if positive && value.real() <= R::dimension(0) {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "norm, distance and angle require a positive-definite metric; this metric is indefinite",
                    )));
                }
            }
            drop(values);
            return copy(context, inputs);
        }
        drop(values);
        let metadata = FactorMetadata {
            source: inputs[0].metadata.clone(),
            method: if positive {
                Method::Cholesky
            } else {
                Method::Lu
            },
            maximum_iterations: 10_000,
        };
        let factor = super::native::factorize_selected(context, inputs[0], &metadata, false)?;
        if !positive && factor.observe(context)?.numerical_rank != Some(n) {
            return Err(failure(Error::new(
                ErrorKind::Inexact,
                "metric is numerically degenerate under the existing pivoted-LU rank threshold",
            )));
        }
        Ok(component(context, &factor, Piece::Original, &output)?.storage)
    }))
}

/// Publishes the mathematically Hermitian congruence with one consistently rounded triangle.
/// This applies only to a derived B^H G B, never to arbitrary user-supplied coefficients.
#[derive(Debug)]
pub(in crate::algorithm) struct HermitianCongruence;
impl Primitive for HermitianCongruence {
    fn name(&self) -> &'static str {
        "Hermitian congruence rounding"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 1
            || output.axes.len() != 2
            || output.axes[0].index_set() != output.axes[1].index_set()
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "Hermitian congruence requires a square matrix on one ordered space",
            ));
        }
        macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {return congruence::<$r>(output);})*};}
        select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
        Err(Error::new(
            ErrorKind::Domain,
            "Hermitian congruence requires a Field representation",
        ))
    }
}
fn congruence<R: Field>(output: &ObjectMetadata) -> Result<PreparedPrimitive>
where
    R::RealField: Copy,
{
    let output = output.clone();
    Ok(Box::new(move |context, inputs| {
        let values = inputs[0].storage.read::<R>(context)?;
        let n = output.axes[0].len();
        let scale = (0..n * n).fold(R::dimension(0), |scale, index| {
            scale.max(values.get(index).modulus())
        });
        let tolerance = scale * R::epsilon() * R::dimension(n.max(1)) * R::dimension(16);
        for row in 0..n {
            for column in 0..=row {
                if (values.get(row * n + column) - values.get(column * n + row).conjugate())
                    .modulus()
                    > tolerance
                {
                    return Err(failure(Error::new(
                        ErrorKind::Inexact,
                        "basis transformation lost Hermitian symmetry beyond the selected precision's rounding bound",
                    )));
                }
            }
        }
        crate::preparation::produce_values::<R>(context, output.storage, &output.axes, |index| {
            let row = index / n;
            let column = index % n;
            Ok(if row == column {
                R::from_real(values.get(index).real())
            } else if row > column {
                values.get(index)
            } else {
                values.get(column * n + row).conjugate()
            })
        })
    }))
}
