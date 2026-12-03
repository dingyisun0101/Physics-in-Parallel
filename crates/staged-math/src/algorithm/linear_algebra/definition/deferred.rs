//! Factor components share the same private graph dependency as deferred solves.
use super::*;
use crate::tensor::{Tensor, Vector};
fn deferred_matrix(tensor: Tensor) -> Result<Matrix> {
    Matrix::from_tensor(&tensor)
}
fn deferred_vector(tensor: Tensor) -> Result<Vector> {
    Vector::from_tensor(&tensor)
}
impl<A: FactorizationAlgorithm> Factorization<A> {
    #[cfg(feature = "structures")]
    pub(in crate::algorithm) fn operator_snapshot(&self) -> Result<Matrix> {
        deferred_matrix(self.component(Piece::Original, self.source.axes().to_vec(), false)?)
    }
    fn source_axes(&self) -> &[Axis] {
        self.source.axes()
    }
    fn component(&self, piece: Piece, axes: Vec<Axis>, real_component: bool) -> Result<Tensor> {
        Ok(Tensor::from_definition(
            crate::object::InferredDefinition::primitive(
                axes.into(),
                vec![crate::preparation::CapturedObject::new(
                    self.definition.clone(),
                )],
                backend::ComponentPrimitive {
                    piece,
                    real_component,
                },
            )?,
        ))
    }
}
impl ResultWriter<&Factorization<PivotedLu>, NewObject> {
    /// Defines the lower triangular factor with its mathematical index relationships preserved.
    pub fn lower_triangular_factor(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let m = source[0].len();
        let k = source[0].len().min(source[1].len());
        deferred_matrix(self.source.component(
            Piece::Lower,
            vec![
                    Axis::with_length(m)
                        .and_then(|declared_axis| declared_axis.with_name("pivot_row"))?,
                    Axis::with_length(k)
                        .and_then(|declared_axis| declared_axis.with_name("factor_column"))?,
                ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<PivotedLu>, NewObject> {
    /// Defines the upper triangular factor with its mathematical index relationships preserved.
    pub fn upper_triangular_factor(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        let k = source[0].len().min(source[1].len());
        deferred_matrix(self.source.component(
            Piece::Upper,
            vec![
                    Axis::with_length(k)
                        .and_then(|declared_axis| declared_axis.with_name("factor_row"))?,
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("pivot_column"))?,
                ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<PivotedLu>, NewObject> {
    /// Defines the row permutation with its mathematical index relationships preserved.
    pub fn row_permutation(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let m = source[0].len();
        deferred_matrix(self.source.component(
            Piece::RowPermutation,
            vec![
                internal_axis("pivot_row", m, &source[0])?,
                source[0].clone(),
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<PivotedLu>, NewObject> {
    /// Defines the column permutation with its mathematical index relationships preserved.
    pub fn column_permutation(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        deferred_matrix(self.source.component(
            Piece::ColumnPermutation,
            vec![
                source[1].clone(),
                internal_axis("pivot_column", n, &source[1])?,
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<HouseholderQr>, NewObject> {
    /// Defines the orthogonal factor with its mathematical index relationships preserved.
    pub fn orthonormal_column_factor(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        deferred_matrix(self.source.component(
            Piece::OrthonormalColumns,
            vec![
                source[0].clone(),
                internal_axis("factor_column", k, &source[0])?,
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<HouseholderQr>, NewObject> {
    /// Defines the upper triangular factor with its mathematical index relationships preserved.
    pub fn upper_triangular_factor(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        let k = source[0].len().min(source[1].len());
        deferred_matrix(self.source.component(
            Piece::Upper,
            vec![
                    Axis::with_length(k)
                        .and_then(|declared_axis| declared_axis.with_name("factor_row"))?,
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("pivot_column"))?,
                ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<HouseholderQr>, NewObject> {
    /// Defines the column permutation with its mathematical index relationships preserved.
    pub fn column_permutation(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        deferred_matrix(self.source.component(
            Piece::ColumnPermutation,
            vec![
                source[1].clone(),
                internal_axis("pivot_column", n, &source[1])?,
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<CholeskyFactorization>, NewObject> {
    /// Defines the lower triangular factor with its mathematical index relationships preserved.
    pub fn lower_triangular_factor(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        deferred_matrix(
            self.source
                .component(Piece::Lower, source.to_vec(), false)?,
        )
    }
}
impl ResultWriter<&Factorization<SingularValueDecomposition>, NewObject> {
    /// Defines the left singular vectors with its mathematical index relationships preserved.
    pub fn left_singular_vectors(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        deferred_matrix(self.source.component(
            Piece::LeftSingular,
            vec![
                source[0].clone(),
                internal_axis("singular_column", k, &source[0])?,
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<SingularValueDecomposition>, NewObject> {
    /// Defines the right singular vectors adjoint with its mathematical index relationships preserved.
    pub fn right_singular_vectors_adjoint(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        deferred_matrix(self.source.component(
            Piece::RightSingularAdjoint,
            vec![
                internal_axis("singular_row", k, &source[1])?,
                source[1].clone(),
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<HermitianEigendecomposition>, NewObject> {
    /// Defines the eigenvectors with its mathematical index relationships preserved.
    pub fn eigenvectors(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        deferred_matrix(self.source.component(
            Piece::Eigenvectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<SchurDecomposition>, NewObject> {
    /// Defines the schur vectors with its mathematical index relationships preserved.
    pub fn schur_vectors(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        deferred_matrix(self.source.component(
            Piece::SchurVectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<SchurDecomposition>, NewObject> {
    /// Defines the schur form with its mathematical index relationships preserved.
    pub fn schur_form(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[1].len();
        deferred_matrix(self.source.component(
            Piece::SchurForm,
            vec![
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("schur_row"))?,
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("schur_column"))?,
                ],
            false,
        )?)
    }
}
impl ResultWriter<&Factorization<GeneralEigendecomposition>, NewObject> {
    /// Defines the right eigenvectors in Schur diagonal order; phase and degenerate bases are not unique.
    pub fn eigenvectors(self) -> Result<Matrix> {
        let source = self.source.source_axes();
        let n = source[0].len();
        deferred_matrix(self.source.component(
            Piece::Eigenvectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
    /// Defines complex eigenvalues in the same order as eigenvector columns.
    pub fn eigenvalues(self) -> Result<Vector> {
        let n = self.source.source_axes()[0].len();
        deferred_vector(self.source.component(
            Piece::Eigenvalues,
            vec![
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            false,
        )?)
    }
}

impl
    ResultWriter<
        &Factorization<SingularValueDecomposition>,
        crate::destination::CodomainDestination<NewObject, Real>,
    >
{
    /// Defines real singular values in the source's unchanged component precision.
    pub fn singular_values(self) -> Result<Vector> {
        let axes = self.source.source_axes();
        let length = axes[0].len().min(axes[1].len());
        deferred_vector(self.source.component(
            Piece::SingularValues,
            vec![
                    Axis::with_length(length)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            true,
        )?)
    }
}

impl
    ResultWriter<
        &Factorization<HermitianEigendecomposition>,
        crate::destination::CodomainDestination<NewObject, Real>,
    >
{
    /// Defines real eigenvalues in the source's unchanged component precision.
    pub fn eigenvalues(self) -> Result<Vector> {
        let axes = self.source.source_axes();
        let length = axes[0].len().min(axes[1].len());
        deferred_vector(self.source.component(
            Piece::Eigenvalues,
            vec![
                    Axis::with_length(length)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            true,
        )?)
    }
}
