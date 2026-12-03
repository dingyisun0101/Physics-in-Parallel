//! Optional native dense linear algebra; backend types never cross this module.
mod snapshot;
mod triangular;
use crate::preparation::{
    KernelElement as Element, kernel_failure as failure,
    runtime::ResidentStorage,
    value::{NativeSnapshot, ObjectMetadata, ResidentValue},
};
use crate::{
    Error, ErrorKind, Result,
    scalar::{ComplexValue, Representation},
};
use nalgebra::{
    ComplexField, DMatrix, Dyn, RealField,
    linalg::{Cholesky, ColPivQR, FullPivLU, SVD, Schur, SymmetricEigen},
};
pub(super) use snapshot::{ComponentPrimitive, FactorSolvePrimitive, FactorizePrimitive};
use staged_compute::{HostAllocation, KernelContext, Value};
use std::sync::Arc;
pub(super) use triangular::TriangularSolve;
/// One algorithm selected at definition construction, independently of scalar width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Method {
    Lu,
    Qr,
    Cholesky,
    Svd,
    HermitianEigen,
    Schur,
    Eigen,
}
impl Method {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Lu => "full-pivot LU",
            Self::Qr => "column-pivot Householder QR",
            Self::Cholesky => "Cholesky",
            Self::Svd => "singular value decomposition",
            Self::HermitianEigen => "Hermitian eigendecomposition",
            Self::Schur => "Schur decomposition",
            Self::Eigen => "general complex eigendecomposition",
        }
    }
}
/// Shape, source representation and algorithm are immutable factor bindings.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FactorMetadata {
    pub(crate) source: ObjectMetadata,
    pub(crate) method: Method,
    pub(crate) maximum_iterations: usize,
}
/// Backend-independent discrete diagnostics; no automatic numeric conversion is involved.
#[derive(Clone, Debug)]
pub struct FactorSummary {
    /// Algorithm actually used on the CPU.
    pub algorithm: &'static str,
    /// Source row count.
    pub rows: usize,
    /// Source column count.
    pub columns: usize,
    /// Pivot/singular-value rank estimate; None when this algorithm does not estimate rank.
    pub numerical_rank: Option<usize>,
    /// Native real or complex representation retained by the factors.
    pub representation: &'static str,
}
/// Independently owned reusable factors charged to compute's resource lifetime.
#[derive(Clone)]
pub(crate) struct FactorValue {
    pub(crate) metadata: FactorMetadata,
    payload: Arc<dyn FactorPayload>,
}
impl crate::preparation::RunSnapshot for FactorValue {
    fn source_snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.source_snapshot(context)
    }
}
impl Value for FactorValue {
    type Metadata = FactorMetadata;
    type Snapshot = FactorSummary;
    fn metadata(&self) -> Self::Metadata {
        self.metadata.clone()
    }
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
    fn observe(&self, context: &KernelContext<'_>) -> staged_compute::Result<FactorSummary> {
        self.payload.summary(context, &self.metadata)
    }
}
/// The callback dispatch is per factor operation, never per numerical element.
trait FactorPayload: Send + Sync {
    fn source_snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot>;
    fn summary(
        &self,
        context: &KernelContext<'_>,
        metadata: &FactorMetadata,
    ) -> staged_compute::Result<FactorSummary>;
    fn matrix(
        &self,
        context: &KernelContext<'_>,
        piece: Piece,
        metadata: &ObjectMetadata,
    ) -> staged_compute::Result<ResidentStorage>;
    fn solve(
        &self,
        context: &KernelContext<'_>,
        rhs: &ResidentValue,
        output: &ObjectMetadata,
        least_squares: bool,
    ) -> staged_compute::Result<ResidentStorage>;
}
/// Factor components have mathematical names in the public layer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Piece {
    #[cfg(feature = "structures")]
    Original,
    Lower,
    Upper,
    OrthonormalColumns,
    RowPermutation,
    ColumnPermutation,
    LeftSingular,
    RightSingularAdjoint,
    SingularValues,
    Eigenvectors,
    Eigenvalues,
    SchurVectors,
    SchurForm,
}
/// Internal four-representation field contract, selected once before factorization.
trait Field: Element + ComplexField + Copy {
    fn epsilon() -> Self::RealField;
    fn dimension(value: usize) -> Self::RealField;
}
macro_rules! fields{($($real:ty),*)=>{$(
    impl Field for $real{fn epsilon()->$real{<$real>::EPSILON}fn dimension(value:usize)->$real{value as $real}}
    impl Field for ComplexValue<$real>{fn epsilon()->$real{<$real>::EPSILON}fn dimension(value:usize)->$real{value as $real}}
)*};}
fields!(f32, f64);
/// Typed backend values and the source needed for independent solve residuals.
enum Factor<R: Field> {
    Empty(Method),
    Lu(FullPivLU<R, Dyn, Dyn>),
    Qr(ColPivQR<R, Dyn, Dyn>),
    Cholesky(Cholesky<R, Dyn>),
    Svd(SVD<R, Dyn, Dyn>),
    HermitianEigen(SymmetricEigen<R, Dyn>),
    Eigen {
        vectors: DMatrix<R>,
        values: DMatrix<R>,
    },
    Schur {
        vectors: DMatrix<R>,
        form: DMatrix<R>,
    },
}
struct Data<R: Field> {
    original: DMatrix<R>,
    factor: Factor<R>,
    rank: Option<usize>,
    threshold: R::RealField,
}
struct NativeFactor<R: Field> {
    owner: HostAllocation<Data<R>>,
}
/// Matrix values are copied directly from logical storage into column-major backend order.
fn matrix<R: Field>(
    context: &KernelContext<'_>,
    value: &ResidentValue,
) -> staged_compute::Result<DMatrix<R>> {
    if value.metadata.storage != crate::object::Storage::Dense {
        return Err(failure(Error::new(
            ErrorKind::Unsupported,
            "dense linear algebra requires an explicit independent copy into dense storage",
        )));
    }
    let rows = value.metadata.axes[0].len();
    let columns = value
        .metadata
        .axes
        .get(1)
        .map_or(1, crate::domain::Axis::len);
    let source = value.storage.read::<R>(context)?;
    if source.len() == 0 {
        return Ok(DMatrix::from_vec(rows, columns, Vec::new()));
    }
    if let Some(source) = source.contiguous() {
        return Ok(DMatrix::from_row_slice(rows, columns, source));
    }
    Ok(DMatrix::from_fn(rows, columns, |row, column| {
        source.get(row * columns + column)
    }))
}
/// Scaled sum of squares keeps residual checks meaningful near native underflow.
fn scaled_norm<R: Field>(values: impl Iterator<Item = R>) -> Result<R::RealField> {
    let zero = R::dimension(0);
    let one = R::dimension(1);
    let mut scale = zero.clone();
    let mut squares = one.clone();
    for value in values {
        let magnitude = value.modulus();
        if !magnitude.is_finite() {
            return Err(Error::new(
                ErrorKind::Inexact,
                "matrix magnitude is not representable for the residual check",
            ));
        }
        if magnitude != zero {
            if magnitude > scale {
                let ratio = scale / magnitude.clone();
                squares = one.clone() + squares * ratio.clone() * ratio;
                scale = magnitude;
            } else {
                let ratio = magnitude / scale.clone();
                squares += ratio.clone() * ratio;
            }
        }
    }
    let norm = if scale == zero {
        zero
    } else {
        scale * squares.sqrt()
    };
    if !norm.is_finite() {
        return Err(Error::new(
            ErrorKind::Inexact,
            "matrix norm is not representable for the residual check",
        ));
    }
    Ok(norm)
}
fn finite<R: Field>(matrix: &DMatrix<R>, operation: &str) -> Result<()> {
    for value in matrix.as_slice() {
        Representation::validate(*value).map_err(|_| {
            Error::new(
                ErrorKind::NonFinite,
                format!("{operation} produced a nonfinite value"),
            )
        })?;
    }
    Ok(())
}
fn is_hermitian<R: Field>(matrix: &DMatrix<R>) -> bool {
    matrix.is_square()
        && (0..matrix.nrows()).all(|row| {
            (0..=row).all(|column| matrix[(row, column)] == matrix[(column, row)].conjugate())
        })
}
fn decompose<R: Field>(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &FactorMetadata,
) -> staged_compute::Result<FactorValue>
where
    R::RealField: Element + Copy,
{
    let rows = metadata.source.axes[0].len();
    let columns = metadata.source.axes[1].len();
    let dimension = rows.max(columns);
    let iterations = metadata.maximum_iterations;
    // Conservative reservation includes retained factors, source, vector bases and backend workspaces.
    let entries = rows.checked_mul(columns).ok_or_else(|| {
        failure(Error::new(
            ErrorKind::Overflow,
            "factorization matrix size overflow",
        ))
    })?;
    let thin = rows.min(columns);
    let basis_entries = rows
        .checked_add(columns)
        .and_then(|n| n.checked_mul(thin))
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "factor basis size overflow",
            ))
        })?;
    let retained_entries = match metadata.method {
        Method::Lu | Method::Qr | Method::Cholesky => entries.checked_mul(2),
        Method::Svd => entries.checked_add(basis_entries),
        Method::HermitianEigen => entries.checked_mul(2),
        Method::Schur | Method::Eigen => entries.checked_mul(3),
    }
    .ok_or_else(|| {
        failure(Error::new(
            ErrorKind::Overflow,
            "retained factor size overflow",
        ))
    })?;
    let bytes = retained_entries
        .checked_mul(std::mem::size_of::<R>())
        .and_then(|n| n.checked_add(thin.checked_mul(4 * std::mem::size_of::<usize>())?))
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "retained factor byte size overflow",
            ))
        })?;
    let workspace = entries
        .checked_add(basis_entries)
        .and_then(|n| n.checked_mul(6 * std::mem::size_of::<R>()))
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "factorization workspace size overflow",
            ))
        })?;
    let method = metadata.method;
    let owner = crate::preparation::host_allocation(context, bytes, || {
        let _workspace = crate::preparation::host_allocation(context, workspace, || Ok(()))?;
        let original = matrix::<R>(context, source)?;
        finite(&original, "factor input").map_err(failure)?;
        if matches!(method, Method::Cholesky | Method::HermitianEigen) && !is_hermitian(&original) {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "Cholesky and Hermitian eigendecomposition require exactly Hermitian input",
            )));
        }
        let epsilon = R::epsilon();
        let relative = epsilon * R::dimension(dimension);
        let (factor, rank, threshold) = if rows == 0 || columns == 0 {
            (Factor::Empty(method), 0, R::dimension(0))
        } else {
            match method {
                Method::Lu => {
                    let factor = FullPivLU::new(original.clone());
                    let u = factor.u();
                    finite(&u, "LU factorization").map_err(failure)?;
                    finite(&factor.l(), "LU factorization").map_err(failure)?;
                    let largest = u
                        .diagonal()
                        .iter()
                        .fold(R::dimension(0), |a, b| a.max(b.modulus()));
                    let threshold = largest * relative;
                    let rank = u
                        .diagonal()
                        .iter()
                        .filter(|value| value.modulus() > threshold)
                        .count();
                    (Factor::Lu(factor), rank, threshold)
                }
                Method::Qr => {
                    let factor = ColPivQR::new(original.clone());
                    let upper = factor.r();
                    finite(&upper, "QR factorization").map_err(failure)?;
                    finite(&factor.q(), "QR factorization").map_err(failure)?;
                    let largest = upper
                        .diagonal()
                        .iter()
                        .fold(R::dimension(0), |a, b| a.max(b.modulus()));
                    let threshold = largest * relative;
                    let rank = upper
                        .diagonal()
                        .iter()
                        .filter(|value| value.modulus() > threshold)
                        .count();
                    (Factor::Qr(factor), rank, threshold)
                }
                Method::Cholesky => {
                    let factor = Cholesky::new(original.clone()).ok_or_else(|| {
                        failure(Error::new(
                            ErrorKind::Domain,
                            "matrix is not positive definite in the selected precision",
                        ))
                    })?;
                    finite(&factor.l(), "Cholesky factorization").map_err(failure)?;
                    (Factor::Cholesky(factor), rows, R::dimension(0))
                }
                Method::Svd => {
                    let factor = SVD::try_new(original.clone(), true, true, epsilon, iterations)
                        .ok_or_else(|| {
                            failure(Error::new(
                                ErrorKind::Inexact,
                                "SVD did not converge within the iteration limit",
                            ))
                        })?;
                    for value in factor.singular_values.iter() {
                        Representation::validate(*value).map_err(failure)?;
                    }
                    finite(factor.u.as_ref().expect("requested left vectors"), "SVD")
                        .map_err(failure)?;
                    finite(factor.v_t.as_ref().expect("requested right vectors"), "SVD")
                        .map_err(failure)?;
                    let threshold = factor.singular_values[0] * relative;
                    let rank = factor.rank(threshold);
                    (Factor::Svd(factor), rank, threshold)
                }
                Method::HermitianEigen => {
                    let factor = SymmetricEigen::try_new(original.clone(), epsilon, iterations)
                    .ok_or_else(|| {
                        failure(Error::new(
                            ErrorKind::Inexact,
                            "Hermitian eigenproblem did not converge within the iteration limit",
                        ))
                    })?;
                    finite(&factor.eigenvectors, "Hermitian eigenproblem").map_err(failure)?;
                    for value in factor.eigenvalues.iter() {
                        Representation::validate(*value).map_err(failure)?;
                    }
                    let largest = factor
                        .eigenvalues
                        .iter()
                        .fold(R::dimension(0), |largest, value| {
                            largest.max(value.modulus())
                        });
                    let threshold = largest * relative;
                    let rank = factor
                        .eigenvalues
                        .iter()
                        .filter(|value| value.modulus() > threshold)
                        .count();
                    (Factor::HermitianEigen(factor), rank, threshold)
                }
                Method::Schur => {
                    let factor =
                        Schur::try_new(original.clone(), epsilon, iterations).ok_or_else(|| {
                            failure(Error::new(
                                ErrorKind::Inexact,
                                "Schur decomposition did not converge within the iteration limit",
                            ))
                        })?;
                    let (vectors, form) = factor.unpack();
                    finite(&vectors, "Schur vectors").map_err(failure)?;
                    finite(&form, "Schur form").map_err(failure)?;
                    (Factor::Schur { vectors, form }, rows, R::dimension(0))
                }
                Method::Eigen => {
                    let schur =
                        Schur::try_new(original.clone(), epsilon, iterations).ok_or_else(|| {
                            failure(Error::new(
                                ErrorKind::Inexact,
                                "general eigenproblem did not converge within the iteration limit",
                            ))
                        })?;
                    let (q, t) = schur.unpack();
                    let n = t.nrows();
                    let mut vectors = DMatrix::zeros(n, n);
                    let mut values = DMatrix::zeros(n, 1);
                    for column in 0..n {
                        let eigenvalue = t[(column, column)];
                        values[(column, 0)] = eigenvalue;
                        let mut y = nalgebra::DVector::<R>::zeros(n);
                        y[column] = R::from_real(R::dimension(1));
                        for row in (0..column).rev() {
                            let mut sum = R::from_real(R::dimension(0));
                            for k in row + 1..=column {
                                sum += t[(row, k)] * y[k];
                            }
                            let divisor = t[(row, row)] - eigenvalue;
                            if divisor == R::from_real(R::dimension(0)) {
                                if sum != R::from_real(R::dimension(0)) {
                                    return Err(failure(Error::new(
                                        ErrorKind::Domain,
                                        "defective or unresolved repeated eigenspace; a complete eigenvector basis is unavailable, use Schur decomposition",
                                    )));
                                }
                            } else {
                                y[row] = -sum / divisor;
                            }
                            if !y[row].is_finite() {
                                return Err(failure(Error::new(
                                    ErrorKind::Inexact,
                                    "eigenvector back substitution overflowed; use Schur decomposition",
                                )));
                            }
                        }
                        let largest = y.iter().fold(R::dimension(0), |a, b| a.max(b.modulus()));
                        if largest == R::dimension(0) {
                            return Err(failure(Error::new(
                                ErrorKind::Inexact,
                                "eigenvector has zero norm",
                            )));
                        }
                        y /= R::from_real(largest);
                        let norm = scaled_norm(y.iter().copied()).map_err(failure)?;
                        y /= R::from_real(norm);
                        let vector = &q * y;
                        vectors.set_column(column, &vector);
                    }
                    finite(&vectors, "general eigenvectors").map_err(failure)?;
                    finite(&values, "general eigenvalues").map_err(failure)?;
                    let residual =
                        &original * &vectors - &vectors * DMatrix::from_diagonal(&values.column(0));
                    let scale = scaled_norm(original.iter().copied()).map_err(failure)?
                        * scaled_norm(vectors.iter().copied()).map_err(failure)?;
                    let residual_norm = scaled_norm(residual.iter().copied()).map_err(failure)?;
                    let tolerance = relative * R::dimension(64);
                    if !scale.is_finite()
                        || !residual_norm.is_finite()
                        || residual_norm > scale * tolerance
                    {
                        return Err(failure(Error::new(
                            ErrorKind::Inexact,
                            "general eigenpairs failed the scaled residual check",
                        )));
                    }
                    (Factor::Eigen { vectors, values }, rows, R::dimension(0))
                }
            }
        };
        Ok(Data {
            original,
            factor,
            rank: if matches!(method, Method::Schur | Method::Eigen) {
                None
            } else {
                Some(rank)
            },
            threshold,
        })
    })?;
    Ok(FactorValue {
        metadata: metadata.clone(),
        payload: Arc::new(NativeFactor::<R> { owner }),
    })
}
/// Runtime dispatch remains outside factorization and solve loops.
pub(crate) fn factorize(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &FactorMetadata,
) -> staged_compute::Result<FactorValue> {
    macro_rules! select{($($r:ty),*)=>{$(if source.metadata.representation==std::any::type_name::<$r>(){return decompose::<$r>(context,source,metadata);})*};}
    select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
    Err(failure(Error::new(
        ErrorKind::Domain,
        "linear algebra requires Real or Complex",
    )))
}
fn publish<R: Field>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    matrix: DMatrix<R>,
) -> staged_compute::Result<ResidentStorage> {
    finite(&matrix, "linear algebra result").map_err(failure)?;
    ResidentStorage::native::<R>(context, &output.axes, |values| {
        for row in 0..matrix.nrows() {
            for column in 0..matrix.ncols() {
                values.push(matrix[(row, column)]);
            }
        }
        Ok(())
    })
}
impl<R: Field> FactorPayload for NativeFactor<R>
where
    R::RealField: Element + Copy,
{
    fn source_snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        let data = context.host(&self.owner)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(data.original.len())
            .map_err(|error| {
                staged_compute::Error::caused_by(staged_compute::Phase::Observation, error)
            })?;
        for row in 0..data.original.nrows() {
            for column in 0..data.original.ncols() {
                values.push(data.original[(row, column)]);
            }
        }
        Ok(NativeSnapshot::new(values))
    }
    fn summary(
        &self,
        context: &KernelContext<'_>,
        metadata: &FactorMetadata,
    ) -> staged_compute::Result<FactorSummary> {
        let data = context.host(&self.owner)?;
        Ok(FactorSummary {
            algorithm: metadata.method.name(),
            rows: data.original.nrows(),
            columns: data.original.ncols(),
            numerical_rank: data.rank,
            representation: metadata.source.representation,
        })
    }
    fn matrix(
        &self,
        context: &KernelContext<'_>,
        piece: Piece,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<ResidentStorage> {
        let data = context.host(&self.owner)?;
        let entries = crate::domain::validate_axes(&output.axes).map_err(failure)?;
        let bytes = entries
            .checked_mul(std::mem::size_of::<R>())
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "factor component workspace overflow",
                ))
            })?;
        let _workspace = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
        #[cfg(feature = "structures")]
        if matches!(piece, Piece::Original) {
            return publish(context, output, data.original.clone());
        }
        if let Factor::Empty(method) = data.factor {
            if matches!(piece, Piece::SingularValues)
                || matches!(
                    (method, piece),
                    (Method::HermitianEigen, Piece::Eigenvalues)
                )
            {
                return ResidentStorage::native::<R::RealField>(context, &output.axes, |_| Ok(()));
            }
            return empty_component::<R>(
                context,
                output,
                matches!(piece, Piece::RowPermutation | Piece::ColumnPermutation),
            );
        }
        let result = match (&data.factor, piece) {
            (Factor::Lu(factor), Piece::Lower) => factor.l(),
            (Factor::Lu(factor), Piece::Upper) => factor.u(),
            (Factor::Lu(factor), Piece::RowPermutation) => {
                let mut p = DMatrix::identity(data.original.nrows(), data.original.nrows());
                factor.p().permute_rows(&mut p);
                p
            }
            (Factor::Lu(factor), Piece::ColumnPermutation) => {
                let mut q = DMatrix::identity(data.original.ncols(), data.original.ncols());
                factor.q().permute_columns(&mut q);
                q
            }
            (Factor::Qr(factor), Piece::OrthonormalColumns) => factor.q(),
            (Factor::Qr(factor), Piece::Upper) => factor.r(),
            (Factor::Qr(factor), Piece::ColumnPermutation) => {
                let mut p = DMatrix::identity(data.original.ncols(), data.original.ncols());
                factor.p().permute_columns(&mut p);
                p
            }
            (Factor::Cholesky(factor), Piece::Lower) => factor.l(),
            (Factor::Svd(factor), Piece::LeftSingular) => factor.u.clone().expect("requested U"),
            (Factor::Svd(factor), Piece::RightSingularAdjoint) => {
                factor.v_t.clone().expect("requested V adjoint")
            }
            (Factor::Svd(factor), Piece::SingularValues) => {
                let values = factor.singular_values.clone();
                return ResidentStorage::native::<R::RealField>(context, &output.axes, |result| {
                    result.extend(values.iter().copied());
                    Ok(())
                });
            }
            (Factor::Eigen { vectors, .. }, Piece::Eigenvectors) => vectors.clone(),
            (Factor::Eigen { values, .. }, Piece::Eigenvalues) => values.clone(),
            (Factor::HermitianEigen(factor), Piece::Eigenvectors) => factor.eigenvectors.clone(),
            (Factor::HermitianEigen(factor), Piece::Eigenvalues) => {
                let values = factor.eigenvalues.clone();
                return ResidentStorage::native::<R::RealField>(context, &output.axes, |result| {
                    result.extend(values.iter().copied());
                    Ok(())
                });
            }
            (Factor::Schur { vectors, .. }, Piece::SchurVectors) => vectors.clone(),
            (Factor::Schur { form, .. }, Piece::SchurForm) => form.clone(),
            _ => {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "requested factor component does not belong to this algorithm",
                )));
            }
        };
        publish::<R>(context, output, result)
    }
    fn solve(
        &self,
        context: &KernelContext<'_>,
        rhs: &ResidentValue,
        output: &ObjectMetadata,
        least_squares: bool,
    ) -> staged_compute::Result<ResidentStorage> {
        let data = context.host(&self.owner)?;
        if matches!(data.factor, Factor::Empty(_)) {
            return empty_component::<R>(context, output, false);
        }
        let rhs_columns = rhs.metadata.axes.get(1).map_or(1, crate::domain::Axis::len);
        let entries = data
            .original
            .nrows()
            .checked_add(data.original.ncols())
            .and_then(|n| n.checked_mul(rhs_columns))
            .and_then(|n| n.checked_add(data.original.len()))
            .and_then(|n| n.checked_mul(6 * std::mem::size_of::<R>()))
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "linear solve workspace overflow",
                ))
            })?;
        let _workspace = crate::preparation::host_allocation(context, entries, || Ok(()))?;
        let b = matrix::<R>(context, rhs)?;
        let result = match &data.factor {
            Factor::Empty(_) => unreachable!("empty factors were handled before backend solves"),
            Factor::Lu(factor) => factor
                .solve(&b)
                .ok_or_else(|| failure(Error::new(ErrorKind::Domain, "singular linear system")))?,
            Factor::Cholesky(factor) => factor.solve(&b),
            Factor::Qr(factor) => {
                if data.rank.is_some_and(|rank| rank < data.original.ncols()) {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "rank-deficient QR least squares; use SVD explicitly",
                    )));
                }
                let q = factor.q();
                let r = factor.r();
                let y = q.adjoint() * &b;
                let mut x = r.solve_upper_triangular(&y).ok_or_else(|| {
                    failure(Error::new(ErrorKind::Domain, "singular triangular factor"))
                })?;
                factor.p().inv_permute_rows(&mut x);
                x
            }
            Factor::Svd(factor) => factor
                .solve(&b, data.threshold)
                .map_err(|message| failure(Error::new(ErrorKind::Domain, message)))?,
            _ => {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "this decomposition is not a linear-system solver",
                )));
            }
        };
        finite(&result, "linear solve").map_err(failure)?;
        let residual = &data.original * &result - &b;
        finite(&residual, "solve residual").map_err(failure)?;
        // Least-squares residual need not be zero; verify stationarity instead.
        let checked = if least_squares {
            data.original.adjoint() * &residual
        } else {
            residual
        };
        finite(&checked, "least-squares stationarity").map_err(failure)?;
        let operator_norm = scaled_norm(data.original.iter().copied()).map_err(failure)?;
        let scale = operator_norm * scaled_norm(result.iter().copied()).map_err(failure)?
            + scaled_norm(b.iter().copied()).map_err(failure)?;
        let residual_norm = scaled_norm(checked.iter().copied()).map_err(failure)?;
        let tolerance = R::epsilon()
            * R::dimension(data.original.nrows().max(data.original.ncols()))
            * R::dimension(64);
        let denominator = if least_squares {
            scale * operator_norm
        } else {
            scale
        };
        if !denominator.is_finite()
            || !residual_norm.is_finite()
            || residual_norm > tolerance * denominator
        {
            return Err(failure(Error::new(
                ErrorKind::Inexact,
                "solution failed the scaled residual or least-squares stationarity check",
            )));
        }
        publish::<R>(context, output, result)
    }
}
/// Executes a factor observation without exposing backend handles or source aliases.
pub(crate) fn component(
    context: &KernelContext<'_>,
    factor: &FactorValue,
    piece: Piece,
    output: &ObjectMetadata,
) -> staged_compute::Result<ResidentValue> {
    Ok(ResidentValue {
        metadata: output.clone(),
        storage: factor.payload.matrix(context, piece, output)?,
    })
}
/// Solves against retained factors; no refactorization occurs here.
pub(crate) fn solve(
    context: &KernelContext<'_>,
    factor: &FactorValue,
    rhs: &ResidentValue,
    output: &ObjectMetadata,
    least_squares: bool,
) -> staged_compute::Result<ResidentValue> {
    Ok(ResidentValue {
        metadata: output.clone(),
        storage: factor.payload.solve(context, rhs, output, least_squares)?,
    })
}

/// One-shot deferred solve; a retained factor owner provides reuse for repeated solves.
#[derive(Debug)]
pub(crate) struct SolvePrimitive {
    pub(crate) method: Method,
    pub(crate) maximum_iterations: usize,
    pub(crate) least_squares: bool,
}
impl crate::object::Primitive for SolvePrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }

    fn name(&self) -> &'static str {
        "linear solve"
    }
    fn binding(&self) -> crate::object::BindingRelation {
        crate::object::BindingRelation::SameRepresentation
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<crate::object::PreparedPrimitive> {
        if output.storage != crate::object::Storage::Dense
            || inputs
                .iter()
                .any(|input| input.storage != crate::object::Storage::Dense)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense linear solve requires explicitly dense operands and result storage",
            ));
        }
        let metadata = FactorMetadata {
            source: inputs[0].clone(),
            method: self.method,
            maximum_iterations: self.maximum_iterations,
        };
        let output = output.clone();
        let least_squares = self.least_squares;
        Ok(Box::new(move |context, inputs| {
            let factors = factorize(context, inputs[0], &metadata)?;
            Ok(solve(context, &factors, inputs[1], &output, least_squares)?.storage)
        }))
    }
}

/// Empty operators have exact identity permutations and zero-size/thin factors.
fn empty_component<R: Field>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    identity: bool,
) -> staged_compute::Result<ResidentStorage> {
    let length = crate::domain::validate_axes(&output.axes).map_err(failure)?;
    ResidentStorage::native::<R>(context, &output.axes, |values| {
        values.resize(length, R::parse_literal("0").map_err(failure)?);
        if identity {
            let n = output.axes[0].len();
            let one = R::parse_literal("1").map_err(failure)?;
            for index in 0..n {
                values[index * n + index] = one;
            }
        }
        Ok(())
    })
}
