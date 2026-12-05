//! Native field kernels; representation dispatch occurs outside numerical loops.
use super::*;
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
    pub(super) payload: Arc<dyn FactorPayload>,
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
        self.payload.buffers()
    }
    fn observe(&self, context: &KernelContext<'_>) -> staged_compute::Result<FactorSummary> {
        self.payload.summary(context, &self.metadata)
    }
}
/// The callback dispatch is per factor operation, never per numerical element.
pub(super) trait FactorPayload: Send + Sync {
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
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
pub(super) trait Field: Element + ComplexField + Copy {
    /// Real symmetric storage can retain its exact native order without a transpose.
    const IS_REAL: bool;
    fn epsilon() -> Self::RealField;
    fn dimension(value: usize) -> Self::RealField;
    /// Ordered squared components, checked by the normal-scale guard below.
    fn norm_square(self) -> Self::RealField;
    fn safe_norm_square(self) -> bool;
    fn admissible_norm_sum(sum: &Self::RealField) -> bool;
    /// Balanced scaled fallback in the same concrete real component precision.
    fn stable_norm(values: impl Iterator<Item = Self::RealField>) -> Result<Self::RealField>;
    /// Stores exact native component bits, not a widened numerical value.
    fn norm_bits(value: &Self::RealField) -> u64;
    fn norm_from_bits(bits: u64) -> Self::RealField;
}
macro_rules! fields{($($real:ty => $norm:ident);*)=>{$(
    impl Field for $real{const IS_REAL:bool=true;
        fn epsilon()->$real{<$real>::EPSILON}fn dimension(value:usize)->$real{value as $real}
        fn norm_square(self)->$real{self*self}
        fn safe_norm_square(self)->bool{let bits=self.abs().to_bits();(bits==0)|(bits>=<$real>::MIN_POSITIVE.sqrt().to_bits())}
        fn admissible_norm_sum(sum:&$real)->bool{sum.is_normal()||*sum==0.0}
        fn stable_norm(values:impl Iterator<Item=$real>)->Result<$real>{crate::preparation::$norm(values)}
        fn norm_bits(value:&$real)->u64{value.to_bits() as u64}
        fn norm_from_bits(bits:u64)->$real{<$real>::from_bits(bits as _)}
    }
    impl Field for ComplexValue<$real>{const IS_REAL:bool=false;
        fn epsilon()->$real{<$real>::EPSILON}fn dimension(value:usize)->$real{value as $real}
        fn norm_square(self)->$real{self.re*self.re+self.im*self.im}
        fn safe_norm_square(self)->bool{let lower=<$real>::MIN_POSITIVE.sqrt().to_bits();let re=self.re.abs().to_bits();let im=self.im.abs().to_bits();((re==0)|(re>=lower))&((im==0)|(im>=lower))}
        fn admissible_norm_sum(sum:&$real)->bool{sum.is_normal()||*sum==0.0}
        fn stable_norm(values:impl Iterator<Item=$real>)->Result<$real>{crate::preparation::$norm(values)}
        fn norm_bits(value:&$real)->u64{value.to_bits() as u64}
        fn norm_from_bits(bits:u64)->$real{<$real>::from_bits(bits as _)}
    }
)*};}
fields!(f32 => stable_f32_norm; f64 => stable_f64_norm);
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
    /// Lazily retained source norm belongs to the immutable factor owner.
    /// Concurrent solves can compute it independently once without another pool.
    frobenius_norm: std::sync::OnceLock<R::RealField>,
    /// Immutable source-derived index bounds, never another numerical owner.
    #[cfg(feature = "cpu")]
    band: Option<super::matrix_profile::MatrixProfile>,
}
struct NativeFactor<R: Field> {
    owner: HostAllocation<Data<R>>,
}
/// Matrix values are copied directly from logical storage into column-major backend order.
pub(super) fn matrix<R: Field>(
    context: &KernelContext<'_>,
    value: &ResidentValue,
) -> staged_compute::Result<DMatrix<R>> {
    let rows = value.metadata.axes[0].len();
    let columns = value
        .metadata
        .axes
        .get(1)
        .map_or(1, crate::domain::Axis::len);
    let source = value.storage.read::<R>(context)?;
    matrix_values(&source, rows, columns)
}
/// Packing reads an already guarded owner; no recursive acquisition of its lock.
fn matrix_values<R: Field>(
    source: &crate::preparation::runtime::ReadValues<'_, R>,
    rows: usize,
    columns: usize,
) -> staged_compute::Result<DMatrix<R>> {
    if source.len() == 0 {
        return Ok(DMatrix::from_vec(rows, columns, Vec::new()));
    }
    if let Some(source) = source.contiguous() {
        if rows == 1 || columns == 1 {
            return Ok(DMatrix::from_vec(rows, columns, source.to_vec()));
        }
        return Ok(DMatrix::from_row_slice(rows, columns, source));
    }
    #[cfg(feature = "sparse")]
    if let Some(entries) = source.sparse_full() {
        let mut matrix = DMatrix::zeros(rows, columns);
        // Canonical entries are ordered by logical row. Divide once per
        // populated row, including arbitrarily large empty-row gaps, rather
        // than once per entry. The physical column-major index is unchanged.
        let (mut row, mut first, mut end) = (0, 0, 0);
        let values = matrix.as_mut_slice();
        for &(ordinal, value) in entries {
            if ordinal >= end {
                row = ordinal / columns;
                first = row * columns;
                end = first + columns;
            }
            values[row + (ordinal - first) * rows] = value;
        }
        return Ok(matrix);
    }
    Ok(DMatrix::from_fn(rows, columns, |row, column| {
        source.get(row * columns + column)
    }))
}
/// Diagnostic norms share the same locked snapshot used by the native solver.
pub(super) fn source_norm<R: Field>(
    source: &crate::preparation::runtime::ReadValues<'_, R>,
) -> staged_compute::Result<R::RealField> {
    if let Some(bits) = source.frobenius_norm_bits() {
        return Ok(R::norm_from_bits(bits));
    }
    let norm = if let Some(values) = source.contiguous() {
        scaled_norm(values.iter().copied())
    } else {
        scaled_norm((0..source.len()).map(|index| source.get(index)))
    }
    .map_err(failure)?;
    source.remember_frobenius_norm(R::norm_bits(&norm));
    Ok(norm)
}
/// Scaled sum of squares keeps residual checks meaningful near native underflow.
#[inline]
pub(super) fn scaled_norm<R: Field>(
    values: impl Iterator<Item = R> + Clone,
) -> Result<R::RealField> {
    if values.size_hint().1.is_some_and(|length| length <= 256) {
        let mut source = values.clone();
        let (_, sum, safe) = norm_block(&mut source);
        if safe && R::admissible_norm_sum(&sum) {
            return Ok(sum.sqrt());
        }
        return norm_fallback(values);
    }
    norm_many(values)
}
/// Bounded native lanes keep the original diagnostic accumulation order.
#[inline]
fn norm_block<R: Field>(source: &mut impl Iterator<Item = R>) -> (usize, R::RealField, bool) {
    let mut lanes: [R::RealField; 8] = std::array::from_fn(|_| R::dimension(0));
    let mut count = 0;
    let mut safe = true;
    'fill: for _ in 0..32 {
        for lane in &mut lanes {
            if let Some(value) = source.next() {
                *lane += value.norm_square();
                safe &= value.safe_norm_square();
                count += 1;
            } else {
                break 'fill;
            }
        }
    }
    let mut block = R::dimension(0);
    for lane in lanes {
        block += lane;
    }
    (count, block, safe)
}
/// A large diagnostic requires only logarithmic merge bookkeeping, never data-sized scratch.
fn norm_many<R: Field>(values: impl Iterator<Item = R> + Clone) -> Result<R::RealField> {
    let mut partials: [Option<R::RealField>; usize::BITS as usize + 1] =
        std::array::from_fn(|_| None);
    let mut source = values.clone();
    let mut safe = true;
    loop {
        let (count, mut block, block_safe) = norm_block(&mut source);
        safe &= block_safe;
        if count == 0 {
            break;
        }
        let mut level = 0;
        while let Some(previous) = partials[level].take() {
            block = previous + block;
            level += 1;
        }
        partials[level] = Some(block);
        if count < 256 {
            break;
        }
    }
    let mut direct = R::dimension(0);
    for partial in partials.into_iter().rev().flatten() {
        direct += partial;
    }
    if safe && R::admissible_norm_sum(&direct) {
        return Ok(direct.sqrt());
    }
    norm_fallback(values)
}
/// Exceptional scales retain the scientifically qualified scaled recurrence.
#[cold]
fn norm_fallback<R: Field>(values: impl Iterator<Item = R>) -> Result<R::RealField> {
    R::stable_norm(values.map(|value| value.modulus())).map_err(|error| {
        Error::new(
            ErrorKind::Inexact,
            format!("matrix norm is not representable for the residual check: {error}"),
        )
    })
}
pub(super) fn finite<R: Field>(matrix: &DMatrix<R>, operation: &str) -> Result<()> {
    if matrix
        .as_slice()
        .iter()
        .fold(true, |valid, value| valid & value.storage_is_finite())
    {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::NonFinite,
            format!("{operation} produced a nonfinite value"),
        ))
    }
}
/// Pinned nalgebra 0.35 Cholesky updates only its lower triangle. The upper
/// entries remain already validated source values, so check every new lower
/// coefficient without rescanning the unchanged half. No numerical check on
/// a newly computed value is omitted; empty factors remain finite.
fn finite_cholesky<R: Field>(matrix: &DMatrix<R>) -> Result<()> {
    debug_assert_eq!(matrix.nrows(), matrix.ncols());
    if matrix
        .as_slice()
        .chunks_exact(matrix.nrows().max(1))
        .enumerate()
        .all(|(column, values)| {
            values[column..]
                .iter()
                .fold(true, |valid, value| valid & value.storage_is_finite())
        })
    {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::NonFinite,
            "Cholesky factorization produced a nonfinite value",
        ))
    }
}
/// Pivoted LU/QR rank uses the triangular diagonal of length min(rows, columns).
/// Packed factors may be rectangular; nalgebra's `diagonal` requires a square
/// matrix. Indexing the actual factor diagonal preserves the square-case fold.
fn factor_rank<R: Field>(matrix: &DMatrix<R>, relative: R::RealField) -> (usize, R::RealField)
where
    R::RealField: Copy,
{
    let length = matrix.nrows().min(matrix.ncols());
    let largest = (0..length).fold(R::dimension(0), |largest, index| {
        largest.max(matrix[(index, index)].modulus())
    });
    let threshold = largest * relative;
    let rank = (0..length)
        .filter(|&index| matrix[(index, index)].modulus() > threshold)
        .count();
    (rank, threshold)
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
    need_norm: bool,
) -> staged_compute::Result<FactorValue>
where
    R::RealField: Element + Copy,
{
    let rows = metadata.source.axes[0].len();
    let columns = metadata.source.axes[1].len();
    let dimension = rows.max(columns);
    let iterations = metadata.maximum_iterations;
    let requirement = super::super::workspace::factor::<R>(
        rows,
        columns,
        metadata.method,
        true,
        source.metadata.storage != crate::object::Storage::Dense,
    )
    .map_err(failure)?;
    let bytes = requirement.retained_bytes;
    let workspace = requirement.temporary_bytes;
    let method = metadata.method;
    let owner = crate::preparation::host_allocation(context, bytes, || {
        let _workspace = crate::preparation::host_allocation(context, workspace, || Ok(()))?;
        let input = source.storage.read::<R>(context)?;
        let hermitian = matches!(method, Method::Cholesky | Method::HermitianEigen);
        let mut hermitian_validated = false;
        let original = if hermitian && R::IS_REAL {
            if let Some(values) = input.contiguous() {
                let candidate = DMatrix::from_vec(rows, columns, values.to_vec());
                let symmetric = input.exact_matrix_symmetry().unwrap_or_else(|| {
                    let symmetric = candidate.is_square()
                        && (0..rows).all(|row| {
                            (0..=row).all(|column| {
                                candidate[(row, column)]
                                    .same_storage_value(candidate[(column, row)])
                            })
                        });
                    input.remember_exact_matrix_symmetry(symmetric);
                    symmetric
                });
                if symmetric {
                    hermitian_validated = true;
                    candidate
                } else {
                    drop(candidate);
                    matrix_values::<R>(&input, rows, columns)?
                }
            } else {
                matrix_values::<R>(&input, rows, columns)?
            }
        } else {
            matrix_values::<R>(&input, rows, columns)?
        };
        // The resident operand proof already establishes finiteness; packing
        // performs no arithmetic. Factor outputs are checked independently.
        let mathematically_hermitian = !hermitian
            || hermitian_validated
            || input.matrix_hermiticity().unwrap_or_else(|| {
                let valid = is_hermitian(&original);
                input.remember_matrix_hermiticity(valid);
                valid
            });
        if !mathematically_hermitian {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "Cholesky and Hermitian eigendecomposition require exactly Hermitian input",
            )));
        }
        let frobenius_norm = std::sync::OnceLock::new();
        if let Some(bits) = input.frobenius_norm_bits() {
            let _ = frobenius_norm.set(R::norm_from_bits(bits));
        } else if need_norm {
            let norm = scaled_norm(original.as_slice().iter().copied()).map_err(failure)?;
            input.remember_frobenius_norm(R::norm_bits(&norm));
            let _ = frobenius_norm.set(norm);
        }
        #[cfg(feature = "cpu")]
        let band = (rows == columns).then(|| super::matrix_profile::profile(&input, rows));
        drop(input);
        let epsilon = R::epsilon();
        let relative = epsilon * R::dimension(dimension);
        let (factor, rank, threshold) = if rows == 0 || columns == 0 {
            (Factor::Empty(method), 0, R::dimension(0))
        } else {
            match method {
                Method::Lu => {
                    let factor = FullPivLU::new(original.clone());
                    let u = factor.lu_internal();
                    finite(u, "LU factorization").map_err(failure)?;
                    let (rank, threshold) = factor_rank(u, relative);
                    (Factor::Lu(factor), rank, threshold)
                }
                Method::Qr => {
                    let factor = ColPivQR::new(original.clone());
                    let upper = factor.r();
                    finite(&upper, "QR factorization").map_err(failure)?;
                    // Householder vectors are the retained representation of Q.
                    // Building the full orthonormal matrix here duplicates O(n³)
                    // work; extraction and solve validate their actual outputs.
                    finite(factor.col_piv_qr_internal(), "QR Householder coefficients")
                        .map_err(failure)?;
                    let (rank, threshold) = factor_rank(&upper, relative);
                    (Factor::Qr(factor), rank, threshold)
                }
                Method::Cholesky => {
                    let factor = Cholesky::new(original.clone()).ok_or_else(|| {
                        failure(Error::new(
                            ErrorKind::Domain,
                            "matrix is not positive definite in the selected precision",
                        ))
                    })?;
                    finite_cholesky(factor.l_dirty()).map_err(failure)?;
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
                        let norm = scaled_norm(y.as_slice().iter().copied()).map_err(failure)?;
                        y /= R::from_real(norm);
                        let vector = &q * y;
                        vectors.set_column(column, &vector);
                    }
                    finite(&vectors, "general eigenvectors").map_err(failure)?;
                    finite(&values, "general eigenvalues").map_err(failure)?;
                    let residual =
                        &original * &vectors - &vectors * DMatrix::from_diagonal(&values.column(0));
                    let scale = scaled_norm(original.as_slice().iter().copied())
                        .map_err(failure)?
                        * scaled_norm(vectors.as_slice().iter().copied()).map_err(failure)?;
                    let residual_norm =
                        scaled_norm(residual.as_slice().iter().copied()).map_err(failure)?;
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
            frobenius_norm,
            #[cfg(feature = "cpu")]
            band,
        })
    })?;
    Ok(FactorValue {
        metadata: metadata.clone(),
        payload: Arc::new(NativeFactor::<R> { owner }),
    })
}

#[cfg(test)]
#[path = "validation_tests.rs"]
mod validation_tests;
/// Runtime dispatch remains outside factorization and solve loops.
pub(crate) fn factorize(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &FactorMetadata,
) -> staged_compute::Result<FactorValue> {
    #[cfg(feature = "cuda")]
    if let Some(gpu) = super::cuda::prepare(
        &source.metadata,
        std::slice::from_ref(&source.metadata),
        metadata.clone(),
    )
    .map_err(failure)?
    {
        let expected = metadata.clone();
        let length = crate::domain::validate_axes(&source.metadata.axes).map_err(failure)?;
        let cpu: crate::object::PreparedPrimitive = Box::new(move |context, inputs| {
            Ok(ResidentStorage::from_run_snapshot(
                factorize_selected(context, inputs[0], &expected, false)?,
                length,
            ))
        });
        let kernel = crate::preparation::device::select(&source.metadata, gpu, cpu);
        return Ok(kernel(context, &[source])?
            .run_snapshot::<FactorValue>()?
            .clone());
    }
    factorize_selected(context, source, metadata, false)
}
/// One-shot calls request source-norm reuse; ordinary factor construction stays lazy.
pub(super) fn factorize_selected(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &FactorMetadata,
    need_norm: bool,
) -> staged_compute::Result<FactorValue> {
    macro_rules! select{($($r:ty),*)=>{$(if source.metadata.representation==std::any::type_name::<$r>(){return decompose::<$r>(context,source,metadata,need_norm);})*};}
    select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
    Err(failure(Error::new(
        ErrorKind::Domain,
        "linear algebra requires Real or Complex",
    )))
}
pub(super) fn publish<R: Field>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    matrix: DMatrix<R>,
) -> staged_compute::Result<ResidentStorage> {
    finite(&matrix, "linear algebra result").map_err(failure)?;
    publish_validated(context, output, matrix, None)
}
/// Caller established finiteness in its own checked numerical path.
fn publish_validated<R: Field>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    matrix: DMatrix<R>,
    matching_source: Option<&ResidentStorage>,
) -> staged_compute::Result<ResidentStorage> {
    let columns = matrix.ncols();
    if output.storage == crate::object::Storage::Dense && (matrix.nrows() == 1 || columns == 1) {
        // A single row or column has the same logical and backend order. Adopt
        // its independent owned vector after admission instead of copying it.
        #[cfg(feature = "cpu")]
        {
            if let Some(source) = matching_source {
                return ResidentStorage::native_owned_with_matching_layout::<R>(
                    context,
                    &output.axes,
                    source,
                    || Ok(matrix.data.into()),
                );
            }
            return ResidentStorage::native_owned::<R>(context, &output.axes, || {
                Ok(matrix.data.into())
            });
        }
        #[cfg(not(feature = "cpu"))]
        return ResidentStorage::native::<R>(context, &output.axes, |values| {
            values.extend_from_slice(matrix.as_slice());
            Ok(())
        });
    }
    #[cfg(not(feature = "cpu"))]
    let _ = matching_source;
    crate::preparation::produce_values::<R>(context, output.storage, &output.axes, |ordinal| {
        Ok(matrix[(ordinal / columns, ordinal % columns)])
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
        let b_source = rhs.storage.read::<R>(context)?;
        let b_rows = rhs.metadata.axes[0].len();
        let packed = if rhs_columns == 1 && b_source.contiguous().is_some() {
            None
        } else {
            Some(matrix_values(&b_source, b_rows, rhs_columns)?)
        };
        let b = if let Some(packed) = &packed {
            packed.as_view()
        } else {
            nalgebra::DMatrixView::from_slice(
                b_source
                    .contiguous()
                    .expect("native single-column right-hand side"),
                b_rows,
                1,
            )
        };
        let b_norm = source_norm(&b_source)?;
        let result = match &data.factor {
            Factor::Empty(_) => unreachable!("empty factors were handled before backend solves"),
            Factor::Lu(factor) => {
                if rhs_columns == 1 {
                    let rhs = b.column(0);
                    let result = factor.solve(&rhs).ok_or_else(|| {
                        failure(Error::new(ErrorKind::Domain, "singular linear system"))
                    })?;
                    let rows = result.nrows();
                    result.reshape_generic(Dyn(rows), Dyn(1))
                } else {
                    factor.solve(&b).ok_or_else(|| {
                        failure(Error::new(ErrorKind::Domain, "singular linear system"))
                    })?
                }
            }
            Factor::Cholesky(factor) => {
                if rhs_columns == 1 {
                    let rhs = b.column(0);
                    let result = factor.solve(&rhs);
                    let rows = result.nrows();
                    result.reshape_generic(Dyn(rows), Dyn(1))
                } else {
                    factor.solve(&b)
                }
            }
            Factor::Qr(factor) => {
                if data.rank.is_some_and(|rank| rank < data.original.ncols()) {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "rank-deficient QR least squares; use SVD explicitly",
                    )));
                }
                if data.original.is_square() {
                    if rhs_columns == 1 {
                        let mut result = b.column(0).clone_owned();
                        if !factor.solve_mut(&mut result) {
                            return Err(failure(Error::new(
                                ErrorKind::Domain,
                                "singular triangular factor",
                            )));
                        }
                        let rows = result.nrows();
                        result.reshape_generic(Dyn(rows), Dyn(1))
                    } else {
                        let mut result = b.clone_owned();
                        if !factor.solve_mut(&mut result) {
                            return Err(failure(Error::new(
                                ErrorKind::Domain,
                                "singular triangular factor",
                            )));
                        }
                        result
                    }
                } else {
                    let r = factor.r();
                    // Apply retained Householder reflectors in O(m*n*rhs), without
                    // reconstructing the full Q for each coordinate solve.
                    let mut transformed = b.clone_owned();
                    factor.q_tr_mul(&mut transformed);
                    let y = transformed.rows(0, data.original.ncols()).into_owned();
                    let mut x = r.solve_upper_triangular(&y).ok_or_else(|| {
                        failure(Error::new(ErrorKind::Domain, "singular triangular factor"))
                    })?;
                    factor.p().inv_permute_rows(&mut x);
                    x
                }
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
        let residual = if rhs_columns == 1 {
            let mut residual = b.clone_owned();
            let one = R::from_real(R::dimension(1));
            #[cfg(feature = "cpu")]
            let band = data.band.filter(|band| band.narrow(data.original.nrows()));
            #[cfg(not(feature = "cpu"))]
            let band: Option<(usize, usize)> = None;
            #[cfg(feature = "cpu")]
            if let Some(band) = band {
                let rows = data.original.nrows();
                let a = data.original.as_slice();
                let x = result.as_slice();
                for (row, residual) in residual.as_mut_slice().iter_mut().enumerate() {
                    let mut sum = R::from_real(R::dimension(0));
                    let start = row.saturating_sub(band.lower_bandwidth);
                    let end = rows.min(row.saturating_add(band.upper_bandwidth).saturating_add(1));
                    for column in start..end {
                        sum = sum.native_addition(
                            a[row + column * rows]
                                .product_for_final_validation(x[column])
                                .map_err(failure)?,
                        );
                    }
                    *residual = sum.subtraction(*residual).map_err(failure)?;
                }
            } else {
                residual
                    .column_mut(0)
                    .gemv(one, &data.original, &result.column(0), -one);
            }
            #[cfg(not(feature = "cpu"))]
            {
                let _ = band;
                residual
                    .column_mut(0)
                    .gemv(one, &data.original, &result.column(0), -one);
            }

            residual
        } else {
            &data.original * &result - b
        };
        finite(&residual, "solve residual").map_err(failure)?;
        // Least-squares residual need not be zero; verify stationarity instead.
        let checked = if least_squares {
            let mut checked = DMatrix::zeros(data.original.ncols(), rhs_columns);
            if rhs_columns == 1 {
                #[cfg(feature = "cpu")]
                if let Some(band) = data.band.filter(|band| band.narrow(data.original.nrows())) {
                    let rows = data.original.nrows();
                    let a = data.original.as_slice();
                    let r = residual.as_slice();
                    for (column, value) in checked.as_mut_slice().iter_mut().enumerate() {
                        let start = column.saturating_sub(band.upper_bandwidth);
                        let end = rows.min(
                            column
                                .saturating_add(band.lower_bandwidth)
                                .saturating_add(1),
                        );
                        let mut sum = R::from_real(R::dimension(0));
                        for row in start..end {
                            sum = sum.native_addition(
                                a[row + column * rows]
                                    .conjugate()
                                    .product_for_final_validation(r[row])
                                    .map_err(failure)?,
                            );
                        }
                        *value = sum;
                    }
                } else {
                    checked.column_mut(0).gemv_ad(
                        R::from_real(R::dimension(1)),
                        &data.original,
                        &residual.column(0),
                        R::from_real(R::dimension(0)),
                    );
                }
                #[cfg(not(feature = "cpu"))]
                checked.column_mut(0).gemv_ad(
                    R::from_real(R::dimension(1)),
                    &data.original,
                    &residual.column(0),
                    R::from_real(R::dimension(0)),
                );
            } else {
                data.original.ad_mul_to(&residual, &mut checked);
            }
            checked
        } else {
            residual
        };
        if least_squares {
            finite(&checked, "least-squares stationarity").map_err(failure)?;
        }
        let frobenius_norm = if let Some(norm) = data.frobenius_norm.get() {
            *norm
        } else {
            let norm = scaled_norm(data.original.as_slice().iter().copied()).map_err(failure)?;
            let _ = data.frobenius_norm.set(norm);
            norm
        };
        let scale = frobenius_norm
            * scaled_norm(result.as_slice().iter().copied()).map_err(failure)?
            + b_norm;
        let residual_norm = scaled_norm(checked.as_slice().iter().copied()).map_err(failure)?;
        let tolerance = R::epsilon()
            * R::dimension(data.original.nrows().max(data.original.ncols()))
            * R::dimension(64);
        let denominator = if least_squares {
            scale * frobenius_norm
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
        publish_validated::<R>(context, output, result, Some(&rhs.storage))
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
    pub(crate) dense_workspace: bool,
    pub(crate) method: Method,
    pub(crate) maximum_iterations: usize,
    pub(crate) least_squares: bool,
}
impl SolvePrimitive {
    pub(in crate::algorithm::linear_algebra) fn allow_dense_workspace(
        mut self,
        allow: bool,
    ) -> Self {
        self.dense_workspace = allow;
        self
    }
}
impl crate::object::Primitive for SolvePrimitive {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::one_shot(
            output,
            inputs,
            self.method,
            self.maximum_iterations,
            self.least_squares,
        )
    }

    fn working_storage(
        &self,
        _: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::WorkingStorageRequirement>> {
        let mut requirement =
            super::super::workspace::estimate(&inputs[0], self.method, self.dense_workspace)?;
        // Solving adds RHS, solution and residual temporaries to the factorization reservation.
        let rows = inputs[0].axes[0].len();
        let columns = inputs[0].axes[1].len();
        let right_columns = inputs[1].axes.get(1).map_or(1, crate::domain::Axis::len);
        let bytes_per_entry = requirement
            .retained_bytes
            .checked_add(requirement.temporary_bytes)
            .map(|_| {
                if inputs[0].representation == "f32" {
                    4
                } else if inputs[0].representation
                    == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
                {
                    16
                } else {
                    8
                }
            })
            .ok_or_else(|| Error::new(ErrorKind::Overflow, "solve workspace size overflow"))?;
        let extra = rows
            .checked_add(columns)
            .and_then(|n| n.checked_mul(right_columns))
            .and_then(|n| n.checked_add(rows.checked_mul(columns)?))
            .and_then(|n| n.checked_mul(6 * bytes_per_entry))
            .ok_or_else(|| Error::new(ErrorKind::Overflow, "solve workspace size overflow"))?;
        requirement.temporary_bytes = requirement
            .temporary_bytes
            .checked_add(extra)
            .ok_or_else(|| Error::new(ErrorKind::Overflow, "solve workspace size overflow"))?;
        Ok(Some(requirement))
    }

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
        let requirement =
            super::super::workspace::estimate(&inputs[0], self.method, self.dense_workspace)?;
        super::super::workspace::require_choice(&requirement)?;
        let metadata = FactorMetadata {
            source: inputs[0].clone(),
            method: self.method,
            maximum_iterations: self.maximum_iterations,
        };
        let output = output.clone();
        let least_squares = self.least_squares;
        Ok(Box::new(move |context, inputs| {
            let factors = factorize_selected(context, inputs[0], &metadata, true)?;
            Ok(solve(context, &factors, inputs[1], &output, least_squares)?.storage)
        }))
    }
}

/// Empty operators have exact identity permutations and zero-size/thin factors.
pub(super) fn empty_component<R: Field>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    identity: bool,
) -> staged_compute::Result<ResidentStorage> {
    let zero = R::parse_literal("0").map_err(failure)?;
    let one = R::parse_literal("1").map_err(failure)?;
    let n = output.axes.first().map_or(0, crate::domain::Axis::len);
    crate::preparation::produce_values::<R>(context, output.storage, &output.axes, |ordinal| {
        Ok(if identity && n != 0 && ordinal / n == ordinal % n {
            one
        } else {
            zero
        })
    })
}
