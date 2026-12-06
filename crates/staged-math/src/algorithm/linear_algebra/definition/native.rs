//! Factorization types, lifecycle and native ready owners.
use super::*;
mod sealed {
    pub(crate) trait Algorithm {
        const METHOD: super::Method;
    }
    pub trait SystemSolver {}
    pub trait LeastSquares {}
}
/// Closed choice of a qualified mathematical decomposition; users never name a backend type.
#[allow(
    private_bounds,
    reason = "decomposition selection is a closed internal protocol"
)]
pub trait FactorizationAlgorithm: sealed::Algorithm + Copy + Send + Sync + 'static {}
/// Algorithms admitting an exact square-system solve with singular-system errors.
pub trait LinearSystemSolver: FactorizationAlgorithm + sealed::SystemSolver {}
/// Algorithms admitting least-squares solutions under their documented rank contract.
pub trait LeastSquaresSolver: FactorizationAlgorithm + sealed::LeastSquares {}
macro_rules! algorithm {
    ($name:ident,$method:ident,$doc:literal) => {
        #[doc=$doc]
        #[derive(Clone, Copy, Debug)]
        pub struct $name;
        impl sealed::Algorithm for $name {
            const METHOD: Method = Method::$method;
        }
        impl FactorizationAlgorithm for $name {}
    };
}
algorithm!(PivotedLu, Lu, "Full row and column pivoting: P A Q = L U.");
algorithm!(
    HouseholderQr,
    Qr,
    "Column-pivoted thin Householder QR: A P = Q R."
);
algorithm!(
    CholeskyFactorization,
    Cholesky,
    "Positive-definite Hermitian factorization: A = L L adjoint."
);
algorithm!(
    SingularValueDecomposition,
    Svd,
    "Thin SVD: A = U diag(sigma) V adjoint, singular values descending."
);
algorithm!(
    HermitianEigendecomposition,
    HermitianEigen,
    "Hermitian eigenvectors and real eigenvalues; eigenvalues have backend-defined order."
);
algorithm!(
    SchurDecomposition,
    Schur,
    "Unitary Schur decomposition; real input produces a real quasi-triangular form."
);
impl sealed::SystemSolver for PivotedLu {}
impl LinearSystemSolver for PivotedLu {}
impl sealed::SystemSolver for CholeskyFactorization {}
impl LinearSystemSolver for CholeskyFactorization {}
impl sealed::LeastSquares for HouseholderQr {}
impl LeastSquaresSolver for HouseholderQr {}
impl sealed::LeastSquares for SingularValueDecomposition {}
impl LeastSquaresSolver for SingularValueDecomposition {}
pub(super) fn method<A: FactorizationAlgorithm>() -> Method {
    A::METHOD
}
/// Deferred decomposition: source values are not filled until initialization.
#[derive(Clone, Debug)]
pub struct Factorization<A: FactorizationAlgorithm> {
    pub(super) source: Matrix,
    pub(super) dense_workspace: bool,
    pub(super) definition: crate::object::InferredDefinition,
    pub(super) maximum_iterations: usize,
    pub(super) algorithm: PhantomData<A>,
}
/// Reusable binding and algorithm selection; preparing never factorizes a matrix.
pub struct PreparedFactorization<A: FactorizationAlgorithm> {
    pub(super) snapshot: crate::preparation::InferredPreparedObject,
    pub(super) maximum_iterations: usize,
    pub(super) algorithm: PhantomData<A>,
}
/// Independent reusable numerical factors in one fixed scalar representation.
pub struct FactorizationState<A: FactorizationAlgorithm> {
    pub(super) instance: staged_compute::Instance<FactorValue>,
    pub(super) metadata: FactorMetadata,
    pub(super) algorithm: PhantomData<A>,
}
fn validate<A: FactorizationAlgorithm>(source: &Matrix) -> Result<()> {
    let rows = source.row_axis();
    let columns = source.column_axis();
    if matches!(
        method::<A>(),
        Method::Cholesky | Method::HermitianEigen | Method::Schur | Method::Eigen
    ) && rows.index_set() != columns.index_set()
    {
        return Err(Error::new(
            ErrorKind::Indices,
            "square operator decomposition requires identical row and column index sets",
        ));
    }
    Ok(())
}
impl<A: FactorizationAlgorithm> Factorization<A> {
    /// Declares an operator's axes before initializing this mathematical decomposition.
    pub fn declare(row: crate::domain::Axis, column: crate::domain::Axis) -> Result<Self> {
        Self::new(&Matrix::declare(row, column)?)
    }
    /// Attaches operator values without replacing dependencies already captured by solves.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Matrix>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.source.with_initializer(recipe)
    }
    /// Explicitly permits dense working arrays while retaining the source storage and dtype.
    /// Preparation reports the checked reservation; initialization admits it before allocation.
    pub fn with_dense_workspace(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.dense_workspace = true;
        self.definition = Self::snapshot_definition(&self.source, self.maximum_iterations, true)?;
        Ok(self)
    }

    #[cfg(feature = "structures")]
    pub(in crate::algorithm) fn dense_workspace_allowed(&self) -> bool {
        self.dense_workspace
    }
    /// Adds a first-binding precision requirement without filling or casting the operator.
    pub fn with_representation<R: crate::scalar::Representation>(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.source = self.source.with_representation::<R>()?;
        self.definition = self.definition.with_representation::<R>()?;
        Ok(self)
    }
    pub(super) fn new(source: &Matrix) -> Result<Self> {
        Self::new_with_workspace(source, false)
    }
    pub(in crate::algorithm::linear_algebra) fn new_with_workspace(
        source: &Matrix,
        dense_workspace: bool,
    ) -> Result<Self> {
        validate::<A>(source)?;
        Ok(Self {
            source: source.clone(),
            dense_workspace,
            definition: Self::snapshot_definition(source, 10_000, dense_workspace)?,
            maximum_iterations: 10_000,
            algorithm: PhantomData,
        })
    }
    fn snapshot_definition(
        source: &Matrix,
        maximum_iterations: usize,
        dense_workspace: bool,
    ) -> Result<crate::object::InferredDefinition> {
        crate::object::InferredDefinition::primitive(
            source.axes().to_vec().into(),
            vec![crate::execution::object::Sealed::capture(source)],
            backend::FactorizePrimitive {
                method: method::<A>(),
                dense_workspace,
                maximum_iterations,
            },
        )
    }
    /// Bounds iterative SVD/eigen/Schur work; zero is rejected rather than meaning unlimited work.
    pub fn with_maximum_iterations(mut self, limit: usize) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        if limit == 0 {
            return Err(Error::new(
                ErrorKind::Domain,
                "iteration limit must be positive",
            ));
        }
        self.maximum_iterations = limit;
        self.definition = Self::snapshot_definition(&self.source, limit, self.dense_workspace)?;
        Ok(self)
    }
    /// Fixes source representation and algorithm without allocating numerical factors.
    pub fn prepare(
        &self,
        environment: &crate::execution::ExecutionContext,
    ) -> Result<PreparedFactorization<A>> {
        let snapshot = self.definition.prepare(environment)?;
        let report = &snapshot.report;
        if !matches!(
            crate::preparation::representation_domain(
                report.objects[report.outputs[0]].representation
            )?,
            crate::domain::DomainKind::Real | crate::domain::DomainKind::Complex
        ) {
            return Err(Error::new(
                ErrorKind::Domain,
                "numerical factorization requires Real or Complex coefficients; request an explicit conversion for other source domains",
            ));
        }
        Ok(PreparedFactorization {
            snapshot,
            maximum_iterations: self.maximum_iterations,
            algorithm: PhantomData,
        })
    }
    /// Initializes and factorizes one independent matrix realization.
    pub fn instantiate(
        &self,
        environment: &crate::execution::ExecutionContext,
    ) -> Result<FactorizationState<A>> {
        self.prepare(environment)?.instantiate()
    }
}
impl<A: FactorizationAlgorithm> PreparedFactorization<A> {
    /// Borrows selected source and dependency bindings without filling values.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        &self.snapshot.report
    }
    /// Factorizes an independent launch; repeated solves subsequently reuse these factors.
    pub fn instantiate(&self) -> Result<FactorizationState<A>> {
        let snapshot = self.snapshot.instantiate()?;
        let metadata = FactorMetadata {
            source: self.snapshot.metadata.clone(),
            method: method::<A>(),
            maximum_iterations: self.maximum_iterations,
        };
        // The metadata from the materialized owner, including its iteration bound, is authoritative.
        let instance = snapshot
            .derive(metadata, |_context, value| {
                Ok(value.storage.run_snapshot::<FactorValue>()?.clone())
            })
            .map_err(execution_error)?;
        let metadata = instance.metadata();
        Ok(FactorizationState {
            instance,
            metadata,
            algorithm: PhantomData,
        })
    }
}
impl<A: FactorizationAlgorithm> FactorizationState<A> {
    fn from_tensor(source: &TensorState, maximum_iterations: usize) -> Result<Self> {
        Self::from_tensor_with_workspace(source, maximum_iterations, false)
    }
    pub(in crate::algorithm) fn from_tensor_with_workspace(
        source: &TensorState,
        maximum_iterations: usize,
        dense_workspace: bool,
    ) -> Result<Self> {
        let requirement = super::super::workspace::estimate(
            source.bound_metadata(),
            method::<A>(),
            dense_workspace,
        )?;
        super::super::workspace::require_choice(&requirement)?;
        let metadata = FactorMetadata {
            source: source.bound_metadata().clone(),
            method: method::<A>(),
            maximum_iterations,
        };
        let expected = metadata.clone();
        let instance = source
            .instance()?
            .derive(metadata.clone(), move |context, source| {
                backend::factorize(context, source, &expected)
            })
            .map_err(execution_error)?;
        Ok(Self {
            instance,
            metadata,
            algorithm: PhantomData,
        })
    }
    /// Reports the one numerical representation retained for the factor lifetime.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.source.representation
    }
    /// Borrows the original operator's row and column index sets.
    pub fn source_axes(&self) -> &[Axis] {
        &self.metadata.source.axes
    }
    /// Reports discrete rank and algorithm diagnostics without transferring a matrix.
    pub fn diagnostics(&self) -> Result<FactorSummary> {
        self.instance.observe().map_err(execution_error)
    }
    pub(super) fn component(
        &self,
        piece: Piece,
        axes: Vec<Axis>,
        real_component: bool,
    ) -> Result<TensorState> {
        crate::domain::validate_axes(&axes)?;
        let source = self.metadata.source.representation;
        let representation = if real_component {
            if source == "f64"
                || source == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
            {
                "f64"
            } else {
                "f32"
            }
        } else {
            source
        };
        let metadata = ObjectMetadata {
            storage: crate::object::Storage::Dense,
            axes: Arc::from(axes),
            representation,
            integer_bounds: None,
        };
        let output = metadata.clone();
        let instance = self
            .instance
            .derive(metadata, move |context, factor| {
                backend::component(context, factor, piece, &output)
            })
            .map_err(execution_error)?;
        Ok(TensorState::from_instance(instance))
    }
    pub(super) fn solve<R: InitializedLinearSystemRightHandSide>(
        &self,
        right: &R,
        least_squares: bool,
    ) -> Result<R> {
        let right = right.rhs_tensor();
        let axes = self.source_axes();
        let output_axes = solution_axes(axes, right.axes(), !least_squares)?;
        if self.representation_name() != right.representation_name() {
            return Err(Error::new(
                ErrorKind::Representation,
                "right-hand side precision differs from retained factors; convert explicitly",
            ));
        }
        if method::<A>() == Method::Qr && axes[0].len() < axes[1].len() {
            return Err(Error::new(
                ErrorKind::Domain,
                "underdetermined least squares requires SVD",
            ));
        }
        let metadata = ObjectMetadata {
            storage: crate::object::Storage::Dense,
            axes: output_axes.into(),
            representation: self.representation_name(),
            integer_bounds: None,
        };
        let output = metadata.clone();
        let instance = self
            .instance
            .derive_with(
                &*right.instance()?,
                metadata,
                move |context, factor, right| {
                    backend::solve(context, factor, right, &output, least_squares)
                },
            )
            .map_err(execution_error)?;
        R::solution(TensorState::from_instance(instance))
    }
}

impl ResultWriter<&Matrix, NewObject> {
    /// Describes lu factorization without filling or decomposing values.
    pub fn lu_factorization(self) -> Result<Factorization<PivotedLu>> {
        Factorization::new(self.source)
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Executes lu factorization through compute admission and retains reusable factors.
    pub fn lu_factorization(self) -> Result<FactorizationState<PivotedLu>> {
        let definition = Matrix::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<PivotedLu>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl ResultWriter<&Matrix, NewObject> {
    /// Describes qr factorization without filling or decomposing values.
    pub fn qr_factorization(self) -> Result<Factorization<HouseholderQr>> {
        Factorization::new(self.source)
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Executes qr factorization through compute admission and retains reusable factors.
    pub fn qr_factorization(self) -> Result<FactorizationState<HouseholderQr>> {
        let definition = Matrix::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<HouseholderQr>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl ResultWriter<&Matrix, NewObject> {
    /// Describes cholesky factorization without filling or decomposing values.
    pub fn cholesky_factorization(self) -> Result<Factorization<CholeskyFactorization>> {
        Factorization::new(self.source)
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Executes cholesky factorization through compute admission and retains reusable factors.
    pub fn cholesky_factorization(self) -> Result<FactorizationState<CholeskyFactorization>> {
        let definition = Matrix::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<CholeskyFactorization>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl ResultWriter<&Matrix, NewObject> {
    /// Describes singular value decomposition without filling or decomposing values.
    pub fn singular_value_decomposition(self) -> Result<Factorization<SingularValueDecomposition>> {
        Factorization::new(self.source)
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Executes singular value decomposition through compute admission and retains reusable factors.
    pub fn singular_value_decomposition(
        self,
    ) -> Result<FactorizationState<SingularValueDecomposition>> {
        let definition = Matrix::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<SingularValueDecomposition>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl ResultWriter<&Matrix, NewObject> {
    /// Describes hermitian eigendecomposition without filling or decomposing values.
    pub fn hermitian_eigendecomposition(
        self,
    ) -> Result<Factorization<HermitianEigendecomposition>> {
        Factorization::new(self.source)
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Executes hermitian eigendecomposition through compute admission and retains reusable factors.
    pub fn hermitian_eigendecomposition(
        self,
    ) -> Result<FactorizationState<HermitianEigendecomposition>> {
        let definition = Matrix::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<HermitianEigendecomposition>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl ResultWriter<&Matrix, NewObject> {
    /// Describes schur decomposition without filling or decomposing values.
    pub fn schur_decomposition(self) -> Result<Factorization<SchurDecomposition>> {
        Factorization::new(self.source)
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Executes schur decomposition through compute admission and retains reusable factors.
    pub fn schur_decomposition(self) -> Result<FactorizationState<SchurDecomposition>> {
        let definition = Matrix::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<SchurDecomposition>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<A: LinearSystemSolver> ResultWriter<&FactorizationState<A>, NewObject> {
    /// Reuses retained factors for linear solve; rank or residual failures report an error.
    pub fn linear_solve<R: InitializedLinearSystemRightHandSide>(self, right: &R) -> Result<R> {
        self.source.solve(right, false)
    }
}
impl<A: LinearSystemSolver> ResultWriter<&FactorizationState<A>, &mut MatrixState> {
    /// Writes a verified linear solve solution into a compatible existing owner.
    pub fn linear_solve(self, right: &MatrixState) -> Result<()> {
        let result = self.source.solve(right, false)?;
        self.destination.assign_state(&result)
    }
}

impl<A: LeastSquaresSolver> ResultWriter<&FactorizationState<A>, NewObject> {
    /// Reuses retained factors for least squares; rank or residual failures report an error.
    pub fn least_squares<R: InitializedLinearSystemRightHandSide>(self, right: &R) -> Result<R> {
        self.source.solve(right, true)
    }
}
impl<A: LeastSquaresSolver> ResultWriter<&FactorizationState<A>, &mut MatrixState> {
    /// Writes a verified least squares solution into a compatible existing owner.
    pub fn least_squares(self, right: &MatrixState) -> Result<()> {
        let result = self.source.solve(right, true)?;
        self.destination.assign_state(&result)
    }
}

pub(super) fn internal_axis(name: &str, length: usize, other: &Axis) -> Result<Axis> {
    let mut name = name.to_owned();
    while Some(name.as_str()) == other.name() {
        name.push('_');
    }
    Axis::with_length(length).and_then(|declared_axis| declared_axis.with_name(&name))
}

impl ResultWriter<&FactorizationState<PivotedLu>, NewObject> {
    /// Copies the lower triangular factor with its mathematical index relationships preserved.
    pub fn lower_triangular_factor(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let m = source[0].len();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component(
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

impl ResultWriter<&FactorizationState<PivotedLu>, NewObject> {
    /// Copies the upper triangular factor with its mathematical index relationships preserved.
    pub fn upper_triangular_factor(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component(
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

impl ResultWriter<&FactorizationState<PivotedLu>, NewObject> {
    /// Copies the row permutation with its mathematical index relationships preserved.
    pub fn row_permutation(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let m = source[0].len();
        MatrixState::from_tensor_state(self.source.component(
            Piece::RowPermutation,
            vec![
                internal_axis("pivot_row", m, &source[0])?,
                source[0].clone(),
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<PivotedLu>, NewObject> {
    /// Copies the column permutation with its mathematical index relationships preserved.
    pub fn column_permutation(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component(
            Piece::ColumnPermutation,
            vec![
                source[1].clone(),
                internal_axis("pivot_column", n, &source[1])?,
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<HouseholderQr>, NewObject> {
    /// Copies the orthogonal factor with its mathematical index relationships preserved.
    pub fn orthonormal_column_factor(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component(
            Piece::OrthonormalColumns,
            vec![
                source[0].clone(),
                internal_axis("factor_column", k, &source[0])?,
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<HouseholderQr>, NewObject> {
    /// Copies the upper triangular factor with its mathematical index relationships preserved.
    pub fn upper_triangular_factor(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component(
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

impl ResultWriter<&FactorizationState<HouseholderQr>, NewObject> {
    /// Copies the column permutation with its mathematical index relationships preserved.
    pub fn column_permutation(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component(
            Piece::ColumnPermutation,
            vec![
                source[1].clone(),
                internal_axis("pivot_column", n, &source[1])?,
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<CholeskyFactorization>, NewObject> {
    /// Copies the lower triangular factor with its mathematical index relationships preserved.
    pub fn lower_triangular_factor(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        MatrixState::from_tensor_state(self.source.component(
            Piece::Lower,
            source.to_vec(),
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<SingularValueDecomposition>, NewObject> {
    /// Copies the left singular vectors with its mathematical index relationships preserved.
    pub fn left_singular_vectors(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component(
            Piece::LeftSingular,
            vec![
                source[0].clone(),
                internal_axis("singular_column", k, &source[0])?,
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<SingularValueDecomposition>, NewObject> {
    /// Copies the right singular vectors adjoint with its mathematical index relationships preserved.
    pub fn right_singular_vectors_adjoint(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component(
            Piece::RightSingularAdjoint,
            vec![
                internal_axis("singular_row", k, &source[1])?,
                source[1].clone(),
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<HermitianEigendecomposition>, NewObject> {
    /// Copies the eigenvectors with its mathematical index relationships preserved.
    pub fn eigenvectors(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component(
            Piece::Eigenvectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<SchurDecomposition>, NewObject> {
    /// Copies the schur vectors with its mathematical index relationships preserved.
    pub fn schur_vectors(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component(
            Piece::SchurVectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
}

impl ResultWriter<&FactorizationState<SchurDecomposition>, NewObject> {
    /// Copies the schur form with its mathematical index relationships preserved.
    pub fn schur_form(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component(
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

impl
    ResultWriter<
        &FactorizationState<SingularValueDecomposition>,
        crate::destination::CodomainDestination<NewObject, Real>,
    >
{
    /// Copies real singular values in the source's unchanged component precision.
    pub fn singular_values(self) -> Result<VectorState> {
        let axes = self.source.source_axes();
        let length = axes[0].len().min(axes[1].len());
        VectorState::from_tensor_state(self.source.component(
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
        &FactorizationState<HermitianEigendecomposition>,
        crate::destination::CodomainDestination<NewObject, Real>,
    >
{
    /// Copies real eigenvalues in the source's unchanged component precision.
    pub fn eigenvalues(self) -> Result<VectorState> {
        let axes = self.source.source_axes();
        let length = axes[0].len().min(axes[1].len());
        VectorState::from_tensor_state(self.source.component(
            Piece::Eigenvalues,
            vec![
                    Axis::with_length(length)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            true,
        )?)
    }
}

impl<A: FactorizationAlgorithm> Factorization<A> {
    /// Shared definition lowering retains RHS role and does no numerical filling.
    pub(super) fn solution_definition<R: LinearSystemRightHandSide>(
        &self,
        right: &R,
        least_squares: bool,
    ) -> Result<R> {
        let source = &self.source;
        let right = right.rhs_tensor();
        let axes = solution_axes(source.axes(), right.axes(), !least_squares)?;
        if method::<A>() == Method::Qr && source.row_axis().len() < source.column_axis().len() {
            return Err(Error::new(
                ErrorKind::Domain,
                "underdetermined least squares requires SVD",
            ));
        }
        let definition = crate::object::InferredDefinition::primitive(
            axes.into(),
            vec![
                crate::preparation::CapturedObject::new(self.definition.clone()),
                crate::execution::object::Sealed::capture(right),
            ],
            backend::FactorSolvePrimitive { least_squares },
        )?;
        R::solution(crate::tensor::Tensor::from_definition(definition))
    }
}
impl<A: LinearSystemSolver> ResultWriter<&Factorization<A>, NewObject> {
    /// Defines a vector or multiple-column solve, retaining the RHS mathematical role.
    pub fn linear_solve<R: LinearSystemRightHandSide>(self, right: &R) -> Result<R> {
        self.source.solution_definition(right, false)
    }
}
impl<A: LeastSquaresSolver> ResultWriter<&Factorization<A>, NewObject> {
    /// Defines vector or multiple-column least squares in the shared graph.
    pub fn least_squares<R: LinearSystemRightHandSide>(self, right: &R) -> Result<R> {
        self.source.solution_definition(right, true)
    }
}

algorithm!(
    GeneralEigendecomposition,
    Eigen,
    "General complex eigenpairs from Schur form; defective eigenspaces report an error."
);
impl
    ResultWriter<
        &Matrix,
        crate::destination::CodomainDestination<NewObject, crate::domain::Complex>,
    >
{
    /// Describes general eigenpairs in Complex, preserving the original real component width.
    pub fn eigendecomposition(self) -> Result<Factorization<GeneralEigendecomposition>> {
        let definition = crate::object::InferredDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![crate::execution::object::Sealed::capture(self.source)],
            crate::preparation::DomainInclusion::new::<crate::domain::Complex>()?,
        )?;
        let matrix = Matrix::from_tensor(&crate::tensor::Tensor::from_definition(definition))?;
        Factorization::new(&matrix)
    }
}
impl
    ResultWriter<
        &MatrixState,
        crate::destination::CodomainDestination<NewObject, crate::domain::Complex>,
    >
{
    /// Computes general complex eigenpairs without exposing a backend or transfer operation.
    pub fn eigendecomposition(self) -> Result<FactorizationState<GeneralEigendecomposition>> {
        general_eigen_state(self.source, false)
    }
}
pub(in crate::algorithm::linear_algebra) fn general_eigen_state(
    source: &MatrixState,
    dense_workspace: bool,
) -> Result<FactorizationState<GeneralEigendecomposition>> {
    let mut metadata = source.as_tensor().bound_metadata().clone();
    metadata.representation = if metadata.representation == "f64"
        || metadata.representation == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
    {
        std::any::type_name::<crate::scalar::ComplexValue<f64>>()
    } else {
        std::any::type_name::<crate::scalar::ComplexValue<f32>>()
    };
    let instance = crate::preparation::ready_unary(
        &*source.as_tensor().instance()?,
        source.as_tensor().bound_metadata(),
        metadata,
        crate::preparation::DomainInclusion::new::<crate::domain::Complex>()?,
    )?;
    let embedded = TensorState::from_instance(instance);
    if embedded.axes()[0].index_set() != embedded.axes()[1].index_set() {
        return Err(Error::new(
            ErrorKind::Indices,
            "general eigenproblem requires identical row and column index sets",
        ));
    }
    FactorizationState::from_tensor_with_workspace(&embedded, 10_000, dense_workspace)
}
impl ResultWriter<&FactorizationState<GeneralEigendecomposition>, NewObject> {
    /// Copies the right eigenvectors in Schur diagonal order; phase and degenerate bases are not unique.
    pub fn eigenvectors(self) -> Result<MatrixState> {
        let source = self.source.source_axes();
        let n = source[0].len();
        MatrixState::from_tensor_state(self.source.component(
            Piece::Eigenvectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
    /// Copies complex eigenvalues in the same order as eigenvector columns.
    pub fn eigenvalues(self) -> Result<VectorState> {
        let n = self.source.source_axes()[0].len();
        VectorState::from_tensor_state(self.source.component(
            Piece::Eigenvalues,
            vec![
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            false,
        )?)
    }
}

impl<A: FactorizationAlgorithm> Factorization<A> {
    /// Factorizes this existing object once; failed initialization publishes no factors.
    pub fn materialize(&mut self, context: &crate::execution::ExecutionContext) -> Result<()> {
        crate::execution::materialize_object(self, context)
    }
    /// Reports diagnostics of this materialized factorization.
    pub fn diagnostics(&self) -> Result<FactorSummary> {
        crate::execution::with_object_state(self, FactorizationState::diagnostics)
    }
}

impl<A: FactorizationAlgorithm> crate::execution::MaterializationRole for Factorization<A> {
    type State = FactorizationState<A>;
    fn materialization_definition(&self) -> &crate::object::InferredDefinition {
        &self.definition
    }
    fn initialize_object(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::ReadyObject> {
        let prepared = self.prepare(context)?;
        let report = prepared.binding_report();
        let binding = report.objects[report.outputs[0]].clone();
        let state = prepared.instantiate()?;
        fn observation<A: FactorizationAlgorithm>(
            _: &FactorizationState<A>,
        ) -> Result<crate::preparation::value::NativeObservation> {
            Err(Error::new(
                ErrorKind::Domain,
                "factorizations expose diagnostics and explicit factor operations, not a tensor observation",
            ))
        }
        Ok(crate::execution::ReadyObject::new(
            state,
            binding,
            observation::<A>,
        ))
    }
}
