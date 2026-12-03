//! Reusable CPU factors with representation-independent definitions and explicit result destinations.
mod ownership;
use super::backend::{self, FactorMetadata, FactorValue, Method, Piece};
use super::right_hand_side::{
    InitializedLinearSystemRightHandSide, LinearSystemRightHandSide, solution_axes,
};
use crate::tensor::{Matrix, MatrixState, PreparedTensor, TensorState, VectorState};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, FieldDomain, Real},
    preparation::{execution_error, value::ObjectMetadata},
};
pub use backend::FactorSummary;
use std::{marker::PhantomData, sync::Arc};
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
fn method<A: FactorizationAlgorithm>() -> Method {
    A::METHOD
}
/// Deferred decomposition: source values are not filled until initialization.
#[derive(Clone)]
pub struct Factorization<D: FieldDomain, A: FactorizationAlgorithm> {
    source: Matrix<D>,
    maximum_iterations: usize,
    algorithm: PhantomData<A>,
}
/// Reusable binding and algorithm selection; preparing never factorizes a matrix.
pub struct PreparedFactorization<D: FieldDomain, A: FactorizationAlgorithm> {
    source: PreparedTensor<D>,
    maximum_iterations: usize,
    algorithm: PhantomData<A>,
}
/// Independent reusable numerical factors in one fixed scalar representation.
pub struct FactorizationState<D: FieldDomain, A: FactorizationAlgorithm> {
    instance: staged_compute::Instance<FactorValue>,
    metadata: FactorMetadata,
    domain: PhantomData<(D, A)>,
}
fn validate<D: FieldDomain, A: FactorizationAlgorithm>(source: &Matrix<D>) -> Result<()> {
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
impl<D: FieldDomain, A: FactorizationAlgorithm> Factorization<D, A> {
    /// Adds a first-binding precision requirement without filling or casting the operator.
    pub fn with_representation<R: crate::scalar::Representation<Domain = D>>(
        mut self,
    ) -> Result<Self> {
        self.source = self.source.with_representation::<R>()?;
        Ok(self)
    }
    fn new(source: &Matrix<D>) -> Result<Self> {
        validate::<D, A>(source)?;
        Ok(Self {
            source: source.clone(),
            maximum_iterations: 10_000,
            algorithm: PhantomData,
        })
    }
    /// Bounds iterative SVD/eigen/Schur work; zero is rejected rather than meaning unlimited work.
    pub fn with_maximum_iterations(mut self, limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(Error::new(
                ErrorKind::Domain,
                "iteration limit must be positive",
            ));
        }
        self.maximum_iterations = limit;
        Ok(self)
    }
    /// Fixes source representation and algorithm without allocating numerical factors.
    pub fn prepare(
        &self,
        environment: &crate::execution::ExecutionContext,
    ) -> Result<PreparedFactorization<D, A>> {
        let source = self.source.as_tensor().prepare(environment)?;
        let report = source.binding_report();
        if report.objects[report.outputs[0]].storage != "dense" {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense factorization requires an explicit independent copy into dense storage",
            ));
        }
        Ok(PreparedFactorization {
            source,
            maximum_iterations: self.maximum_iterations,
            algorithm: PhantomData,
        })
    }
    /// Initializes and factorizes one independent matrix realization.
    pub fn initialize(
        &self,
        environment: &crate::execution::ExecutionContext,
    ) -> Result<FactorizationState<D, A>> {
        self.prepare(environment)?.initialize()
    }
}
impl<D: FieldDomain, A: FactorizationAlgorithm> PreparedFactorization<D, A> {
    /// Borrows selected source and dependency bindings without filling values.
    pub fn binding_report(&self) -> &crate::tensor::BindingReport {
        self.source.binding_report()
    }
    /// Factorizes an independent launch; repeated solves subsequently reuse these factors.
    pub fn initialize(&self) -> Result<FactorizationState<D, A>> {
        FactorizationState::from_tensor(&self.source.initialize()?, self.maximum_iterations)
    }
}
impl<D: FieldDomain, A: FactorizationAlgorithm> FactorizationState<D, A> {
    fn from_tensor(source: &TensorState<D>, maximum_iterations: usize) -> Result<Self> {
        if source.storage() != crate::tensor::Storage::Dense {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense factorization requires an explicit independent copy into dense storage",
            ));
        }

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
            domain: PhantomData,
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
    fn component<E: crate::domain::Domain>(
        &self,
        piece: Piece,
        axes: Vec<Axis>,
        real_component: bool,
    ) -> Result<TensorState<E>> {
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
    fn solve<R: InitializedLinearSystemRightHandSide<D>>(
        &self,
        right: &R,
        least_squares: bool,
    ) -> Result<R> {
        let right = right.rhs_tensor();
        if right.storage() != crate::tensor::Storage::Dense {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense factor solve requires an explicit dense right-hand side",
            ));
        }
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

impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
    /// Describes lu factorization without filling or decomposing values.
    pub fn lu_factorization(self) -> Result<Factorization<D, PivotedLu>> {
        Factorization::new(self.source)
    }
}
impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Executes lu factorization through compute admission and retains reusable factors.
    pub fn lu_factorization(self) -> Result<FactorizationState<D, PivotedLu>> {
        let definition = Matrix::<D>::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<D, PivotedLu>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
    /// Describes qr factorization without filling or decomposing values.
    pub fn qr_factorization(self) -> Result<Factorization<D, HouseholderQr>> {
        Factorization::new(self.source)
    }
}
impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Executes qr factorization through compute admission and retains reusable factors.
    pub fn qr_factorization(self) -> Result<FactorizationState<D, HouseholderQr>> {
        let definition = Matrix::<D>::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<D, HouseholderQr>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
    /// Describes cholesky factorization without filling or decomposing values.
    pub fn cholesky_factorization(self) -> Result<Factorization<D, CholeskyFactorization>> {
        Factorization::new(self.source)
    }
}
impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Executes cholesky factorization through compute admission and retains reusable factors.
    pub fn cholesky_factorization(self) -> Result<FactorizationState<D, CholeskyFactorization>> {
        let definition = Matrix::<D>::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<D, CholeskyFactorization>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
    /// Describes singular value decomposition without filling or decomposing values.
    pub fn singular_value_decomposition(
        self,
    ) -> Result<Factorization<D, SingularValueDecomposition>> {
        Factorization::new(self.source)
    }
}
impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Executes singular value decomposition through compute admission and retains reusable factors.
    pub fn singular_value_decomposition(
        self,
    ) -> Result<FactorizationState<D, SingularValueDecomposition>> {
        let definition = Matrix::<D>::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<D, SingularValueDecomposition>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
    /// Describes hermitian eigendecomposition without filling or decomposing values.
    pub fn hermitian_eigendecomposition(
        self,
    ) -> Result<Factorization<D, HermitianEigendecomposition>> {
        Factorization::new(self.source)
    }
}
impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Executes hermitian eigendecomposition through compute admission and retains reusable factors.
    pub fn hermitian_eigendecomposition(
        self,
    ) -> Result<FactorizationState<D, HermitianEigendecomposition>> {
        let definition = Matrix::<D>::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<D, HermitianEigendecomposition>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
    /// Describes schur decomposition without filling or decomposing values.
    pub fn schur_decomposition(self) -> Result<Factorization<D, SchurDecomposition>> {
        Factorization::new(self.source)
    }
}
impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Executes schur decomposition through compute admission and retains reusable factors.
    pub fn schur_decomposition(self) -> Result<FactorizationState<D, SchurDecomposition>> {
        let definition = Matrix::<D>::from_initializer(
            self.source.row_axis().clone(),
            self.source.column_axis().clone(),
            crate::initialization::zeros(),
        )?;
        validate::<D, SchurDecomposition>(&definition)?;
        FactorizationState::from_tensor(self.source.as_tensor(), 10_000)
    }
}

impl<D: FieldDomain, A: LinearSystemSolver> ResultWriter<&FactorizationState<D, A>, NewObject> {
    /// Reuses retained factors for linear solve; rank or residual failures report an error.
    pub fn linear_solve<R: InitializedLinearSystemRightHandSide<D>>(self, right: &R) -> Result<R> {
        self.source.solve(right, false)
    }
}
impl<D: FieldDomain, A: LinearSystemSolver>
    ResultWriter<&FactorizationState<D, A>, &mut MatrixState<D>>
{
    /// Writes a verified linear solve solution into a compatible existing owner.
    pub fn linear_solve(self, right: &MatrixState<D>) -> Result<()> {
        let result = self.source.solve(right, false)?;
        self.destination.assign_state(&result)
    }
}

impl<D: FieldDomain, A: LeastSquaresSolver> ResultWriter<&FactorizationState<D, A>, NewObject> {
    /// Reuses retained factors for least squares; rank or residual failures report an error.
    pub fn least_squares<R: InitializedLinearSystemRightHandSide<D>>(self, right: &R) -> Result<R> {
        self.source.solve(right, true)
    }
}
impl<D: FieldDomain, A: LeastSquaresSolver>
    ResultWriter<&FactorizationState<D, A>, &mut MatrixState<D>>
{
    /// Writes a verified least squares solution into a compatible existing owner.
    pub fn least_squares(self, right: &MatrixState<D>) -> Result<()> {
        let result = self.source.solve(right, true)?;
        self.destination.assign_state(&result)
    }
}

fn internal_axis(name: &str, length: usize, other: &Axis) -> Result<Axis> {
    let mut name = name.to_owned();
    while Some(name.as_str()) == other.name() {
        name.push('_');
    }
    Axis::with_length(length).and_then(|declared_axis| declared_axis.with_name(&name))
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, PivotedLu>, NewObject> {
    /// Copies the lower triangular factor with its mathematical index relationships preserved.
    pub fn lower_triangular_factor(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let m = source[0].len();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component::<D>(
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

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, PivotedLu>, NewObject> {
    /// Copies the upper triangular factor with its mathematical index relationships preserved.
    pub fn upper_triangular_factor(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component::<D>(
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

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, PivotedLu>, NewObject> {
    /// Copies the row permutation with its mathematical index relationships preserved.
    pub fn row_permutation(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let m = source[0].len();
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::RowPermutation,
            vec![
                internal_axis("pivot_row", m, &source[0])?,
                source[0].clone(),
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, PivotedLu>, NewObject> {
    /// Copies the column permutation with its mathematical index relationships preserved.
    pub fn column_permutation(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::ColumnPermutation,
            vec![
                source[1].clone(),
                internal_axis("pivot_column", n, &source[1])?,
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, HouseholderQr>, NewObject> {
    /// Copies the orthogonal factor with its mathematical index relationships preserved.
    pub fn orthonormal_column_factor(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::OrthonormalColumns,
            vec![
                source[0].clone(),
                internal_axis("factor_column", k, &source[0])?,
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, HouseholderQr>, NewObject> {
    /// Copies the upper triangular factor with its mathematical index relationships preserved.
    pub fn upper_triangular_factor(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component::<D>(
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

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, HouseholderQr>, NewObject> {
    /// Copies the column permutation with its mathematical index relationships preserved.
    pub fn column_permutation(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::ColumnPermutation,
            vec![
                source[1].clone(),
                internal_axis("pivot_column", n, &source[1])?,
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, CholeskyFactorization>, NewObject> {
    /// Copies the lower triangular factor with its mathematical index relationships preserved.
    pub fn lower_triangular_factor(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::Lower,
            source.to_vec(),
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, SingularValueDecomposition>, NewObject> {
    /// Copies the left singular vectors with its mathematical index relationships preserved.
    pub fn left_singular_vectors(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::LeftSingular,
            vec![
                source[0].clone(),
                internal_axis("singular_column", k, &source[0])?,
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, SingularValueDecomposition>, NewObject> {
    /// Copies the right singular vectors adjoint with its mathematical index relationships preserved.
    pub fn right_singular_vectors_adjoint(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let k = source[0].len().min(source[1].len());
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::RightSingularAdjoint,
            vec![
                internal_axis("singular_row", k, &source[1])?,
                source[1].clone(),
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, HermitianEigendecomposition>, NewObject> {
    /// Copies the eigenvectors with its mathematical index relationships preserved.
    pub fn eigenvectors(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::Eigenvectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, SchurDecomposition>, NewObject> {
    /// Copies the schur vectors with its mathematical index relationships preserved.
    pub fn schur_vectors(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component::<D>(
            Piece::SchurVectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
}

impl<D: FieldDomain> ResultWriter<&FactorizationState<D, SchurDecomposition>, NewObject> {
    /// Copies the schur form with its mathematical index relationships preserved.
    pub fn schur_form(self) -> Result<MatrixState<D>> {
        let source = self.source.source_axes();
        let n = source[1].len();
        MatrixState::from_tensor_state(self.source.component::<D>(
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

impl<D: FieldDomain>
    ResultWriter<
        &FactorizationState<D, SingularValueDecomposition>,
        crate::destination::CodomainDestination<NewObject, Real>,
    >
{
    /// Copies real singular values in the source's unchanged component precision.
    pub fn singular_values(self) -> Result<VectorState<Real>> {
        let axes = self.source.source_axes();
        let length = axes[0].len().min(axes[1].len());
        VectorState::from_tensor_state(self.source.component::<Real>(
            Piece::SingularValues,
            vec![
                    Axis::with_length(length)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            true,
        )?)
    }
}

impl<D: FieldDomain>
    ResultWriter<
        &FactorizationState<D, HermitianEigendecomposition>,
        crate::destination::CodomainDestination<NewObject, Real>,
    >
{
    /// Copies real eigenvalues in the source's unchanged component precision.
    pub fn eigenvalues(self) -> Result<VectorState<Real>> {
        let axes = self.source.source_axes();
        let length = axes[0].len().min(axes[1].len());
        VectorState::from_tensor_state(self.source.component::<Real>(
            Piece::Eigenvalues,
            vec![
                    Axis::with_length(length)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            true,
        )?)
    }
}

impl<D: FieldDomain, A: FactorizationAlgorithm> Factorization<D, A> {
    /// Shared definition lowering retains RHS role and does no numerical filling.
    fn solution_definition<R: LinearSystemRightHandSide<D>>(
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
        let definition = crate::object::ObjectDefinition::primitive(
            axes.into(),
            vec![
                crate::execution::object::Sealed::capture(source),
                crate::execution::object::Sealed::capture(right),
            ],
            backend::SolvePrimitive {
                method: method::<A>(),
                maximum_iterations: self.maximum_iterations,
                least_squares,
            },
        )?;
        R::solution(crate::tensor::Tensor::from_definition(definition))
    }
}
impl<D: FieldDomain, A: LinearSystemSolver> ResultWriter<&Factorization<D, A>, NewObject> {
    /// Defines a vector or multiple-column solve, retaining the RHS mathematical role.
    pub fn linear_solve<R: LinearSystemRightHandSide<D>>(self, right: &R) -> Result<R> {
        self.source.solution_definition(right, false)
    }
}
impl<D: FieldDomain, A: LeastSquaresSolver> ResultWriter<&Factorization<D, A>, NewObject> {
    /// Defines vector or multiple-column least squares in the shared graph.
    pub fn least_squares<R: LinearSystemRightHandSide<D>>(self, right: &R) -> Result<R> {
        self.source.solution_definition(right, true)
    }
}

algorithm!(
    GeneralEigendecomposition,
    Eigen,
    "General complex eigenpairs from Schur form; defective eigenspaces report an error."
);
impl<D: FieldDomain>
    ResultWriter<
        &Matrix<D>,
        crate::destination::CodomainDestination<NewObject, crate::domain::Complex>,
    >
{
    /// Describes general eigenpairs in Complex, preserving the original real component width.
    pub fn eigendecomposition(
        self,
    ) -> Result<Factorization<crate::domain::Complex, GeneralEigendecomposition>> {
        let definition = crate::object::ObjectDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![crate::execution::object::Sealed::capture(self.source)],
            crate::preparation::DomainEmbedding::<D, crate::domain::Complex>::new(),
        )?;
        let matrix = Matrix::from_tensor(&crate::tensor::Tensor::from_definition(definition))?;
        Factorization::new(&matrix)
    }
}
impl<D: FieldDomain>
    ResultWriter<
        &MatrixState<D>,
        crate::destination::CodomainDestination<NewObject, crate::domain::Complex>,
    >
{
    /// Computes general complex eigenpairs without exposing a backend or transfer operation.
    pub fn eigendecomposition(
        self,
    ) -> Result<FactorizationState<crate::domain::Complex, GeneralEigendecomposition>> {
        let mut metadata = self.source.as_tensor().bound_metadata().clone();
        metadata.representation = if metadata.representation == "f64"
            || metadata.representation == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
        {
            std::any::type_name::<crate::scalar::ComplexValue<f64>>()
        } else {
            std::any::type_name::<crate::scalar::ComplexValue<f32>>()
        };
        let instance = crate::preparation::ready_unary(
            &*self.source.as_tensor().instance()?,
            self.source.as_tensor().bound_metadata(),
            metadata,
            crate::preparation::DomainEmbedding::<D, crate::domain::Complex>::new(),
        )?;
        let embedded = TensorState::<crate::domain::Complex>::from_instance(instance);
        if embedded.axes()[0].index_set() != embedded.axes()[1].index_set() {
            return Err(Error::new(
                ErrorKind::Indices,
                "general eigenproblem requires identical row and column index sets",
            ));
        }
        FactorizationState::from_tensor(&embedded, 10_000)
    }
}
impl
    ResultWriter<&FactorizationState<crate::domain::Complex, GeneralEigendecomposition>, NewObject>
{
    /// Copies the right eigenvectors in Schur diagonal order; phase and degenerate bases are not unique.
    pub fn eigenvectors(self) -> Result<MatrixState<crate::domain::Complex>> {
        let source = self.source.source_axes();
        let n = source[0].len();
        MatrixState::from_tensor_state(self.source.component::<crate::domain::Complex>(
            Piece::Eigenvectors,
            vec![
                source[0].clone(),
                internal_axis("spectral_column", n, &source[0])?,
            ],
            false,
        )?)
    }
    /// Copies complex eigenvalues in the same order as eigenvector columns.
    pub fn eigenvalues(self) -> Result<VectorState<crate::domain::Complex>> {
        let n = self.source.source_axes()[0].len();
        VectorState::from_tensor_state(self.source.component::<crate::domain::Complex>(
            Piece::Eigenvalues,
            vec![
                    Axis::with_length(n)
                        .and_then(|declared_axis| declared_axis.with_name("spectral_index"))?,
                ],
            false,
        )?)
    }
}
