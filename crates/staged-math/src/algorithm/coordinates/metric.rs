//! Metrics are explicit geometry on a coordinate space, independent of basis and numerical precision.
use super::LinearMap;
use crate::{
    Result,
    algorithm::linear_algebra::MetricValidation,
    domain::FieldDomain,
    execution::ExecutionContext,
    scalar::Representation,
    structure::CoordinateSpace,
    tensor::{Matrix, MatrixState, PreparedMatrix},
};
use std::sync::OnceLock;

/// A Real symmetric or Complex Hermitian nondegenerate form on one ordered space.
/// Indefinite forms permit pairings; ordinary norms require positive definiteness.
#[derive(Clone, Debug)]
pub struct MetricTensor {
    pub(super) space: CoordinateSpace,
    pub(super) coefficients: Matrix,
    pub(super) verified: Matrix,
    pub(super) positive: Matrix,
    pub(super) dense_workspace: bool,
}
/// First-bound validation plan; no coefficients or factors are filled during preparation.
pub struct PreparedMetricTensor {
    space: CoordinateSpace,
    coefficients: PreparedMatrix,
    dense_workspace: bool,
}
/// Immutable certified coefficients in one concrete representation, with lazy positive certification.
pub struct MetricTensorState {
    pub(super) space: CoordinateSpace,
    pub(super) coefficients: MatrixState,
    positive: OnceLock<()>,
    pub(super) dense_workspace: bool,
}
impl MetricTensor {
    /// Declares geometry without choosing a metric value, representation or implicit default.
    pub fn declare(space: CoordinateSpace) -> Result<Self> {
        let coefficients = LinearMap::declare(space.clone(), space.clone())?
            .coefficients()
            .clone();
        Self::from_coefficients(space, coefficients, false)
    }
    /// Composes certification around one authoritative input definition.
    pub(super) fn from_coefficients(
        space: CoordinateSpace,
        coefficients: Matrix,
        dense_workspace: bool,
    ) -> Result<Self> {
        crate::domain::compatible_axes(
            &[
                space.coordinate_axis().clone(),
                space.coordinate_axis().clone(),
            ],
            coefficients.axes(),
        )?;
        let verified = validation(&coefficients, false, dense_workspace)?;
        let positive = validation(&coefficients, true, dense_workspace)?;
        Ok(Self {
            space,
            coefficients,
            verified,
            positive,
            dense_workspace,
        })
    }
    /// Attaches mathematical coefficients once; no native values are filled now.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Matrix>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.coefficients.with_initializer(recipe)
    }
    /// Associates this geometry with an ordered coordinate space.
    pub fn coordinate_space(&self) -> &CoordinateSpace {
        &self.space
    }
    /// Borrows the unfilled coefficient declaration for ordinary matrix composition.
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }
    /// Adds the sole explicit first-binding representation requirement without a cast.
    pub fn with_representation<R: Representation>(self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Self::from_coefficients(
            self.space,
            self.coefficients.with_representation::<R>()?,
            self.dense_workspace,
        )
    }
    /// Chooses coefficient storage, independently of numerical precision and backend placement.
    pub fn with_storage(self, storage: crate::tensor::Storage) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Self::from_coefficients(
            self.space,
            self.coefficients.with_storage(storage)?,
            self.dense_workspace,
        )
    }
    /// Permits dense certification/factorization workspace while preserving source storage.
    pub fn with_dense_workspace(self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Self::from_coefficients(self.space, self.coefficients, true)
    }
    /// Resolves coefficients and admitted certification workspace without filling numbers.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedMetricTensor> {
        Ok(PreparedMetricTensor {
            space: self.space.clone(),
            coefficients: self.verified.prepare(context)?,
            dense_workspace: self.dense_workspace,
        })
    }
    /// Observes certified coefficients after successful in-place materialization.
    pub fn observe(&self) -> Result<crate::tensor::MatrixObservation> {
        Ok(
            <Matrix as crate::execution::object::NumericalObservation>::from_observation(
                crate::execution::observe_object(self)?,
            ),
        )
    }
}
/// Mathematical certification is an immutable per-instance snapshot, never a hidden default metric.
fn validation(source: &Matrix, positive: bool, dense_workspace: bool) -> Result<Matrix> {
    Matrix::from_tensor(&crate::tensor::Tensor::from_definition(
        crate::object::InferredDefinition::primitive(
            source.axes().to_vec().into(),
            vec![crate::preparation::CapturedObject::new(
                source.as_tensor().definition.clone(),
            )],
            MetricValidation {
                positive,
                dense_workspace,
            },
        )?,
    ))
}
impl PreparedMetricTensor {
    /// Reports actual representation and certification workspace before initialization.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.coefficients.binding_report()
    }
    /// Fills and certifies independent coefficients; indefinite metrics remain valid.
    pub fn instantiate(&self) -> Result<MetricTensorState> {
        Ok(MetricTensorState {
            space: self.space.clone(),
            coefficients: self.coefficients.instantiate()?,
            positive: OnceLock::new(),
            dense_workspace: self.dense_workspace,
        })
    }
}
impl MetricTensorState {
    /// Borrows the coordinate signature without observing numerical values.
    pub fn coordinate_space(&self) -> &CoordinateSpace {
        &self.space
    }
    /// Borrows certified immutable coefficients; mutable owner access does not escape.
    pub fn coefficients(&self) -> &MatrixState {
        &self.coefficients
    }
    /// Certifies positive definiteness once for ordinary metric norms in this independent instance.
    pub(super) fn positive_coefficients(&self) -> Result<&MatrixState> {
        if self.positive.get().is_none() {
            // Retain only a successful proof, not a second authoritative matrix
            // or a transient resource failure. Concurrent first requests may
            // certify independently; the immutable coefficients are identical.
            checked_state(&self.coefficients, true, self.dense_workspace)?;
            let _ = self.positive.set(());
        }
        Ok(&self.coefficients)
    }
    /// Clones into an explicit precision and revalidates geometry in that precision.
    pub fn try_clone_as<R: Representation>(&self) -> Result<Self>
    where
        R::Domain: FieldDomain,
    {
        let coefficients = checked_state(
            &self.coefficients.try_clone_as::<R>()?,
            false,
            self.dense_workspace,
        )?;
        Ok(Self {
            space: self.space.clone(),
            coefficients,
            positive: OnceLock::new(),
            dense_workspace: self.dense_workspace,
        })
    }
    /// Consumes on success; conversion or certification failure returns the unchanged metric owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<Self, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: FieldDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
/// Runs the same certification primitive inside an existing owner's compute environment.
fn checked_state(
    source: &MatrixState,
    positive: bool,
    dense_workspace: bool,
) -> Result<MatrixState> {
    let instance = source.as_tensor().instance()?;
    let metadata = instance.metadata();
    let result = crate::preparation::ready_unary(
        &instance,
        &metadata,
        metadata.clone(),
        MetricValidation {
            positive,
            dense_workspace,
        },
    )?;
    MatrixState::from_tensor_state(crate::tensor::TensorState::from_instance(result))
}
crate::execution::materializable_role!(
    MetricTensor,
    MetricTensorState,
    |self| &self.coefficients.as_tensor().definition,
    |state| Ok(state.coefficients.as_tensor().observe()?.into_native())
);
impl crate::destination::source::Source for MetricTensor {}
impl crate::destination::source::Source for MetricTensorState {}
impl MetricTensorState {
    /// Certifies a newly constructed native owner, including after basis change or conversion.
    pub(super) fn from_coefficients(
        space: CoordinateSpace,
        coefficients: MatrixState,
        dense_workspace: bool,
    ) -> Result<Self> {
        crate::domain::compatible_axes(
            &[
                space.coordinate_axis().clone(),
                space.coordinate_axis().clone(),
            ],
            coefficients.axes(),
        )?;
        let coefficients = checked_state(&coefficients, false, dense_workspace)?;
        Ok(Self {
            space,
            coefficients,
            positive: OnceLock::new(),
            dense_workspace,
        })
    }
}

/// Congruence constructs a Hermitian form; mirror one triangle only after checking its rounding residue.
pub(super) fn congruence_coefficients(source: Matrix) -> Result<Matrix> {
    Matrix::from_tensor(&crate::tensor::Tensor::from_definition(
        crate::object::InferredDefinition::primitive(
            source.axes().to_vec().into(),
            vec![crate::preparation::CapturedObject::new(
                source.as_tensor().definition.clone(),
            )],
            crate::algorithm::linear_algebra::HermitianCongruence,
        )?,
    ))
}
pub(super) fn ready_congruence_coefficients(source: MatrixState) -> Result<MatrixState> {
    let instance = source.as_tensor().instance()?;
    let metadata = instance.metadata();
    MatrixState::from_tensor_state(crate::tensor::TensorState::from_instance(
        crate::preparation::ready_unary(
            &instance,
            &metadata,
            metadata.clone(),
            crate::algorithm::linear_algebra::HermitianCongruence,
        )?,
    ))
}

impl crate::destination::pending::Complete<crate::NewObject>
    for crate::destination::pending::PendingOperation<
        &MetricTensor,
        crate::destination::markers::IndependentCopy,
        (),
    >
{
    type Output = Result<MetricTensor>;
    fn complete(self, _: crate::NewObject) -> Self::Output {
        use crate::WriteResultTo;
        MetricTensor::from_coefficients(
            self.source.space.clone(),
            (&self.source.coefficients)
                .write_result_to(crate::NewObject)
                .independent_copy()?,
            self.source.dense_workspace,
        )
    }
}
impl crate::destination::pending::Complete<crate::NewObject>
    for crate::destination::pending::PendingOperation<
        &MetricTensorState,
        crate::destination::markers::IndependentCopy,
        (),
    >
{
    type Output = Result<MetricTensorState>;
    fn complete(self, _: crate::NewObject) -> Self::Output {
        use crate::WriteResultTo;
        let coefficients = (&self.source.coefficients)
            .write_result_to(crate::NewObject)
            .independent_copy()?;
        let positive = OnceLock::new();
        if self.source.positive.get().is_some() {
            let _ = positive.set(());
        }
        Ok(MetricTensorState {
            space: self.source.space.clone(),
            coefficients,
            positive,
            dense_workspace: self.source.dense_workspace,
        })
    }
}
