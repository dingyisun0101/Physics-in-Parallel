//! Basis manifestation checks numerical rank once and retains the reusable coordinate solver.
use super::{LinearMap, LinearMapState, PreparedLinearMap};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter, WriteResultTo,
    algorithm::linear_algebra::{FactorSummary, Factorization, FactorizationState, HouseholderQr},
    domain::FieldDomain,
    execution::ExecutionContext,
    scalar::Representation,
    tensor::{Vector, VectorState},
};

/// Deferred candidate basis: columns of its map are the proposed ambient vectors.
/// Independence is established at initialization, never inferred from shape alone.
#[derive(Clone, Debug)]
pub struct Basis {
    map: LinearMap,
    pub(super) factors: Factorization<HouseholderQr>,
}
/// First-bound candidate basis without filled vectors or computed factors.
pub struct PreparedBasis {
    map: PreparedLinearMap,
    dense_workspace: bool,
    report: crate::execution::BindingReport,
}
/// Numerically full-rank basis with immutable vectors and a reusable pivoted-QR solver.
pub struct BasisState {
    map: LinearMapState,
    pub(super) factors: FactorizationState<HouseholderQr>,
}
impl Basis {
    /// Declares candidate basis vectors from source coordinates into the target space.
    /// Equal dimensions are checked now; numerical independence is checked at materialization.
    pub fn declare(
        source: crate::structure::CoordinateSpace,
        target: crate::structure::CoordinateSpace,
    ) -> Result<Self> {
        Self::from_linear_map(&LinearMap::declare(source, target)?)
    }
    /// Attaches generating coefficients; previously constructed coordinate operations retain their identity.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<crate::tensor::Matrix>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.map.with_initializer(recipe)
    }
    /// Allows the pivoted-QR rank/coordinate solver to use admitted dense workspace.
    /// Generating vectors keep their original storage and precision.
    pub fn with_dense_workspace(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.factors = self.factors.with_dense_workspace()?;
        Ok(self)
    }

    /// Declares a square coordinate basis; the two frames may use different component labels.
    /// Ordered component labels identify coordinates; local axis names are argument roles.
    /// Rank is checked after manifestation.
    pub(super) fn from_linear_map(map: &LinearMap) -> Result<Self> {
        if map.source_space().dimension() != map.target_space().dimension() {
            return Err(Error::new(
                ErrorKind::Indices,
                "a coordinate basis requires equal source and target dimensions",
            ));
        }
        Ok(Self {
            map: map.clone(),
            factors: map
                .coefficients()
                .write_result_to(NewObject)
                .qr_factorization()?,
        })
    }
    /// Borrows the candidate generating map; it does not certify independence before initialization.
    pub fn generating_map(&self) -> &LinearMap {
        &self.map
    }
    /// Adds one first-binding precision requirement without filling vectors.
    pub fn with_representation<R: Representation>(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.map = self.map.with_representation::<R>()?;
        self.factors = self.factors.with_representation::<R>()?;
        Ok(self)
    }
    /// Resolves coefficients; no numerical rank assumption is made at this stage.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedBasis> {
        let map = self.map.prepare(context)?;
        let report = map.binding_report();
        if !matches!(
            crate::preparation::representation_domain(
                report.objects[report.outputs[0]].representation
            )?,
            crate::domain::DomainKind::Real | crate::domain::DomainKind::Complex
        ) {
            return Err(Error::new(
                ErrorKind::Domain,
                "numerical basis validation requires Real or Complex coefficients; request an explicit conversion for other source domains",
            ));
        }
        let factors = self.factors.prepare(context)?;
        Ok(PreparedBasis {
            map,
            dense_workspace: self.factors.dense_workspace_allowed(),
            report: factors.binding_report().clone(),
        })
    }
}
impl PreparedBasis {
    /// Reports selected precision/placement without computing factors.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        &self.report
    }
    /// Initializes independently, checks rank, and retains the factorization for later coordinates.
    pub fn instantiate(&self) -> Result<BasisState> {
        BasisState::from_map_with_workspace(self.map.instantiate()?, self.dense_workspace)
    }
}
impl BasisState {
    fn from_map_with_workspace(map: LinearMapState, dense_workspace: bool) -> Result<Self> {
        let writer = map.coefficients().write_result_to(NewObject);
        let factors = if dense_workspace {
            writer.with_dense_workspace().qr_factorization()?
        } else {
            writer.qr_factorization()?
        };
        let diagnostics = factors.diagnostics()?;
        if diagnostics.numerical_rank != Some(map.source_space().dimension()) {
            return Err(Error::new(
                ErrorKind::Inexact,
                "proposed basis is numerically rank deficient under pivoted QR's precision- and scale-aware threshold",
            ));
        }
        Ok(Self { map, factors })
    }
    /// Borrows the immutable generating map of the validated basis.
    pub fn generating_map(&self) -> &LinearMapState {
        &self.map
    }
    /// Reports the rank estimate, algorithm and native precision used to validate this basis.
    pub fn diagnostics(&self) -> Result<FactorSummary> {
        self.factors.diagnostics()
    }
    /// Explicitly clones vectors into another precision and revalidates independence there.
    pub fn try_clone_as<R: Representation>(&self) -> Result<BasisState>
    where
        R::Domain: FieldDomain,
    {
        BasisState::from_map_with_workspace(self.map.try_clone_as::<R>()?, true)
    }
    /// Consumes on success; failed conversion/rank validation retains the original basis.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<BasisState, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: FieldDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
impl ResultWriter<&BasisState, NewObject> {
    /// Computes coordinates of an ambient vector with the retained qualified linear solver.
    pub fn coordinates_in_basis(self, vector: &VectorState) -> Result<VectorState> {
        super::map::check_coordinate_indices(
            self.source.map.target_space(),
            vector.component_axis(),
        )?;
        (&self.source.factors)
            .write_result_to(NewObject)
            .least_squares(vector)
    }
    /// Forms the ambient vector corresponding to explicit coefficients in this validated basis.
    pub fn linear_combination(self, coefficients: &VectorState) -> Result<VectorState> {
        (&self.source.map)
            .write_result_to(NewObject)
            .linear_transformation(coefficients)
    }
}
impl ResultWriter<&BasisState, &mut VectorState> {
    /// Publishes a checked coordinate solution into an existing vector binding.
    pub fn coordinates_in_basis(self, vector: &VectorState) -> Result<()> {
        super::map::check_coordinate_indices(
            self.source.map.target_space(),
            vector.component_axis(),
        )?;
        super::map::check_coordinate_indices(
            self.source.map.source_space(),
            self.destination.component_axis(),
        )?;
        let solution = (&self.source.factors)
            .write_result_to(NewObject)
            .least_squares(vector)?;
        (&solution)
            .write_result_to(self.destination)
            .independent_copy()
    }
    /// Publishes a checked ambient linear combination into the supplied vector.
    pub fn linear_combination(self, coefficients: &VectorState) -> Result<()> {
        (&self.source.map)
            .write_result_to(self.destination)
            .linear_transformation(coefficients)
    }
}
impl ResultWriter<&Basis, NewObject> {
    /// Defines unique coordinates; precision and numerical rank are resolved before publication.
    pub fn coordinates_in_basis(self, vector: &Vector) -> Result<Vector> {
        super::map::check_coordinate_indices(
            self.source.map.target_space(),
            vector.component_axis(),
        )?;
        (&self.source.factors)
            .write_result_to(NewObject)
            .least_squares(vector)
    }
    /// Defines a linear combination and a deferred full-rank validation of the generating family.
    pub fn linear_combination(self, coefficients: &Vector) -> Result<Vector> {
        let map = LinearMap::new(
            self.source.map.source_space().clone(),
            self.source.map.target_space().clone(),
            &self.source.factors.operator_snapshot()?,
        )?;
        let result = (&map)
            .write_result_to(NewObject)
            .linear_transformation(coefficients)?;
        let mut zeros = Vector::declare(self.source.map.target_space().coordinate_axis().clone())?;
        zeros.with_initializer(crate::initialization::zeros())?;
        let validation = self
            .source
            .factors
            .clone()
            .write_result_to(NewObject)
            .least_squares(&zeros)?;
        super::validation::after_validation(result, validation)
    }
}

impl ResultWriter<&Basis, NewObject> {
    /// Copies the candidate vectors into an independent basis definition.
    pub fn independent_copy(self) -> Result<Basis> {
        let basis = Basis::from_linear_map(
            &(&self.source.map)
                .write_result_to(NewObject)
                .independent_copy()?,
        )?;
        if self.source.factors.dense_workspace_allowed() {
            basis.with_dense_workspace()
        } else {
            Ok(basis)
        }
    }
}
impl ResultWriter<&BasisState, NewObject> {
    /// Copies vectors and independently validates and factors the new basis owner.
    pub fn independent_copy(self) -> Result<BasisState> {
        BasisState::from_map_with_workspace(
            (&self.source.map)
                .write_result_to(NewObject)
                .independent_copy()?,
            true,
        )
    }
}

impl<Destination> WriteResultTo<Destination> for Basis {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl ResultWriter<Basis, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn coordinates_in_basis(
        self,
        coordinates: &Vector,
    ) -> std::result::Result<Vector, Box<crate::OperationFailure<Basis>>> {
        (&self.source)
            .write_result_to(NewObject)
            .coordinates_in_basis(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<Basis, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn linear_combination(
        self,
        coordinates: &Vector,
    ) -> std::result::Result<Vector, Box<crate::OperationFailure<Basis>>> {
        (&self.source)
            .write_result_to(NewObject)
            .linear_combination(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<&Basis, &mut Vector> {
    /// Defines a transactional retained assignment into the supplied coordinate vector.
    pub fn coordinates_in_basis(self, coordinates: &Vector) -> Result<crate::tensor::VectorUpdate> {
        super::map::check_coordinate_indices(
            self.source.map.source_space(),
            self.destination.component_axis(),
        )?;
        crate::tensor::VectorUpdate::from_assignment(
            self.destination,
            self.source
                .write_result_to(NewObject)
                .coordinates_in_basis(coordinates)?,
        )
    }
}

impl ResultWriter<&Basis, &mut Vector> {
    /// Defines a transactional retained assignment into the supplied coordinate vector.
    pub fn linear_combination(self, coordinates: &Vector) -> Result<crate::tensor::VectorUpdate> {
        super::map::check_coordinate_indices(
            self.source.map.target_space(),
            self.destination.component_axis(),
        )?;
        crate::tensor::VectorUpdate::from_assignment(
            self.destination,
            self.source
                .write_result_to(NewObject)
                .linear_combination(coordinates)?,
        )
    }
}

impl<Destination> WriteResultTo<Destination> for BasisState {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl ResultWriter<BasisState, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn coordinates_in_basis(
        self,
        coordinates: &VectorState,
    ) -> std::result::Result<VectorState, Box<crate::OperationFailure<BasisState>>> {
        (&self.source)
            .write_result_to(NewObject)
            .coordinates_in_basis(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl ResultWriter<BasisState, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn linear_combination(
        self,
        coordinates: &VectorState,
    ) -> std::result::Result<VectorState, Box<crate::OperationFailure<BasisState>>> {
        (&self.source)
            .write_result_to(NewObject)
            .linear_combination(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

crate::execution::materializable_role!(
    Basis,
    BasisState,
    |self| &self.map.coefficients().as_tensor().definition,
    |state| Ok(state
        .generating_map()
        .coefficients()
        .as_tensor()
        .observe()?
        .into_native())
);

impl Basis {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<crate::tensor::MatrixObservation> {
        Ok(<crate::tensor::Matrix as crate::execution::object::NumericalObservation>::from_observation(crate::execution::observe_object(self)?))
    }
}

impl Basis {
    /// Reports the rank check retained by this materialized basis.
    pub fn diagnostics(&self) -> Result<FactorSummary> {
        crate::execution::with_object_state(self, BasisState::diagnostics)
    }
}

impl Basis {
    /// Retains both the immutable generating matrix and its full-rank validation.
    pub(super) fn validated_coefficients(&self) -> Result<crate::tensor::Matrix> {
        let mut zero = Vector::declare(self.map.target_space().coordinate_axis().clone())?;
        zero.with_initializer(crate::initialization::zeros())?;
        let validation = (&self.factors)
            .write_result_to(NewObject)
            .least_squares(&zero)?;
        super::validation::matrix_after_validation(self.factors.operator_snapshot()?, validation)
    }
}
