//! Basis manifestation checks numerical rank once and retains the reusable coordinate solver.
use super::{CoordinateMap, CoordinateMapState, PreparedCoordinateMap};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter, WriteResultTo,
    algorithm::linear_algebra::{FactorSummary, FactorizationState, HouseholderQr},
    domain::FieldDomain,
    execution::ExecutionContext,
    scalar::Representation,
    tensor::{Vector, VectorState},
};

/// Deferred candidate basis: columns of its map are the proposed ambient vectors.
/// Independence is established at initialization, never inferred from shape alone.
#[derive(Clone, Debug)]
pub struct Basis<D: FieldDomain> {
    map: CoordinateMap<D>,
}
/// First-bound candidate basis without filled vectors or computed factors.
pub struct PreparedBasis<D: FieldDomain> {
    map: PreparedCoordinateMap<D>,
}
/// Numerically full-rank basis with immutable vectors and a reusable pivoted-QR solver.
pub struct BasisState<D: FieldDomain> {
    map: CoordinateMapState<D>,
    factors: FactorizationState<D, HouseholderQr>,
}
impl<D: FieldDomain> Basis<D> {
    /// Declares a square coordinate basis; the two frames may use different component labels.
    /// Ordered component labels identify coordinates; local axis names are argument roles.
    /// Rank is checked after manifestation.
    pub fn from_coordinate_map(map: &CoordinateMap<D>) -> Result<Self> {
        if map.source_space().dimension() != map.target_space().dimension() {
            return Err(Error::new(
                ErrorKind::Indices,
                "a coordinate basis requires equal source and target dimensions",
            ));
        }
        Ok(Self { map: map.clone() })
    }
    /// Borrows the candidate generating map; it does not certify independence before initialization.
    pub fn generating_map(&self) -> &CoordinateMap<D> {
        &self.map
    }
    /// Adds one first-binding precision requirement without filling vectors.
    pub fn with_representation<R: Representation<Domain = D>>(mut self) -> Result<Self> {
        self.map = self.map.with_representation::<R>()?;
        Ok(self)
    }
    /// Resolves coefficients; no numerical rank assumption is made at this stage.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedBasis<D>> {
        Ok(PreparedBasis {
            map: self.map.prepare(context)?,
        })
    }
    /// Manifests vectors and rejects numerical rank deficiency before returning a basis owner.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<BasisState<D>> {
        self.prepare(context)?.initialize()
    }
}
impl<D: FieldDomain> PreparedBasis<D> {
    /// Reports selected precision/placement without computing factors.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.map.binding_report()
    }
    /// Initializes independently, checks rank, and retains the factorization for later coordinates.
    pub fn initialize(&self) -> Result<BasisState<D>> {
        BasisState::from_map(self.map.initialize()?)
    }
}
impl<D: FieldDomain> BasisState<D> {
    fn from_map(map: CoordinateMapState<D>) -> Result<Self> {
        let factors = map
            .coefficients()
            .write_result_to(NewObject)
            .qr_factorization()?;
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
    pub fn generating_map(&self) -> &CoordinateMapState<D> {
        &self.map
    }
    /// Reports the rank estimate, algorithm and native precision used to validate this basis.
    pub fn diagnostics(&self) -> Result<FactorSummary> {
        self.factors.diagnostics()
    }
    /// Explicitly clones vectors into another precision and revalidates independence there.
    pub fn try_clone_as<R: Representation>(&self) -> Result<BasisState<R::Domain>>
    where
        R::Domain: FieldDomain,
    {
        BasisState::from_map(self.map.try_clone_as::<R>()?)
    }
    /// Consumes on success; failed conversion/rank validation retains the original basis.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<BasisState<R::Domain>, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: FieldDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
impl<D: FieldDomain> ResultWriter<&BasisState<D>, NewObject> {
    /// Computes coordinates of an ambient vector with the retained qualified linear solver.
    pub fn coordinates_in_basis(self, vector: &VectorState<D>) -> Result<VectorState<D>> {
        super::map::check_coordinate_indices(
            self.source.map.target_space(),
            vector.component_axis(),
        )?;
        (&self.source.factors)
            .write_result_to(NewObject)
            .least_squares(vector)
    }
    /// Forms the ambient vector corresponding to explicit coefficients in this validated basis.
    pub fn linear_combination(self, coefficients: &VectorState<D>) -> Result<VectorState<D>> {
        (&self.source.map)
            .write_result_to(NewObject)
            .coordinate_transformation(coefficients)
    }
}
impl<D: FieldDomain> ResultWriter<&BasisState<D>, &mut VectorState<D>> {
    /// Publishes a checked coordinate solution into an existing vector binding.
    pub fn coordinates_in_basis(self, vector: &VectorState<D>) -> Result<()> {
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
    pub fn linear_combination(self, coefficients: &VectorState<D>) -> Result<()> {
        (&self.source.map)
            .write_result_to(self.destination)
            .coordinate_transformation(coefficients)
    }
}
impl<D: FieldDomain> ResultWriter<&Basis<D>, NewObject> {
    /// Defines unique coordinates; precision and numerical rank are resolved before publication.
    pub fn coordinates_in_basis(self, vector: &Vector<D>) -> Result<Vector<D>> {
        super::map::check_coordinate_indices(
            self.source.map.target_space(),
            vector.component_axis(),
        )?;
        {
            let factors = self
                .source
                .map
                .coefficients()
                .write_result_to(NewObject)
                .qr_factorization()?;
            (&factors).write_result_to(NewObject).least_squares(vector)
        }
    }
    /// Defines a linear combination and a deferred full-rank validation of the generating family.
    pub fn linear_combination(self, coefficients: &Vector<D>) -> Result<Vector<D>> {
        let result = (&self.source.map)
            .write_result_to(NewObject)
            .coordinate_transformation(coefficients)?;
        let zeros = self
            .source
            .map
            .target_space()
            .vector::<D>(crate::initialization::zeros())?;
        let validation = self
            .source
            .map
            .coefficients()
            .write_result_to(NewObject)
            .qr_factorization()?
            .write_result_to(NewObject)
            .least_squares(&zeros)?;
        super::validation::after_validation(result, validation)
    }
}

impl<D: FieldDomain> ResultWriter<&Basis<D>, NewObject> {
    /// Copies the candidate vectors into an independent basis definition.
    pub fn independent_copy(self) -> Result<Basis<D>> {
        Ok(Basis {
            map: (&self.source.map)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
impl<D: FieldDomain> ResultWriter<&BasisState<D>, NewObject> {
    /// Copies vectors and independently validates and factors the new basis owner.
    pub fn independent_copy(self) -> Result<BasisState<D>> {
        BasisState::from_map(
            (&self.source.map)
                .write_result_to(NewObject)
                .independent_copy()?,
        )
    }
}

impl<D: FieldDomain, Destination> WriteResultTo<Destination> for Basis<D> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl<D: FieldDomain> ResultWriter<Basis<D>, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn coordinates_in_basis(
        self,
        coordinates: &Vector<D>,
    ) -> std::result::Result<Vector<D>, Box<crate::OperationFailure<Basis<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .coordinates_in_basis(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: FieldDomain> ResultWriter<Basis<D>, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn linear_combination(
        self,
        coordinates: &Vector<D>,
    ) -> std::result::Result<Vector<D>, Box<crate::OperationFailure<Basis<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .linear_combination(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: FieldDomain> ResultWriter<&Basis<D>, &mut Vector<D>> {
    /// Defines a transactional retained assignment into the supplied coordinate vector.
    pub fn coordinates_in_basis(
        self,
        coordinates: &Vector<D>,
    ) -> Result<crate::tensor::VectorUpdate<D>> {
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

impl<D: FieldDomain> ResultWriter<&Basis<D>, &mut Vector<D>> {
    /// Defines a transactional retained assignment into the supplied coordinate vector.
    pub fn linear_combination(
        self,
        coordinates: &Vector<D>,
    ) -> Result<crate::tensor::VectorUpdate<D>> {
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

impl<D: FieldDomain, Destination> WriteResultTo<Destination> for BasisState<D> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

impl<D: FieldDomain> ResultWriter<BasisState<D>, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn coordinates_in_basis(
        self,
        coordinates: &VectorState<D>,
    ) -> std::result::Result<VectorState<D>, Box<crate::OperationFailure<BasisState<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .coordinates_in_basis(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: FieldDomain> ResultWriter<BasisState<D>, NewObject> {
    /// Consumes on success; validation failure returns the unchanged basis owner.
    pub fn linear_combination(
        self,
        coordinates: &VectorState<D>,
    ) -> std::result::Result<VectorState<D>, Box<crate::OperationFailure<BasisState<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .linear_combination(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
