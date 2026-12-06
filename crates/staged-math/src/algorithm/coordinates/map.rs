//! Matrix row/column roles explicitly identify target/source coordinate spaces.
use crate::{
    NewObject, Result, ResultWriter, WriteResultTo,
    domain::NumericDomain,
    execution::ExecutionContext,
    scalar::Representation,
    structure::CoordinateSpace,
    tensor::{Matrix, MatrixState, PreparedMatrix, Vector, VectorState},
};

/// Deferred linear map from one ordered coordinate space into another.
#[derive(Clone, Debug)]
pub struct LinearMap {
    pub(super) source: CoordinateSpace,
    pub(super) target: CoordinateSpace,
    pub(super) coefficients: Matrix,
}
/// Resolves map coefficients without filling them.
pub struct PreparedLinearMap {
    pub(super) source: CoordinateSpace,
    pub(super) target: CoordinateSpace,
    pub(super) coefficients: PreparedMatrix,
}
/// Fixed-representation initialized map; coefficients have one authoritative owner.
pub struct LinearMapState {
    pub(super) source: CoordinateSpace,
    pub(super) target: CoordinateSpace,
    pub(super) coefficients: MatrixState,
}
impl LinearMap {
    /// Declares source/target coordinate spaces before coefficient initialization.
    pub fn declare(source: CoordinateSpace, target: CoordinateSpace) -> Result<Self> {
        let mut rows = target.coordinate_axis().clone();
        let mut columns = source.coordinate_axis().clone();
        // Space names have separate scopes. A shared name cannot identify both
        // local matrix arguments; preserve both index sets and use positional slots.
        if rows.name().is_some() && rows.name() == columns.name() {
            rows = rows.without_name();
            columns = columns.without_name();
        }
        let coefficients = Matrix::declare(rows, columns)?;
        Self::new(source, target, &coefficients)
    }
    /// Attaches coefficients without changing the map's coordinate roles or shared identity.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Matrix>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.coefficients.with_initializer(recipe)
    }
    /// Declares orientation: rows are target coordinates, columns are source coordinates.
    pub fn new(
        source: CoordinateSpace,
        target: CoordinateSpace,
        coefficients: &Matrix,
    ) -> Result<Self> {
        crate::domain::compatible_axes(
            &[
                target.coordinate_axis().clone(),
                source.coordinate_axis().clone(),
            ],
            coefficients.axes(),
        )?;
        Ok(Self {
            source,
            target,
            coefficients: coefficients.clone(),
        })
    }
    /// Borrows the source argument; its labels are the map's column labels.
    pub fn source_space(&self) -> &CoordinateSpace {
        &self.source
    }
    /// Borrows the target argument; its labels are the map's row labels.
    pub fn target_space(&self) -> &CoordinateSpace {
        &self.target
    }
    /// Borrows coefficients for ordinary matrix algebra and joint manifestation.
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }
    /// Adds a single first-binding requirement without conversion.
    pub fn with_representation<R: Representation>(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.coefficients = self.coefficients.with_representation::<R>()?;
        Ok(self)
    }
    /// Prepares coefficients without creating numerical values.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedLinearMap> {
        Ok(PreparedLinearMap {
            source: self.source.clone(),
            target: self.target.clone(),
            coefficients: self.coefficients.prepare(context)?,
        })
    }
    /// Initializes an independent numerical map in one representation.
    pub fn instantiate(&self, context: &ExecutionContext) -> Result<LinearMapState> {
        self.prepare(context)?.instantiate()
    }
}
impl PreparedLinearMap {
    /// Reports actual precision and placement before coefficients are filled.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.coefficients.binding_report()
    }
    /// Creates independently owned coefficients at each launch.
    pub fn instantiate(&self) -> Result<LinearMapState> {
        Ok(LinearMapState {
            source: self.source.clone(),
            target: self.target.clone(),
            coefficients: self.coefficients.instantiate()?,
        })
    }
}
impl LinearMapState {
    /// Borrows fixed source-space metadata.
    pub fn source_space(&self) -> &CoordinateSpace {
        &self.source
    }
    /// Borrows fixed target-space metadata.
    pub fn target_space(&self) -> &CoordinateSpace {
        &self.target
    }
    /// Borrows immutable coefficients; a separately derived result cannot mutate this map.
    pub fn coefficients(&self) -> &MatrixState {
        &self.coefficients
    }
    /// Explicitly clones coefficients into a new representation without rebinding this owner.
    pub fn try_clone_as<R: Representation>(&self) -> Result<LinearMapState>
    where
        R::Domain: NumericDomain,
    {
        Ok(LinearMapState {
            source: self.source.clone(),
            target: self.target.clone(),
            coefficients: self.coefficients.try_clone_as::<R>()?,
        })
    }
    /// Consumes on success; a failed conversion returns the unchanged map owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<LinearMapState, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: NumericDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
impl ResultWriter<&LinearMap, NewObject> {
    /// Defines the map's linear coordinate transformation, with native precision resolved jointly.
    pub fn linear_transformation(self, coordinates: &Vector) -> Result<Vector> {
        check_coordinate_indices(self.source.source_space(), coordinates.component_axis())?;
        (&self.source.coefficients)
            .write_result_to(NewObject)
            .matrix_vector_multiplication(coordinates)
    }
}
impl ResultWriter<&LinearMapState, NewObject> {
    /// Transforms a compatible initialized vector without converting or mutating either operand.
    pub fn linear_transformation(self, coordinates: &VectorState) -> Result<VectorState> {
        check_coordinate_indices(self.source.source_space(), coordinates.component_axis())?;
        (&self.source.coefficients)
            .write_result_to(NewObject)
            .matrix_vector_multiplication(coordinates)
    }
}
impl ResultWriter<&LinearMap, &mut Vector> {
    /// Defines a retained coordinate transformation into the supplied vector identity.
    pub fn linear_transformation(
        self,
        coordinates: &Vector,
    ) -> Result<crate::tensor::VectorUpdate> {
        check_coordinate_indices(self.source.source_space(), coordinates.component_axis())?;
        check_coordinate_indices(
            self.source.target_space(),
            self.destination.component_axis(),
        )?;
        (&self.source.coefficients)
            .write_result_to(self.destination)
            .matrix_vector_multiplication(coordinates)
    }
}
impl ResultWriter<&LinearMapState, &mut VectorState> {
    /// Validates the complete transformed vector before publishing to a supplied binding.
    pub fn linear_transformation(self, coordinates: &VectorState) -> Result<()> {
        check_coordinate_indices(self.source.source_space(), coordinates.component_axis())?;
        check_coordinate_indices(
            self.source.target_space(),
            self.destination.component_axis(),
        )?;
        (&self.source.coefficients)
            .write_result_to(self.destination)
            .matrix_vector_multiplication(coordinates)
    }
}
/// Local axis names identify tensor arguments; ordered labels identify the indexed space.
pub(super) fn check_coordinate_indices(
    space: &CoordinateSpace,
    axis: &crate::domain::Axis,
) -> Result<()> {
    crate::domain::compatible_axes(
        std::slice::from_ref(space.coordinate_axis()),
        std::slice::from_ref(axis),
    )
}

impl ResultWriter<&LinearMap, NewObject> {
    /// Copies the coefficients into an independent definition with the same coordinate roles.
    pub fn independent_copy(self) -> Result<LinearMap> {
        Ok(LinearMap {
            source: self.source.source.clone(),
            target: self.source.target.clone(),
            coefficients: (&self.source.coefficients)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
impl ResultWriter<&LinearMapState, NewObject> {
    /// Copies initialized coefficients without changing precision or coordinate roles.
    pub fn independent_copy(self) -> Result<LinearMapState> {
        Ok(LinearMapState {
            source: self.source.source.clone(),
            target: self.source.target.clone(),
            coefficients: (&self.source.coefficients)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}

impl<Destination> WriteResultTo<Destination> for LinearMap {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl ResultWriter<LinearMap, NewObject> {
    /// Consumes the map on success; failure returns its unchanged coefficient owner.
    pub fn linear_transformation(
        self,
        coordinates: &Vector,
    ) -> std::result::Result<Vector, Box<crate::OperationFailure<LinearMap>>> {
        (&self.source)
            .write_result_to(NewObject)
            .linear_transformation(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<Destination> WriteResultTo<Destination> for LinearMapState {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl ResultWriter<LinearMapState, NewObject> {
    /// Consumes the map on success; failure returns its unchanged coefficient owner.
    pub fn linear_transformation(
        self,
        coordinates: &VectorState,
    ) -> std::result::Result<VectorState, Box<crate::OperationFailure<LinearMapState>>> {
        (&self.source)
            .write_result_to(NewObject)
            .linear_transformation(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

crate::execution::materializable_role!(
    LinearMap,
    LinearMapState,
    |self| &self.coefficients.as_tensor().definition,
    |state| Ok(state.coefficients().as_tensor().observe()?.into_native())
);

impl LinearMap {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<crate::tensor::MatrixObservation> {
        Ok(<crate::tensor::Matrix as crate::execution::object::NumericalObservation>::from_observation(crate::execution::observe_object(self)?))
    }
}
