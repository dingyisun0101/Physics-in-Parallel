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
pub struct CoordinateMap<D: NumericDomain> {
    pub(super) source: CoordinateSpace,
    pub(super) target: CoordinateSpace,
    pub(super) coefficients: Matrix<D>,
}
/// Resolves map coefficients without filling them.
pub struct PreparedCoordinateMap<D: NumericDomain> {
    pub(super) source: CoordinateSpace,
    pub(super) target: CoordinateSpace,
    pub(super) coefficients: PreparedMatrix<D>,
}
/// Fixed-representation initialized map; coefficients have one authoritative owner.
pub struct CoordinateMapState<D: NumericDomain> {
    pub(super) source: CoordinateSpace,
    pub(super) target: CoordinateSpace,
    pub(super) coefficients: MatrixState<D>,
}
impl<D: NumericDomain> CoordinateMap<D> {
    /// Declares orientation: rows are target coordinates, columns are source coordinates.
    pub fn new(
        source: CoordinateSpace,
        target: CoordinateSpace,
        coefficients: &Matrix<D>,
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
    pub fn coefficients(&self) -> &Matrix<D> {
        &self.coefficients
    }
    /// Adds a single first-binding requirement without conversion.
    pub fn with_representation<R: Representation<Domain = D>>(mut self) -> Result<Self> {
        self.coefficients = self.coefficients.with_representation::<R>()?;
        Ok(self)
    }
    /// Prepares coefficients without creating numerical values.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedCoordinateMap<D>> {
        Ok(PreparedCoordinateMap {
            source: self.source.clone(),
            target: self.target.clone(),
            coefficients: self.coefficients.prepare(context)?,
        })
    }
    /// Initializes an independent numerical map in one representation.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<CoordinateMapState<D>> {
        self.prepare(context)?.initialize()
    }
}
impl<D: NumericDomain> PreparedCoordinateMap<D> {
    /// Reports actual precision and placement before coefficients are filled.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.coefficients.binding_report()
    }
    /// Creates independently owned coefficients at each launch.
    pub fn initialize(&self) -> Result<CoordinateMapState<D>> {
        Ok(CoordinateMapState {
            source: self.source.clone(),
            target: self.target.clone(),
            coefficients: self.coefficients.initialize()?,
        })
    }
}
impl<D: NumericDomain> CoordinateMapState<D> {
    /// Borrows fixed source-space metadata.
    pub fn source_space(&self) -> &CoordinateSpace {
        &self.source
    }
    /// Borrows fixed target-space metadata.
    pub fn target_space(&self) -> &CoordinateSpace {
        &self.target
    }
    /// Borrows immutable coefficients; a separately derived result cannot mutate this map.
    pub fn coefficients(&self) -> &MatrixState<D> {
        &self.coefficients
    }
    /// Explicitly clones coefficients into a new representation without rebinding this owner.
    pub fn try_clone_as<R: Representation>(&self) -> Result<CoordinateMapState<R::Domain>>
    where
        R::Domain: NumericDomain,
    {
        Ok(CoordinateMapState {
            source: self.source.clone(),
            target: self.target.clone(),
            coefficients: self.coefficients.try_clone_as::<R>()?,
        })
    }
    /// Consumes on success; a failed conversion returns the unchanged map owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<CoordinateMapState<R::Domain>, Box<crate::OperationFailure<Self>>>
    where
        R::Domain: NumericDomain,
    {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
impl<D: NumericDomain> ResultWriter<&CoordinateMap<D>, NewObject> {
    /// Defines the map's linear coordinate transformation, with native precision resolved jointly.
    pub fn coordinate_transformation(self, coordinates: &Vector<D>) -> Result<Vector<D>> {
        check_coordinate_indices(self.source.source_space(), coordinates.component_axis())?;
        (&self.source.coefficients)
            .write_result_to(NewObject)
            .matrix_vector_multiplication(coordinates)
    }
}
impl<D: NumericDomain> ResultWriter<&CoordinateMapState<D>, NewObject> {
    /// Transforms a compatible initialized vector without converting or mutating either operand.
    pub fn coordinate_transformation(self, coordinates: &VectorState<D>) -> Result<VectorState<D>> {
        check_coordinate_indices(self.source.source_space(), coordinates.component_axis())?;
        (&self.source.coefficients)
            .write_result_to(NewObject)
            .matrix_vector_multiplication(coordinates)
    }
}
impl<D: NumericDomain> ResultWriter<&CoordinateMap<D>, &mut Vector<D>> {
    /// Defines a retained coordinate transformation into the supplied vector identity.
    pub fn coordinate_transformation(
        self,
        coordinates: &Vector<D>,
    ) -> Result<crate::tensor::VectorUpdate<D>> {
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
impl<D: NumericDomain> ResultWriter<&CoordinateMapState<D>, &mut VectorState<D>> {
    /// Validates the complete transformed vector before publishing to a supplied binding.
    pub fn coordinate_transformation(self, coordinates: &VectorState<D>) -> Result<()> {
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

impl<D: NumericDomain> ResultWriter<&CoordinateMap<D>, NewObject> {
    /// Copies the coefficients into an independent definition with the same coordinate roles.
    pub fn independent_copy(self) -> Result<CoordinateMap<D>> {
        Ok(CoordinateMap {
            source: self.source.source.clone(),
            target: self.source.target.clone(),
            coefficients: (&self.source.coefficients)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&CoordinateMapState<D>, NewObject> {
    /// Copies initialized coefficients without changing precision or coordinate roles.
    pub fn independent_copy(self) -> Result<CoordinateMapState<D>> {
        Ok(CoordinateMapState {
            source: self.source.source.clone(),
            target: self.source.target.clone(),
            coefficients: (&self.source.coefficients)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}

impl<D: NumericDomain, Destination> WriteResultTo<Destination> for CoordinateMap<D> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl<D: NumericDomain> ResultWriter<CoordinateMap<D>, NewObject> {
    /// Consumes the map on success; failure returns its unchanged coefficient owner.
    pub fn coordinate_transformation(
        self,
        coordinates: &Vector<D>,
    ) -> std::result::Result<Vector<D>, Box<crate::OperationFailure<CoordinateMap<D>>>> {
        (&self.source)
            .write_result_to(NewObject)
            .coordinate_transformation(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

impl<D: NumericDomain, Destination> WriteResultTo<Destination> for CoordinateMapState<D> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl<D: NumericDomain> ResultWriter<CoordinateMapState<D>, NewObject> {
    /// Consumes the map on success; failure returns its unchanged coefficient owner.
    pub fn coordinate_transformation(
        self,
        coordinates: &VectorState<D>,
    ) -> std::result::Result<VectorState<D>, Box<crate::OperationFailure<CoordinateMapState<D>>>>
    {
        (&self.source)
            .write_result_to(NewObject)
            .coordinate_transformation(coordinates)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
