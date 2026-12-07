//! Linear-map composition, basis changes and explicit metric geometry share existing mathematical kernels.
use super::{Basis, BasisState, LinearMap, LinearMapState, MetricTensor, MetricTensorState};
use crate::{
    Error, ErrorKind, NewObject, Result, WriteResultTo,
    destination::{
        markers,
        pending::{Complete, PendingOperation},
    },
    initialization::InitializerRecipe,
    scalar::{Scalar, ScalarState},
    tensor::{Matrix, MatrixState, Vector, VectorState},
};

/// Coordinate signatures compare ordered mathematical index sets, independently of local argument names.
fn same_space(
    left: &crate::structure::CoordinateSpace,
    right: &crate::structure::CoordinateSpace,
) -> Result<()> {
    super::map::check_coordinate_indices(left, right.coordinate_axis())
}
fn compose(left: &LinearMap, right: &LinearMap) -> Result<LinearMap> {
    same_space(left.source_space(), right.target_space())?;
    let left_coefficients = local_coefficients(left.coefficients())?;
    let right_coefficients = local_coefficients(right.coefficients())?;
    let coefficients = (&left_coefficients)
        .write_result_to(NewObject)
        .matrix_multiplication(&right_coefficients)?;
    LinearMap::new(
        right.source_space().clone(),
        left.target_space().clone(),
        &coefficients,
    )
}
fn ready_compose(left: &LinearMapState, right: &LinearMapState) -> Result<LinearMapState> {
    same_space(left.source_space(), right.target_space())?;
    let left_coefficients = local_ready_coefficients(left.coefficients())?;
    let right_coefficients = local_ready_coefficients(right.coefficients())?;
    let coefficients = left_coefficients
        .as_ref()
        .write_result_to(NewObject)
        .matrix_multiplication(right_coefficients.as_ref())?;
    Ok(LinearMapState {
        source: right.source_space().clone(),
        target: left.target_space().clone(),
        coefficients,
    })
}
impl Complete<NewObject> for PendingOperation<&LinearMap, markers::Composition, (&LinearMap,)> {
    type Output = Result<LinearMap>;
    fn complete(self, _: NewObject) -> Self::Output {
        compose(self.source, self.arguments.0)
    }
}
impl Complete<NewObject>
    for PendingOperation<&LinearMapState, markers::Composition, (&LinearMapState,)>
{
    type Output = Result<LinearMapState>;
    fn complete(self, _: NewObject) -> Self::Output {
        ready_compose(self.source, self.arguments.0)
    }
}
/// The map from source-basis coordinates into target-basis coordinates is B_target^-1 B_source.
impl Complete<NewObject> for PendingOperation<&Basis, markers::BasisTransformation, (&Basis,)> {
    type Output = Result<LinearMap>;
    fn complete(self, _: NewObject) -> Self::Output {
        let target = self.arguments.0;
        same_space(
            self.source.generating_map().target_space(),
            target.generating_map().target_space(),
        )?;
        let coefficients = (&target.factors)
            .write_result_to(NewObject)
            .least_squares(&self.source.validated_coefficients()?)?;
        LinearMap::new(
            self.source.generating_map().source_space().clone(),
            target.generating_map().source_space().clone(),
            &coefficients,
        )
    }
}
impl Complete<NewObject>
    for PendingOperation<&BasisState, markers::BasisTransformation, (&BasisState,)>
{
    type Output = Result<LinearMapState>;
    fn complete(self, _: NewObject) -> Self::Output {
        let target = self.arguments.0;
        same_space(
            self.source.generating_map().target_space(),
            target.generating_map().target_space(),
        )?;
        let coefficients = (&target.factors)
            .write_result_to(NewObject)
            .least_squares(self.source.generating_map().coefficients())?;
        Ok(LinearMapState {
            source: self.source.generating_map().source_space().clone(),
            target: target.generating_map().source_space().clone(),
            coefficients,
        })
    }
}
/// Reexpression is B_target^-1 A B_source; both bases retain their rank-certification dependencies.
impl Complete<NewObject>
    for PendingOperation<&LinearMap, markers::BasisTransformation, ((&Basis, &Basis),)>
{
    type Output = Result<LinearMap>;
    fn complete(self, _: NewObject) -> Self::Output {
        let (source_basis, target_basis) = self.arguments.0;
        same_space(
            self.source.source_space(),
            source_basis.generating_map().target_space(),
        )?;
        same_space(
            self.source.target_space(),
            target_basis.generating_map().target_space(),
        )?;
        let coefficients = local_coefficients(self.source.coefficients())?;
        let basis = local_coefficients(&source_basis.validated_coefficients()?)?;
        let right = (&coefficients)
            .write_result_to(NewObject)
            .matrix_multiplication(&basis)?;
        let coefficients = (&target_basis.factors)
            .write_result_to(NewObject)
            .least_squares(&right)?;
        LinearMap::new(
            source_basis.generating_map().source_space().clone(),
            target_basis.generating_map().source_space().clone(),
            &coefficients,
        )
    }
}
impl Complete<NewObject>
    for PendingOperation<
        &LinearMapState,
        markers::BasisTransformation,
        ((&BasisState, &BasisState),),
    >
{
    type Output = Result<LinearMapState>;
    fn complete(self, _: NewObject) -> Self::Output {
        let (source_basis, target_basis) = self.arguments.0;
        same_space(
            self.source.source_space(),
            source_basis.generating_map().target_space(),
        )?;
        same_space(
            self.source.target_space(),
            target_basis.generating_map().target_space(),
        )?;
        let coefficients = local_ready_coefficients(self.source.coefficients())?;
        let basis = local_ready_coefficients(source_basis.generating_map().coefficients())?;
        let right = coefficients
            .as_ref()
            .write_result_to(NewObject)
            .matrix_multiplication(basis.as_ref())?;
        let coefficients = (&target_basis.factors)
            .write_result_to(NewObject)
            .least_squares(&right)?;
        Ok(LinearMapState {
            source: source_basis.generating_map().source_space().clone(),
            target: target_basis.generating_map().source_space().clone(),
            coefficients,
        })
    }
}
/// A metric changes by congruence B^H G B, preserving its geometric pairing.
impl Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::BasisTransformation, (&Basis,)>
{
    type Output = Result<MetricTensor>;
    fn complete(self, _: NewObject) -> Self::Output {
        let basis = self.arguments.0;
        same_space(&self.source.space, basis.generating_map().target_space())?;
        let change = local_coefficients(&basis.validated_coefficients()?)?;
        let weighted = (&local_coefficients(&self.source.verified)?)
            .write_result_to(NewObject)
            .matrix_multiplication(&change)?;
        let transpose = (&change).write_result_to(NewObject).hermitian_transpose()?;
        let coefficients = (&transpose)
            .write_result_to(NewObject)
            .matrix_multiplication(&weighted)?;
        MetricTensor::from_coefficients(
            basis.generating_map().source_space().clone(),
            super::metric::congruence_coefficients(coefficients)?,
            self.source.dense_workspace,
        )
    }
}
/// Adjoint uses explicit geometry: G_source^-1 A^H G_target, without forming an inverse.
impl Complete<NewObject>
    for PendingOperation<&LinearMap, markers::Adjoint, (&MetricTensor, &MetricTensor)>
{
    type Output = Result<LinearMap>;
    fn complete(self, _: NewObject) -> Self::Output {
        let (source_metric, target_metric) = self.arguments;
        same_space(self.source.source_space(), &source_metric.space)?;
        same_space(self.source.target_space(), &target_metric.space)?;
        let coefficients = local_coefficients(self.source.coefficients())?;
        let transpose = (&coefficients)
            .write_result_to(NewObject)
            .hermitian_transpose()?;
        let target_coefficients = local_coefficients(&target_metric.verified)?;
        let right = (&transpose)
            .write_result_to(NewObject)
            .matrix_multiplication(&target_coefficients)?;
        let writer = (&source_metric.verified).write_result_to(NewObject);
        let factors = if source_metric.dense_workspace {
            writer.with_dense_workspace().lu_factorization()?
        } else {
            writer.lu_factorization()?
        };
        let coefficients = (&factors).write_result_to(NewObject).linear_solve(&right)?;
        LinearMap::new(
            self.source.target_space().clone(),
            self.source.source_space().clone(),
            &coefficients,
        )
    }
}
impl Complete<NewObject>
    for PendingOperation<
        &LinearMapState,
        markers::Adjoint,
        (&MetricTensorState, &MetricTensorState),
    >
{
    type Output = Result<LinearMapState>;
    fn complete(self, _: NewObject) -> Self::Output {
        let (source_metric, target_metric) = self.arguments;
        same_space(self.source.source_space(), &source_metric.space)?;
        same_space(self.source.target_space(), &target_metric.space)?;
        let coefficients = local_ready_coefficients(self.source.coefficients())?;
        let transpose = coefficients
            .as_ref()
            .write_result_to(NewObject)
            .hermitian_transpose()?;
        let target_coefficients = local_ready_coefficients(&target_metric.coefficients)?;
        let right = (&transpose)
            .write_result_to(NewObject)
            .matrix_multiplication(target_coefficients.as_ref())?;
        let writer = (&source_metric.coefficients).write_result_to(NewObject);
        let factors = if source_metric.dense_workspace {
            writer.with_dense_workspace().lu_factorization()?
        } else {
            writer.lu_factorization()?
        };
        let coefficients = (&factors).write_result_to(NewObject).linear_solve(&right)?;
        Ok(LinearMapState {
            source: self.source.target_space().clone(),
            target: self.source.source_space().clone(),
            coefficients,
        })
    }
}

/// Pairing uses the conjugated left vector in both Real and Complex domains.
fn pairing(coefficients: &Matrix, left: &Vector, right: &Vector) -> Result<Scalar> {
    let weighted = coefficients
        .write_result_to(NewObject)
        .matrix_vector_multiplication(right)?;
    left.write_result_to(NewObject)
        .hermitian_inner_product(&weighted)
}
fn ready_pairing(
    coefficients: &MatrixState,
    left: &VectorState,
    right: &VectorState,
) -> Result<ScalarState> {
    let weighted = coefficients
        .write_result_to(NewObject)
        .matrix_vector_multiplication(right)?;
    left.write_result_to(NewObject)
        .hermitian_inner_product(&weighted)
}
fn norm_squared(metric: &MetricTensor, vector: &Vector) -> Result<Scalar> {
    super::metric_scalar::squared_norm(
        pairing(&metric.positive, vector, vector)?,
        metric.space.dimension(),
    )
}
fn ready_norm_squared(metric: &MetricTensorState, vector: &VectorState) -> Result<ScalarState> {
    super::metric_scalar::ready_squared_norm(
        ready_pairing(metric.positive_coefficients()?, vector, vector)?,
        metric.space.dimension(),
    )
}
fn norm(metric: &MetricTensor, vector: &Vector) -> Result<Scalar> {
    (&norm_squared(metric, vector)?)
        .write_result_to(NewObject)
        .square_root()
}
fn ready_norm(metric: &MetricTensorState, vector: &VectorState) -> Result<ScalarState> {
    (&ready_norm_squared(metric, vector)?)
        .write_result_to(NewObject)
        .square_root()
}

impl<Left: InitializerRecipe<Vector>, Right: InitializerRecipe<Vector>> Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::MetricPairing, (Left, Right)>
{
    type Output = Result<Scalar>;
    fn complete(self, _: NewObject) -> Self::Output {
        let axes = std::slice::from_ref(self.source.space.coordinate_axis());
        let left = self.arguments.0.define_operand(axes)?;
        let right = self.arguments.1.define_operand(axes)?;
        pairing(&self.source.verified, &left, &right)
    }
}
impl Complete<NewObject>
    for PendingOperation<&MetricTensorState, markers::MetricPairing, (&VectorState, &VectorState)>
{
    type Output = Result<ScalarState>;
    fn complete(self, _: NewObject) -> Self::Output {
        ready_pairing(
            &self.source.coefficients,
            self.arguments.0,
            self.arguments.1,
        )
    }
}

/// Real positive-definite metric angle; Complex vector angles require a separate explicit convention.
fn angle(metric: &MetricTensor, left: &Vector, right: &Vector) -> Result<Scalar> {
    let pairing = pairing(&metric.verified, left, right)?;
    let left_norm = norm(metric, left)?;
    let right_norm = norm(metric, right)?;
    Ok(Scalar::from_definition(
        crate::object::InferredDefinition::primitive(
            std::sync::Arc::from([]),
            vec![
                crate::preparation::CapturedObject::new(pairing.definition),
                crate::preparation::CapturedObject::new(left_norm.definition),
                crate::preparation::CapturedObject::new(right_norm.definition),
            ],
            super::metric_scalar::Angle,
        )?,
    ))
}
fn ready_angle(
    metric: &MetricTensorState,
    left: &VectorState,
    right: &VectorState,
) -> Result<ScalarState> {
    let pairing = ready_pairing(&metric.coefficients, left, right)?;
    if !matches!(pairing.representation_name(), "f32" | "f64") {
        return Err(Error::new(
            ErrorKind::Domain,
            "ordinary angle requires a Real metric; Complex angles need an explicit convention",
        ));
    }
    let left_norm = ready_norm(metric, left)?;
    let right_norm = ready_norm(metric, right)?;
    let ratio = (&pairing)
        .write_result_to(NewObject)
        .scalar_division(&left_norm)?;
    let ratio = (&ratio)
        .write_result_to(NewObject)
        .scalar_division(&right_norm)?;
    macro_rules! select {($($r:ty),*)=>{$(if ratio.representation_name()==std::any::type_name::<$r>() {
        return (&ratio).write_result_to(NewObject).function_application::<$r>(|cosine:$r| {
            if !(-1.0..=1.0).contains(&cosine) {return Err(Error::new(ErrorKind::Inexact,"computed angle cosine is outside [-1,1] at this precision"));}
            Ok(cosine.acos())
        });
    })*};}
    select!(f32, f64);
    unreachable!("Real representation checked above")
}

impl<Operand: InitializerRecipe<Vector>> Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::SquaredNorm, (Operand,)>
{
    type Output = Result<Scalar>;
    fn complete(self, _: NewObject) -> Self::Output {
        let vector = self
            .arguments
            .0
            .define_operand(std::slice::from_ref(self.source.space.coordinate_axis()))?;
        norm_squared(self.source, &vector)
    }
}
impl Complete<NewObject>
    for PendingOperation<&MetricTensorState, markers::SquaredNorm, (&VectorState,)>
{
    type Output = Result<ScalarState>;
    fn complete(self, _: NewObject) -> Self::Output {
        ready_norm_squared(self.source, self.arguments.0)
    }
}

impl<Operand: InitializerRecipe<Vector>> Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::Norm, (Operand,)>
{
    type Output = Result<Scalar>;
    fn complete(self, _: NewObject) -> Self::Output {
        let vector = self
            .arguments
            .0
            .define_operand(std::slice::from_ref(self.source.space.coordinate_axis()))?;
        norm(self.source, &vector)
    }
}
impl Complete<NewObject> for PendingOperation<&MetricTensorState, markers::Norm, (&VectorState,)> {
    type Output = Result<ScalarState>;
    fn complete(self, _: NewObject) -> Self::Output {
        ready_norm(self.source, self.arguments.0)
    }
}

impl<Left: InitializerRecipe<Vector>, Right: InitializerRecipe<Vector>> Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::SquaredDistance, (Left, Right)>
{
    type Output = Result<Scalar>;
    fn complete(self, _: NewObject) -> Self::Output {
        let axes = std::slice::from_ref(self.source.space.coordinate_axis());
        let left = self.arguments.0.define_operand(axes)?;
        let right = self.arguments.1.define_operand(axes)?;
        let difference = (&left)
            .write_result_to(NewObject)
            .tensor_subtraction(&right)?;
        norm_squared(self.source, &difference)
    }
}
impl Complete<NewObject>
    for PendingOperation<&MetricTensorState, markers::SquaredDistance, (&VectorState, &VectorState)>
{
    type Output = Result<ScalarState>;
    fn complete(self, _: NewObject) -> Self::Output {
        let difference = self
            .arguments
            .0
            .write_result_to(NewObject)
            .tensor_subtraction(self.arguments.1)?;
        ready_norm_squared(self.source, &difference)
    }
}

impl<Left: InitializerRecipe<Vector>, Right: InitializerRecipe<Vector>> Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::Distance, (Left, Right)>
{
    type Output = Result<Scalar>;
    fn complete(self, _: NewObject) -> Self::Output {
        let axes = std::slice::from_ref(self.source.space.coordinate_axis());
        let left = self.arguments.0.define_operand(axes)?;
        let right = self.arguments.1.define_operand(axes)?;
        let difference = (&left)
            .write_result_to(NewObject)
            .tensor_subtraction(&right)?;
        norm(self.source, &difference)
    }
}
impl Complete<NewObject>
    for PendingOperation<&MetricTensorState, markers::Distance, (&VectorState, &VectorState)>
{
    type Output = Result<ScalarState>;
    fn complete(self, _: NewObject) -> Self::Output {
        let difference = self
            .arguments
            .0
            .write_result_to(NewObject)
            .tensor_subtraction(self.arguments.1)?;
        ready_norm(self.source, &difference)
    }
}

impl<Left: InitializerRecipe<Vector>, Right: InitializerRecipe<Vector>> Complete<NewObject>
    for PendingOperation<&MetricTensor, markers::Angle, (Left, Right)>
{
    type Output = Result<Scalar>;
    fn complete(self, _: NewObject) -> Self::Output {
        let axes = std::slice::from_ref(self.source.space.coordinate_axis());
        let left = self.arguments.0.define_operand(axes)?;
        let right = self.arguments.1.define_operand(axes)?;
        angle(self.source, &left, &right)
    }
}
impl Complete<NewObject>
    for PendingOperation<&MetricTensorState, markers::Angle, (&VectorState, &VectorState)>
{
    type Output = Result<ScalarState>;
    fn complete(self, _: NewObject) -> Self::Output {
        ready_angle(self.source, self.arguments.0, self.arguments.1)
    }
}
impl Complete<NewObject>
    for PendingOperation<&MetricTensorState, markers::BasisTransformation, (&BasisState,)>
{
    type Output = Result<MetricTensorState>;
    fn complete(self, _: NewObject) -> Self::Output {
        let basis = self.arguments.0;
        same_space(&self.source.space, basis.generating_map().target_space())?;
        let change = local_ready_coefficients(basis.generating_map().coefficients())?;
        let coefficients = local_ready_coefficients(&self.source.coefficients)?;
        let weighted = coefficients
            .as_ref()
            .write_result_to(NewObject)
            .matrix_multiplication(change.as_ref())?;
        let transpose = change
            .as_ref()
            .write_result_to(NewObject)
            .hermitian_transpose()?;
        let coefficients = (&transpose)
            .write_result_to(NewObject)
            .matrix_multiplication(&weighted)?;
        MetricTensorState::from_coefficients(
            basis.generating_map().source_space().clone(),
            super::metric::ready_congruence_coefficients(coefficients)?,
            self.source.dense_workspace,
        )
    }
}

/// Metadata aliases remove only local argument names; mathematical index sets and source identity stay unchanged.
fn local_coefficients(source: &Matrix) -> Result<Matrix> {
    if source.axes().iter().all(|axis| axis.name().is_none()) {
        return Ok(source.clone());
    }
    Matrix::from_tensor(
        &source
            .as_tensor()
            .reindexed_view(source.axes().iter().map(|axis| axis.without_name()))?,
    )
}

/// Retains a borrow in the common positional case; a named ready matrix uses the existing independent reindex operation.
enum LocalReadyCoefficients<'a> {
    Borrowed(&'a MatrixState),
    Owned(Box<MatrixState>),
}
impl AsRef<MatrixState> for LocalReadyCoefficients<'_> {
    fn as_ref(&self) -> &MatrixState {
        match self {
            Self::Borrowed(source) => source,
            Self::Owned(source) => source,
        }
    }
}
fn local_ready_coefficients(source: &MatrixState) -> Result<LocalReadyCoefficients<'_>> {
    if source.axes().iter().all(|axis| axis.name().is_none()) {
        return Ok(LocalReadyCoefficients::Borrowed(source));
    }
    Ok(LocalReadyCoefficients::Owned(Box::new(
        source
            .write_result_to(NewObject)
            .axis_reindexing(source.axes().iter().map(|axis| axis.without_name()))?,
    )))
}
