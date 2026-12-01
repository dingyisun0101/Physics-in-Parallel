//! Direct solve conveniences retain the same algorithms and explicit destinations.
use super::backend::{Method, SolvePrimitive, TriangularSolve};
use crate::{
    NewObject, Result, ResultWriter,
    domain::{Axis, FieldDomain},
    object::Primitive,
    tensor::{Matrix, MatrixState, MatrixUpdate, Tensor, TensorState},
};

/// Validates operator/RHS indices once, before lowering any numerical work.
fn output_axes(operator: &[Axis], right: &[Axis], square: bool) -> Result<Vec<Axis>> {
    if operator[0].index_set() != right[0].index_set()
        || (square && operator[0].index_set() != operator[1].index_set())
    {
        return Err(crate::Error::new(
            crate::ErrorKind::Indices,
            "linear solve requires matching operator/RHS row indices and the declared square operator",
        ));
    }
    let axes = vec![operator[1].clone(), right[1].clone()];
    crate::domain::validate_axes(&axes)?;
    Ok(axes)
}
fn define<D: FieldDomain>(
    source: &Matrix<D>,
    right: &Matrix<D>,
    square: bool,
    operation: impl Primitive + 'static,
) -> Result<Matrix<D>> {
    let definition = crate::object::ObjectDefinition::primitive(
        output_axes(source.axes(), right.axes(), square)?.into(),
        vec![
            crate::preparation::CapturedObject::new(source.as_tensor().definition.clone()),
            crate::preparation::CapturedObject::new(right.as_tensor().definition.clone()),
        ],
        operation,
    )?;
    Matrix::from_tensor(&Tensor::from_definition(definition))
}
fn execute<D: FieldDomain>(
    source: &MatrixState<D>,
    right: &MatrixState<D>,
    square: bool,
    operation: impl Primitive,
) -> Result<MatrixState<D>> {
    let mut output = source.as_tensor().bound_metadata().clone();
    output.axes = output_axes(source.axes(), right.axes(), square)?.into();
    let instance = crate::preparation::ready_binary(
        &*source.as_tensor().instance()?,
        source.as_tensor().bound_metadata(),
        &*right.as_tensor().instance()?,
        right.as_tensor().bound_metadata(),
        output,
        operation,
    )?;
    MatrixState::from_tensor_state(TensorState::from_instance(instance))
}
/// Defines all ownership destinations around one selected system algorithm.
macro_rules! system_method {
    ($method:ident,$square:literal,$operation:expr,$documentation:literal) => {
        impl<D: FieldDomain> ResultWriter<&Matrix<D>, NewObject> {
            #[doc=$documentation]
            pub fn $method(self, right: &Matrix<D>) -> Result<Matrix<D>> {
                define(self.source, right, $square, $operation)
            }
        }
        impl<D: FieldDomain> ResultWriter<&MatrixState<D>, NewObject> {
            #[doc=$documentation]
            pub fn $method(self, right: &MatrixState<D>) -> Result<MatrixState<D>> {
                execute(self.source, right, $square, $operation)
            }
        }
        impl<D: FieldDomain> ResultWriter<&Matrix<D>, &mut Matrix<D>> {
            /// Describes a solve into an existing compatible destination without a silent cast.
            pub fn $method(self, right: &Matrix<D>) -> Result<MatrixUpdate<D>> {
                let values = ResultWriter {
                    source: self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                MatrixUpdate::from_assignment(self.destination, values)
            }
        }
        impl<D: FieldDomain> ResultWriter<&mut Matrix<D>, crate::ThisObject> {
            /// Describes a retained solve update; the result must fit this object's fixed indices.
            pub fn $method(self, right: &Matrix<D>) -> Result<MatrixUpdate<D>> {
                let values = ResultWriter {
                    source: &*self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                MatrixUpdate::from_assignment(self.source, values)
            }
        }
        impl<D: FieldDomain> ResultWriter<&MatrixState<D>, &mut MatrixState<D>> {
            /// Computes a checked solve before writing into supplied fixed-shape storage.
            pub fn $method(self, right: &MatrixState<D>) -> Result<()> {
                let result = ResultWriter {
                    source: self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                self.destination.assign_state(&result)
            }
        }
        impl<D: FieldDomain> ResultWriter<&mut MatrixState<D>, crate::ThisObject> {
            /// Replaces values after a complete checked solve; numerical errors preserve this owner.
            pub fn $method(self, right: &MatrixState<D>) -> Result<()> {
                let result = ResultWriter {
                    source: &*self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                self.source.assign_state(&result)
            }
        }
        impl<D: FieldDomain> ResultWriter<Matrix<D>, NewObject> {
            /// Consumes the operator definition on success; failure recovers it unchanged.
            pub fn $method(
                self,
                right: &Matrix<D>,
            ) -> std::result::Result<Matrix<D>, Box<crate::OperationFailure<Matrix<D>>>> {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method(right)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<D: FieldDomain> ResultWriter<MatrixState<D>, NewObject> {
            /// Consumes on success; an unsuccessful solve returns the original operator owner.
            pub fn $method(
                self,
                right: &MatrixState<D>,
            ) -> std::result::Result<MatrixState<D>, Box<crate::OperationFailure<MatrixState<D>>>>
            {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method(right)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
system_method!(
    linear_solve,
    true,
    SolvePrimitive {
        method: Method::Lu,
        maximum_iterations: 10_000,
        least_squares: false
    },
    "Solves a square system with full-pivot LU; retain explicit factors for repeated solves."
);
system_method!(
    positive_definite_solve,
    true,
    SolvePrimitive {
        method: Method::Cholesky,
        maximum_iterations: 10_000,
        least_squares: false
    },
    "Solves a Hermitian positive-definite system with checked Cholesky assumptions."
);
system_method!(
    least_squares,
    false,
    SolvePrimitive {
        method: Method::Svd,
        maximum_iterations: 10_000,
        least_squares: true
    },
    "Computes the rank-thresholded minimum-norm least-squares solution by thin SVD."
);
system_method!(
    lower_triangular_solve,
    true,
    TriangularSolve { upper: false },
    "Solves by forward substitution, checking the declared lower triangle and nonzero diagonal."
);
system_method!(
    upper_triangular_solve,
    true,
    TriangularSolve { upper: true },
    "Solves by back substitution, checking the declared upper triangle and nonzero diagonal."
);
