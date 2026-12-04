//! Direct solve conveniences retain the same algorithms and explicit destinations.
use super::backend::{Method, SolvePrimitive, TriangularSolve};
use super::right_hand_side::{
    InitializedLinearSystemRightHandSide, LinearSystemRightHandSide, solution_axes,
};
use super::workspace::DenseWorkspaceWriter;
use crate::{
    NewObject, Result, ResultWriter,
    object::Primitive,
    tensor::{
        Matrix, MatrixState, MatrixUpdate, Tensor, TensorState, Vector, VectorState, VectorUpdate,
    },
};

fn define<R: LinearSystemRightHandSide>(
    source: &Matrix,
    right: &R,
    square: bool,
    operation: impl Primitive + 'static,
) -> Result<R> {
    let right = right.rhs_tensor();
    let definition = crate::object::InferredDefinition::primitive(
        solution_axes(source.axes(), right.axes(), square)?.into(),
        vec![
            crate::preparation::CapturedObject::new(source.as_tensor().definition.clone()),
            crate::preparation::CapturedObject::new(right.definition.clone()),
        ],
        operation,
    )?;
    R::solution(Tensor::from_definition(definition))
}
fn execute<R: InitializedLinearSystemRightHandSide>(
    source: &MatrixState,
    right: &R,
    square: bool,
    operation: impl Primitive,
) -> Result<R> {
    let right = right.rhs_tensor();
    let mut output = source.as_tensor().bound_metadata().clone();
    output.axes = solution_axes(source.axes(), right.axes(), square)?.into();
    let instance = crate::preparation::ready_binary(
        &*source.as_tensor().instance()?,
        source.as_tensor().bound_metadata(),
        &*right.instance()?,
        right.bound_metadata(),
        output,
        operation,
    )?;
    R::solution(TensorState::from_instance(instance))
}
/// Defines all ownership destinations around one selected system algorithm.
macro_rules! system_method {
    ($writer:ident,$dense:literal,$method:ident,$square:literal,$operation:expr,$documentation:literal) => {
        impl $writer<&Matrix, NewObject> {
            #[doc=$documentation]
            pub fn $method<R: LinearSystemRightHandSide>(self, right: &R) -> Result<R> {
                define(
                    self.source,
                    right,
                    $square,
                    ($operation).allow_dense_workspace($dense),
                )
            }
        }
        impl $writer<&MatrixState, NewObject> {
            #[doc=$documentation]
            pub fn $method<R: InitializedLinearSystemRightHandSide>(self, right: &R) -> Result<R> {
                execute(
                    self.source,
                    right,
                    $square,
                    ($operation).allow_dense_workspace($dense),
                )
            }
        }
        impl $writer<&Matrix, &mut Matrix> {
            /// Describes a solve into an existing compatible destination without a silent cast.
            pub fn $method(self, right: &Matrix) -> Result<MatrixUpdate> {
                let values = $writer {
                    source: self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                MatrixUpdate::from_assignment(self.destination, values)
            }
        }
        impl $writer<&mut Matrix, crate::ThisObject> {
            /// Describes a retained solve update; the result must fit this object's fixed indices.
            pub fn $method(self, right: &Matrix) -> Result<MatrixUpdate> {
                let values = $writer {
                    source: &*self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                MatrixUpdate::from_assignment(self.source, values)
            }
        }
        impl $writer<&MatrixState, &mut MatrixState> {
            /// Computes a checked solve before writing into supplied fixed-shape storage.
            pub fn $method(self, right: &MatrixState) -> Result<()> {
                let result = $writer {
                    source: self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                self.destination.assign_state(&result)
            }
        }
        impl $writer<&Matrix, &mut Vector> {
            /// Defines a vector solve into an existing compatible vector destination.
            pub fn $method(self, right: &Vector) -> Result<VectorUpdate> {
                let values = $writer {
                    source: self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                VectorUpdate::from_assignment(self.destination, values)
            }
        }
        impl $writer<&MatrixState, &mut VectorState> {
            /// Writes a checked vector solution without changing the destination's binding.
            pub fn $method(self, right: &VectorState) -> Result<()> {
                let values = $writer {
                    source: self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                self.destination.assign_result(&values)
            }
        }
        impl $writer<&mut MatrixState, crate::ThisObject> {
            /// Replaces values after a complete checked solve; numerical errors preserve this owner.
            pub fn $method(self, right: &MatrixState) -> Result<()> {
                let result = $writer {
                    source: &*self.source,
                    destination: NewObject,
                }
                .$method(right)?;
                self.source.assign_state(&result)
            }
        }
        impl $writer<Matrix, NewObject> {
            /// Consumes the operator definition on success; failure recovers it unchanged.
            pub fn $method<R: LinearSystemRightHandSide>(
                self,
                right: &R,
            ) -> std::result::Result<R, Box<crate::OperationFailure<Matrix>>> {
                $writer {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method(right)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl $writer<MatrixState, NewObject> {
            /// Consumes on success; an unsuccessful solve returns the original operator owner.
            pub fn $method<R: InitializedLinearSystemRightHandSide>(
                self,
                right: &R,
            ) -> std::result::Result<R, Box<crate::OperationFailure<MatrixState>>> {
                $writer {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method(right)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
macro_rules! workspace_system {
    ($($arguments:tt)*) => {
        system_method!(ResultWriter, false, $($arguments)*);
        system_method!(DenseWorkspaceWriter, true, $($arguments)*);
    };
}
workspace_system!(
    linear_solve,
    true,
    SolvePrimitive {
        dense_workspace: false,
        method: Method::Lu,
        maximum_iterations: 10_000,
        least_squares: false
    },
    "Solves a square system with full-pivot LU; retain explicit factors for repeated solves."
);
workspace_system!(
    positive_definite_solve,
    true,
    SolvePrimitive {
        dense_workspace: false,
        method: Method::Cholesky,
        maximum_iterations: 10_000,
        least_squares: false
    },
    "Solves a Hermitian positive-definite system with checked Cholesky assumptions."
);
workspace_system!(
    least_squares,
    false,
    SolvePrimitive {
        dense_workspace: false,
        method: Method::Svd,
        maximum_iterations: 10_000,
        least_squares: true
    },
    "Computes the rank-thresholded minimum-norm least-squares solution by thin SVD."
);
workspace_system!(
    lower_triangular_solve,
    true,
    TriangularSolve { upper: false },
    "Solves by forward substitution, checking the declared lower triangle and nonzero diagonal."
);
workspace_system!(
    upper_triangular_solve,
    true,
    TriangularSolve { upper: true },
    "Solves by back substitution, checking the declared upper triangle and nonzero diagonal."
);
