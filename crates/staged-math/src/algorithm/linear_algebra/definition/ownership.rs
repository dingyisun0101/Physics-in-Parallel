//! Ownership adapters reuse the factorization/solve kernels and their diagnostics.
use super::*;
use crate::{
    CodomainDestination, WriteResultTo,
    tensor::{MatrixUpdate, Vector, VectorUpdate},
};

impl<A: FactorizationAlgorithm, Destination> WriteResultTo<Destination> for Factorization<A> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl<A: FactorizationAlgorithm, Destination> WriteResultTo<Destination> for FactorizationState<A> {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}

/// Consuming construction preserves source ownership if any mathematical check fails.
macro_rules! factorization {
    ($method:ident,$algorithm:ident) => {
        impl ResultWriter<Matrix, NewObject> {
            /// Consumes the matrix definition on success; failure returns the unchanged source.
            pub fn $method(
                self,
            ) -> std::result::Result<
                Factorization<$algorithm>,
                Box<crate::OperationFailure<Matrix>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<MatrixState, NewObject> {
            /// Consumes on success; failed factorization returns the original numerical owner.
            pub fn $method(
                self,
            ) -> std::result::Result<
                FactorizationState<$algorithm>,
                Box<crate::OperationFailure<MatrixState>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
factorization!(lu_factorization, PivotedLu);
factorization!(qr_factorization, HouseholderQr);
factorization!(cholesky_factorization, CholeskyFactorization);
factorization!(singular_value_decomposition, SingularValueDecomposition);
factorization!(hermitian_eigendecomposition, HermitianEigendecomposition);
factorization!(schur_decomposition, SchurDecomposition);

/// Vector and matrix supplied results retain their checked public roles.
macro_rules! solutions {
    ($bound:ident,$method:ident,$least:literal) => {
        impl<A: $bound> ResultWriter<Factorization<A>, NewObject> {
            /// Consumes the definition on success; failure returns the original factorization recipe.
            pub fn $method<R: LinearSystemRightHandSide>(
                self,
                right: &R,
            ) -> std::result::Result<R, Box<crate::OperationFailure<Factorization<A>>>> {
                self.source
                    .solution_definition(right, $least)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<A: $bound> ResultWriter<FactorizationState<A>, NewObject> {
            /// Consumes retained factors on success; failed solving retains the original factors.
            pub fn $method<R: InitializedLinearSystemRightHandSide>(
                self,
                right: &R,
            ) -> std::result::Result<R, Box<crate::OperationFailure<FactorizationState<A>>>> {
                self.source
                    .solve(right, $least)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<A: $bound> ResultWriter<&Factorization<A>, &mut Matrix> {
            /// Defines a checked solve update into a supplied matrix definition.
            pub fn $method(self, right: &Matrix) -> Result<MatrixUpdate> {
                MatrixUpdate::from_assignment(
                    self.destination,
                    self.source.solution_definition(right, $least)?,
                )
            }
        }
        impl<A: $bound> ResultWriter<&Factorization<A>, &mut Vector> {
            /// Defines a checked solve update into a supplied vector definition.
            pub fn $method(self, right: &Vector) -> Result<VectorUpdate> {
                VectorUpdate::from_assignment(
                    self.destination,
                    self.source.solution_definition(right, $least)?,
                )
            }
        }
        impl<A: $bound> ResultWriter<&FactorizationState<A>, &mut VectorState> {
            /// Reuses retained factors and writes a verified solution into a fixed vector owner.
            pub fn $method(self, right: &VectorState) -> Result<()> {
                self.destination
                    .assign_result(&self.source.solve(right, $least)?)
            }
        }
    };
}
solutions!(LinearSystemSolver, linear_solve, false);
solutions!(LeastSquaresSolver, least_squares, true);

/// Factor extraction is independent and may consume or use already supplied storage.
macro_rules! matrix_components {($algorithm:ident;$($method:ident),*)=>{$(
    impl ResultWriter<Factorization<$algorithm>,NewObject> {
        /// Consumes the definition on success; failure preserves the shared factor recipe.
        pub fn $method(self)->std::result::Result<Matrix,Box<crate::OperationFailure<Factorization<$algorithm>>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl ResultWriter<&Factorization<$algorithm>,&mut Matrix> {
        /// Defines a factor-component assignment into the supplied matrix binding.
        pub fn $method(self)->Result<MatrixUpdate> {
            let result=ResultWriter{source:self.source,destination:NewObject}.$method()?;
            MatrixUpdate::from_assignment(self.destination,result)
        }
    }
    impl ResultWriter<FactorizationState<$algorithm>,NewObject> {
        /// Consumes on success; extraction failure returns the complete factor owner.
        pub fn $method(self)->std::result::Result<MatrixState,Box<crate::OperationFailure<FactorizationState<$algorithm>>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl ResultWriter<&FactorizationState<$algorithm>,&mut MatrixState> {
        /// Writes an independently checked factor into compatible fixed storage.
        pub fn $method(self)->Result<()> {
            let result=ResultWriter{source:self.source,destination:NewObject}.$method()?;
            self.destination.assign_result(&result)
        }
    }
)*};}
matrix_components!(PivotedLu;lower_triangular_factor,upper_triangular_factor,row_permutation,column_permutation);
matrix_components!(HouseholderQr;orthonormal_column_factor,upper_triangular_factor,column_permutation);
matrix_components!(CholeskyFactorization;lower_triangular_factor);
matrix_components!(SingularValueDecomposition;left_singular_vectors,right_singular_vectors_adjoint);
matrix_components!(HermitianEigendecomposition;eigenvectors);
matrix_components!(SchurDecomposition;schur_vectors,schur_form);

/// Real spectral results retain the source component width and require a Real result destination.
macro_rules! spectrum {
    ($algorithm:ident,$method:ident) => {
        impl ResultWriter<Factorization<$algorithm>, CodomainDestination<NewObject, Real>> {
            /// Consumes on success; failure preserves the shared factor recipe.
            pub fn $method(self) -> std::result::Result<Vector, Box<crate::OperationFailure<Factorization<$algorithm>>>> {
                ResultWriter { source: &self.source, destination: self.destination }.$method()
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&Factorization<$algorithm>, &mut Vector> {
            /// Defines an assignment of real spectral values into the supplied vector.
            pub fn $method(self) -> Result<VectorUpdate> {
                let result = ResultWriter { source: self.source, destination: NewObject.codomain::<Real>() }.$method()?;
                VectorUpdate::from_assignment(self.destination, result)
            }
        }
        impl ResultWriter<FactorizationState<$algorithm>, CodomainDestination<NewObject, Real>> {
            /// Consumes on success; failed spectral extraction returns the original factors.
            pub fn $method(
                self,
            ) -> std::result::Result<
                VectorState,
                Box<crate::OperationFailure<FactorizationState<$algorithm>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: self.destination,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&FactorizationState<$algorithm>, &mut VectorState> {
            /// Writes real spectral values only when supplied component width and index sets agree.
            pub fn $method(self) -> Result<()> {
                let result = ResultWriter {
                    source: self.source,
                    destination: NewObject.codomain::<Real>(),
                }
                .$method()?;
                self.destination.assign_result(&result)
            }
        }
    };
}
spectrum!(SingularValueDecomposition, singular_values);
spectrum!(HermitianEigendecomposition, eigenvalues);

impl ResultWriter<Matrix, CodomainDestination<NewObject, crate::domain::Complex>> {
    /// Consumes on success; a failed explicit Complex eigenproblem returns the original definition.
    pub fn eigendecomposition(
        self,
    ) -> std::result::Result<
        Factorization<GeneralEigendecomposition>,
        Box<crate::OperationFailure<Matrix>>,
    > {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .eigendecomposition()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl ResultWriter<MatrixState, CodomainDestination<NewObject, crate::domain::Complex>> {
    /// Consumes on success; a failed explicit Complex eigenproblem returns the original matrix.
    pub fn eigendecomposition(
        self,
    ) -> std::result::Result<
        FactorizationState<GeneralEigendecomposition>,
        Box<crate::OperationFailure<MatrixState>>,
    > {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .eigendecomposition()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
/// General spectral values remain Complex; extraction does not project them into Real.
macro_rules! general_component {
    ($method:ident,$output:ident,$definition:ident,$update:ident) => {
        impl ResultWriter<Factorization<GeneralEigendecomposition>, NewObject> {
            /// Consumes on success; failure preserves the shared Complex factor recipe.
            pub fn $method(
                self,
            ) -> std::result::Result<
                $definition,
                Box<crate::OperationFailure<Factorization<GeneralEigendecomposition>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&Factorization<GeneralEigendecomposition>, &mut $definition> {
            /// Defines a Complex spectral component assignment into the supplied binding.
            pub fn $method(self) -> Result<$update> {
                let result = ResultWriter {
                    source: self.source,
                    destination: NewObject,
                }
                .$method()?;
                $update::from_assignment(self.destination, result)
            }
        }
        impl ResultWriter<FactorizationState<GeneralEigendecomposition>, NewObject> {
            /// Consumes on success; failed general spectral extraction retains the original factors.
            pub fn $method(
                self,
            ) -> std::result::Result<
                $output,
                Box<crate::OperationFailure<FactorizationState<GeneralEigendecomposition>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&FactorizationState<GeneralEigendecomposition>, &mut $output> {
            /// Writes a checked general spectral component into compatible fixed storage.
            pub fn $method(self) -> Result<()> {
                let result = ResultWriter {
                    source: self.source,
                    destination: NewObject,
                }
                .$method()?;
                self.destination.assign_result(&result)
            }
        }
    };
}
general_component!(eigenvectors, MatrixState, Matrix, MatrixUpdate);
general_component!(eigenvalues, VectorState, Vector, VectorUpdate);
