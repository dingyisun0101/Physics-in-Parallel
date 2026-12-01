//! Ownership adapters reuse the factorization/solve kernels and their diagnostics.
use super::*;
use crate::{
    CodomainDestination, WriteResultTo,
    tensor::{MatrixUpdate, Vector, VectorUpdate},
};

impl<D: FieldDomain, A: FactorizationAlgorithm, Destination> WriteResultTo<Destination>
    for Factorization<D, A>
{
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl<D: FieldDomain, A: FactorizationAlgorithm, Destination> WriteResultTo<Destination>
    for FactorizationState<D, A>
{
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
        impl<D: FieldDomain> ResultWriter<Matrix<D>, NewObject> {
            /// Consumes the matrix definition on success; failure returns the unchanged source.
            pub fn $method(
                self,
            ) -> std::result::Result<
                Factorization<D, $algorithm>,
                Box<crate::OperationFailure<Matrix<D>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<D: FieldDomain> ResultWriter<MatrixState<D>, NewObject> {
            /// Consumes on success; failed factorization returns the original numerical owner.
            pub fn $method(
                self,
            ) -> std::result::Result<
                FactorizationState<D, $algorithm>,
                Box<crate::OperationFailure<MatrixState<D>>>,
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
        impl<D: FieldDomain, A: $bound> ResultWriter<Factorization<D, A>, NewObject> {
            /// Consumes the definition on success; failure returns the original factorization recipe.
            pub fn $method<R: LinearSystemRightHandSide<D>>(
                self,
                right: &R,
            ) -> std::result::Result<R, Box<crate::OperationFailure<Factorization<D, A>>>> {
                self.source
                    .solution_definition(right, $least)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<D: FieldDomain, A: $bound> ResultWriter<FactorizationState<D, A>, NewObject> {
            /// Consumes retained factors on success; failed solving retains the original factors.
            pub fn $method<R: InitializedLinearSystemRightHandSide<D>>(
                self,
                right: &R,
            ) -> std::result::Result<R, Box<crate::OperationFailure<FactorizationState<D, A>>>>
            {
                self.source
                    .solve(right, $least)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<D: FieldDomain, A: $bound> ResultWriter<&Factorization<D, A>, &mut Matrix<D>> {
            /// Defines a checked solve update into a supplied matrix definition.
            pub fn $method(self, right: &Matrix<D>) -> Result<MatrixUpdate<D>> {
                MatrixUpdate::from_assignment(
                    self.destination,
                    self.source.solution_definition(right, $least)?,
                )
            }
        }
        impl<D: FieldDomain, A: $bound> ResultWriter<&Factorization<D, A>, &mut Vector<D>> {
            /// Defines a checked solve update into a supplied vector definition.
            pub fn $method(self, right: &Vector<D>) -> Result<VectorUpdate<D>> {
                VectorUpdate::from_assignment(
                    self.destination,
                    self.source.solution_definition(right, $least)?,
                )
            }
        }
        impl<D: FieldDomain, A: $bound>
            ResultWriter<&FactorizationState<D, A>, &mut VectorState<D>>
        {
            /// Reuses retained factors and writes a verified solution into a fixed vector owner.
            pub fn $method(self, right: &VectorState<D>) -> Result<()> {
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
    impl<D:FieldDomain> ResultWriter<FactorizationState<D,$algorithm>,NewObject> {
        /// Consumes on success; extraction failure returns the complete factor owner.
        pub fn $method(self)->std::result::Result<MatrixState<D>,Box<crate::OperationFailure<FactorizationState<D,$algorithm>>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method().map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl<D:FieldDomain> ResultWriter<&FactorizationState<D,$algorithm>,&mut MatrixState<D>> {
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
        impl<D: FieldDomain>
            ResultWriter<FactorizationState<D, $algorithm>, CodomainDestination<NewObject, Real>>
        {
            /// Consumes on success; failed spectral extraction returns the original factors.
            pub fn $method(
                self,
            ) -> std::result::Result<
                VectorState<Real>,
                Box<crate::OperationFailure<FactorizationState<D, $algorithm>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: self.destination,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl<D: FieldDomain>
            ResultWriter<&FactorizationState<D, $algorithm>, &mut VectorState<Real>>
        {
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

impl<D: FieldDomain>
    ResultWriter<Matrix<D>, CodomainDestination<NewObject, crate::domain::Complex>>
{
    /// Consumes on success; a failed explicit Complex eigenproblem returns the original definition.
    pub fn eigendecomposition(
        self,
    ) -> std::result::Result<
        Factorization<crate::domain::Complex, GeneralEigendecomposition>,
        Box<crate::OperationFailure<Matrix<D>>>,
    > {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .eigendecomposition()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: FieldDomain>
    ResultWriter<MatrixState<D>, CodomainDestination<NewObject, crate::domain::Complex>>
{
    /// Consumes on success; a failed explicit Complex eigenproblem returns the original matrix.
    pub fn eigendecomposition(
        self,
    ) -> std::result::Result<
        FactorizationState<crate::domain::Complex, GeneralEigendecomposition>,
        Box<crate::OperationFailure<MatrixState<D>>>,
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
    ($method:ident,$output:ident) => {
        impl
            ResultWriter<
                FactorizationState<crate::domain::Complex, GeneralEigendecomposition>,
                NewObject,
            >
        {
            /// Consumes on success; failed general spectral extraction retains the original factors.
            pub fn $method(
                self,
            ) -> std::result::Result<
                $output<crate::domain::Complex>,
                Box<
                    crate::OperationFailure<
                        FactorizationState<crate::domain::Complex, GeneralEigendecomposition>,
                    >,
                >,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
        impl
            ResultWriter<
                &FactorizationState<crate::domain::Complex, GeneralEigendecomposition>,
                &mut $output<crate::domain::Complex>,
            >
        {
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
general_component!(eigenvectors, MatrixState);
general_component!(eigenvalues, VectorState);
