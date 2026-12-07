//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::CategoryCounts, (crate::domain::Axis,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (categories,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.category_counts(categories)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::CategoryCounts, (crate::domain::Axis,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (categories,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.category_counts(categories)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::CategoryCounts, (crate::domain::Axis,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (categories,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.category_counts(categories)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::CategoryCounts, (crate::domain::Axis,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (categories,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.category_counts(categories)
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::CategoryCounts, (crate::domain::Axis,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (categories,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.category_counts(categories)
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::CategoryCounts, (crate::domain::Axis,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (categories,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.category_counts(categories)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::ColumnPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.column_permutation()
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::IntegerArithmetic] (&'binding0 crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::Conversion<R>, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::sampling::WeightedDistribution>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conversion::<R>()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Eigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Eigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigendecomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Eigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigendecomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Eigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvalues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvalues()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, crate::destination::markers::Eigenvectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.eigenvectors()
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::IntegerArithmetic] (&'binding0 crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::ExactConversion<R>, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::sampling::WeightedDistribution>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exact_conversion::<R>()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LeastSquaresSolver] (&'binding0 crate::algorithm::Factorization<A>, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LeastSquaresSolver] (&'binding0 crate::algorithm::Factorization<A>, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, A: crate::algorithm::LeastSquaresSolver, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::algorithm::Factorization<A>, crate::destination::markers::LeastSquares, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LeastSquaresSolver] (&'binding0 crate::algorithm::FactorizationState<A>, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LeastSquaresSolver] (&'binding0 crate::algorithm::FactorizationState<A>, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, A: crate::algorithm::LeastSquaresSolver, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::algorithm::FactorizationState<A>, crate::destination::markers::LeastSquares, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, A: crate::algorithm::LeastSquaresSolver, R: crate::algorithm::LinearSystemRightHandSide] (crate::algorithm::Factorization<A>, crate::destination::markers::LeastSquares, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::algorithm::Factorization<A>>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, A: crate::algorithm::LeastSquaresSolver, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::algorithm::FactorizationState<A>, crate::destination::markers::LeastSquares, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::algorithm::FactorizationState<A>>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::LeftSingularVectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.left_singular_vectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::LeftSingularVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.left_singular_vectors()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::LeftSingularVectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.left_singular_vectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::LeftSingularVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.left_singular_vectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::LeftSingularVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.left_singular_vectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::LeftSingularVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.left_singular_vectors()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LinearSystemSolver] (&'binding0 crate::algorithm::Factorization<A>, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LinearSystemSolver] (&'binding0 crate::algorithm::Factorization<A>, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, A: crate::algorithm::LinearSystemSolver, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::algorithm::Factorization<A>, crate::destination::markers::LinearSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LinearSystemSolver] (&'binding0 crate::algorithm::FactorizationState<A>, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, A: crate::algorithm::LinearSystemSolver] (&'binding0 crate::algorithm::FactorizationState<A>, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, A: crate::algorithm::LinearSystemSolver, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::algorithm::FactorizationState<A>, crate::destination::markers::LinearSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, A: crate::algorithm::LinearSystemSolver, R: crate::algorithm::LinearSystemRightHandSide] (crate::algorithm::Factorization<A>, crate::destination::markers::LinearSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::algorithm::Factorization<A>>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, A: crate::algorithm::LinearSystemSolver, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::algorithm::FactorizationState<A>, crate::destination::markers::LinearSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::algorithm::FactorizationState<A>>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::LowerTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LuFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::PivotedLu>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LuFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::LuFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::PivotedLu>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::LuFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::OrthonormalColumnFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.orthonormal_column_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::OrthonormalColumnFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.orthonormal_column_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::OrthonormalColumnFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.orthonormal_column_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::OrthonormalColumnFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.orthonormal_column_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::OrthonormalColumnFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.orthonormal_column_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::OrthonormalColumnFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.orthonormal_column_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::QrFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::QrFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::QrFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::QrFactorization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::RightSingularVectorsAdjoint, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.right_singular_vectors_adjoint()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::RightSingularVectorsAdjoint, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.right_singular_vectors_adjoint()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::RightSingularVectorsAdjoint, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.right_singular_vectors_adjoint()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::RightSingularVectorsAdjoint, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.right_singular_vectors_adjoint()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::RightSingularVectorsAdjoint, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.right_singular_vectors_adjoint()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::RightSingularVectorsAdjoint, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.right_singular_vectors_adjoint()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::RowPermutation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.row_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::RowPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.row_permutation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::RowPermutation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.row_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::RowPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.row_permutation()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::RowPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.row_permutation()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::RowPermutation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.row_permutation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurForm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_form()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurForm, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_form()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurForm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_form()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurForm, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_form()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurForm, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_form()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurForm, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_form()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurVectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_vectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_vectors()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurVectors, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_vectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_vectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_vectors()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, crate::destination::markers::SchurVectors, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.schur_vectors()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::SingularValues, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_values()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::SingularValues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_values()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::SingularValues, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_values()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::SingularValues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_values()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::SingularValues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_values()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, crate::destination::markers::SingularValues, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.singular_values()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::Factorization<crate::algorithm::PivotedLu>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::algorithm::Factorization<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    [] (crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, crate::destination::markers::UpperTriangularFactor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_factor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding1 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding0 R,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: Into<crate::domain::Index>] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightReplacement, (Argument0,&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::algorithm::sampling::WeightedDistributionState;
    crate::Result<()>; []; |self, destination| {
        let (item,weight,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_replacement(item,weight)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::Index>] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightReplacement, (Argument0,&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::sampling::WeightedDistributionState>; []; |self, destination| {
        let (item,weight,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_replacement(item,weight)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::Index>] (&'binding0 mut crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightReplacement, (Argument0,&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (item,weight,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_replacement(item,weight)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::Index>] (crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightReplacement, (Argument0,&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::sampling::WeightedDistributionState, Box<crate::OperationFailure<crate::algorithm::sampling::WeightedDistributionState>>>; []; |self, destination| {
        let (item,weight,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_replacement(item,weight)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: Into<crate::domain::Index>, Argument1: Into<crate::domain::Index>] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightTransfer, (Argument0,Argument1,&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::algorithm::sampling::WeightedDistributionState;
    crate::Result<()>; []; |self, destination| {
        let (from,to,amount,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_transfer(from,to,amount)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::Index>, Argument1: Into<crate::domain::Index>] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightTransfer, (Argument0,Argument1,&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::sampling::WeightedDistributionState>; []; |self, destination| {
        let (from,to,amount,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_transfer(from,to,amount)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::Index>, Argument1: Into<crate::domain::Index>] (&'binding0 mut crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightTransfer, (Argument0,Argument1,&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (from,to,amount,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_transfer(from,to,amount)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::Index>, Argument1: Into<crate::domain::Index>] (crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightTransfer, (Argument0,Argument1,&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::sampling::WeightedDistributionState, Box<crate::OperationFailure<crate::algorithm::sampling::WeightedDistributionState>>>; []; |self, destination| {
        let (from,to,amount,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_transfer(from,to,amount)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::WeightVector, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_vector()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightVector, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weight_vector()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::WeightedSampling, (&'binding1 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::sampling::SampledIndex>; []; |self, destination| {
        let (random,coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling(random,coordinates)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightedSampling, (&'binding1 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::domain::Index>; []; |self, destination| {
        let (random,coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling(random,coordinates)
    }
}
crate::destination::completion! {
    ['binding0] (crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::WeightedSampling, (&'binding0 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::sampling::SampledIndex, Box<crate::OperationFailure<crate::algorithm::sampling::WeightedDistribution>>>; []; |self, destination| {
        let (random,coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling(random,coordinates)
    }
}
crate::destination::completion! {
    ['binding0] (crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightedSampling, (&'binding0 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::domain::Index, Box<crate::OperationFailure<crate::algorithm::sampling::WeightedDistributionState>>>; []; |self, destination| {
        let (random,coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling(random,coordinates)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::Index>] (&'binding0 crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::WeightedSamplingExcluding, (&'binding1 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::sampling::SampledIndex>; []; |self, destination| {
        let (random,coordinates,excluded,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling_excluding(random,coordinates,excluded)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::Index>] (&'binding0 crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightedSamplingExcluding, (&'binding1 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::domain::Index>; []; |self, destination| {
        let (random,coordinates,excluded,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling_excluding(random,coordinates,excluded)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::Index>] (crate::algorithm::sampling::WeightedDistribution, crate::destination::markers::WeightedSamplingExcluding, (&'binding0 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::sampling::SampledIndex, Box<crate::OperationFailure<crate::algorithm::sampling::WeightedDistribution>>>; []; |self, destination| {
        let (random,coordinates,excluded,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling_excluding(random,coordinates,excluded)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::Index>] (crate::algorithm::sampling::WeightedDistributionState, crate::destination::markers::WeightedSamplingExcluding, (&'binding0 crate::algorithm::random::IndexedRng,crate::algorithm::sampling::SamplingCoordinates,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::domain::Index, Box<crate::OperationFailure<crate::algorithm::sampling::WeightedDistributionState>>>; []; |self, destination| {
        let (random,coordinates,excluded,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_sampling_excluding(random,coordinates,excluded)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::CholeskyFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.cholesky_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Eigendecomposition, (), crate::destination::pending::DenseWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Eigendecomposition, (), crate::destination::pending::DenseWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::HermitianEigendecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.hermitian_eigendecomposition()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::Vector,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::LeastSquares, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::LeastSquares, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.least_squares::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::LinearSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::LinearSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.linear_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::LowerTriangularSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::LowerTriangularSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lower_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LuFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::PivotedLu>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LuFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::LuFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::PivotedLu>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::LuFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.lu_factorization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::PositiveDefiniteSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::PositiveDefiniteSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.positive_definite_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::QrFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::QrFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::QrFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::HouseholderQr>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::QrFactorization, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.qr_factorization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SchurDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.schur_decomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SingularValueDecomposition, (), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.singular_value_decomposition()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::Vector,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::LinearSystemRightHandSide] (&'binding0 crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::DenseWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::algorithm::InitializedLinearSystemRightHandSide] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding1 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    crate::Result<R>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::DenseWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::LinearSystemRightHandSide] (crate::tensor::Matrix, crate::destination::markers::UpperTriangularSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve::<R>(right)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::algorithm::InitializedLinearSystemRightHandSide] (crate::tensor::MatrixState, crate::destination::markers::UpperTriangularSolve, (&'binding0 R,), crate::destination::pending::DenseWorkspace) => crate::NewObject;
    std::result::Result<R, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination).with_dense_workspace();
        writer.upper_triangular_solve::<R>(right)
    }
}
impl crate::destination::source::Source for crate::algorithm::sampling::WeightedDistribution {}
impl crate::destination::source::Source for crate::algorithm::sampling::WeightedDistributionState {}
impl<A: crate::algorithm::FactorizationAlgorithm> crate::destination::source::Source
    for crate::algorithm::Factorization<A>
{
}
impl<A: crate::algorithm::FactorizationAlgorithm> crate::destination::source::Source
    for crate::algorithm::FactorizationState<A>
{
}
impl crate::destination::source::Supports<crate::destination::markers::CategoryCounts>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::CategoryCounts>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CategoryCounts>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::CategoryCounts>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CholeskyFactorization>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::CholeskyFactorization>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CholeskyFactorization>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::CholeskyFactorization>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for &crate::algorithm::Factorization<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for &crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for &crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for &crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for crate::algorithm::Factorization<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ColumnPermutation>
    for crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigendecomposition>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigendecomposition>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigendecomposition>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigendecomposition>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for &crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for &crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for &crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for &crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvalues>
    for crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for &crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for &crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for &crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for &crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for crate::algorithm::Factorization<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for crate::algorithm::Factorization<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for crate::algorithm::FactorizationState<crate::algorithm::GeneralEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Eigenvectors>
    for crate::algorithm::FactorizationState<crate::algorithm::HermitianEigendecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianEigendecomposition>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianEigendecomposition>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianEigendecomposition>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianEigendecomposition>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeftSingularVectors>
    for &crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeftSingularVectors>
    for &crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeftSingularVectors>
    for crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LeftSingularVectors>
    for crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for &crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for &crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for &crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for &crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for crate::algorithm::Factorization<crate::algorithm::CholeskyFactorization>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for crate::algorithm::FactorizationState<crate::algorithm::CholeskyFactorization>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularFactor>
    for crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularSolve>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularSolve>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularSolve>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularSolve>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularSolve>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LowerTriangularSolve>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LuFactorization>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LuFactorization>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LuFactorization>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LuFactorization>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::OrthonormalColumnFactor>
    for &crate::algorithm::Factorization<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::OrthonormalColumnFactor>
    for &crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::OrthonormalColumnFactor>
    for crate::algorithm::Factorization<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::OrthonormalColumnFactor>
    for crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::PositiveDefiniteSolve>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::PositiveDefiniteSolve>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::PositiveDefiniteSolve>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::PositiveDefiniteSolve>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::PositiveDefiniteSolve>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::PositiveDefiniteSolve>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::QrFactorization>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::QrFactorization>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::QrFactorization>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::QrFactorization>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::RightSingularVectorsAdjoint>
    for &crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RightSingularVectorsAdjoint>
    for &crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RightSingularVectorsAdjoint>
    for crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RightSingularVectorsAdjoint>
    for crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RowPermutation>
    for &crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RowPermutation>
    for &crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RowPermutation>
    for crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::RowPermutation>
    for crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurDecomposition>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurDecomposition>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurDecomposition>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurDecomposition>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurForm>
    for &crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurForm>
    for &crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurForm>
    for crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurForm>
    for crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurVectors>
    for &crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurVectors>
    for &crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurVectors>
    for crate::algorithm::Factorization<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SchurVectors>
    for crate::algorithm::FactorizationState<crate::algorithm::SchurDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValueDecomposition>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValueDecomposition>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValueDecomposition>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValueDecomposition>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValues>
    for &crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValues>
    for &crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValues>
    for crate::algorithm::Factorization<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SingularValues>
    for crate::algorithm::FactorizationState<crate::algorithm::SingularValueDecomposition>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for &crate::algorithm::Factorization<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for &crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for &crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for &crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for crate::algorithm::Factorization<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for crate::algorithm::Factorization<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for crate::algorithm::FactorizationState<crate::algorithm::HouseholderQr>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularFactor>
    for crate::algorithm::FactorizationState<crate::algorithm::PivotedLu>
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularSolve>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularSolve>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularSolve>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularSolve>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularSolve>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::UpperTriangularSolve>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightReplacement>
    for &crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightReplacement>
    for &mut crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightReplacement>
    for crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightTransfer>
    for &crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightTransfer>
    for &mut crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightTransfer>
    for crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightVector>
    for &crate::algorithm::sampling::WeightedDistribution
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightVector>
    for &crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSampling>
    for &crate::algorithm::sampling::WeightedDistribution
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSampling>
    for &crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSampling>
    for crate::algorithm::sampling::WeightedDistribution
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSampling>
    for crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSamplingExcluding>
    for &crate::algorithm::sampling::WeightedDistribution
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSamplingExcluding>
    for &crate::algorithm::sampling::WeightedDistributionState
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSamplingExcluding>
    for crate::algorithm::sampling::WeightedDistribution
{
}
impl crate::destination::source::Supports<crate::destination::markers::WeightedSamplingExcluding>
    for crate::algorithm::sampling::WeightedDistributionState
{
}
impl<A: crate::algorithm::LeastSquaresSolver>
    crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for &crate::algorithm::Factorization<A>
{
}
impl<A: crate::algorithm::LeastSquaresSolver>
    crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for &crate::algorithm::FactorizationState<A>
{
}
impl<A: crate::algorithm::LeastSquaresSolver>
    crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for crate::algorithm::Factorization<A>
{
}
impl<A: crate::algorithm::LeastSquaresSolver>
    crate::destination::source::Supports<crate::destination::markers::LeastSquares>
    for crate::algorithm::FactorizationState<A>
{
}
impl<A: crate::algorithm::LinearSystemSolver>
    crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for &crate::algorithm::Factorization<A>
{
}
impl<A: crate::algorithm::LinearSystemSolver>
    crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for &crate::algorithm::FactorizationState<A>
{
}
impl<A: crate::algorithm::LinearSystemSolver>
    crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for crate::algorithm::Factorization<A>
{
}
impl<A: crate::algorithm::LinearSystemSolver>
    crate::destination::source::Supports<crate::destination::markers::LinearSolve>
    for crate::algorithm::FactorizationState<A>
{
}
impl<Parameter0: crate::scalar::IntegerArithmetic>
    crate::destination::source::Supports<crate::destination::markers::Conversion<Parameter0>>
    for &crate::algorithm::sampling::WeightedDistribution
{
}
impl<Parameter0: crate::scalar::IntegerArithmetic>
    crate::destination::source::Supports<crate::destination::markers::ExactConversion<Parameter0>>
    for &crate::algorithm::sampling::WeightedDistribution
{
}
