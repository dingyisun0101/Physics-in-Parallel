//! One operation-description grammar; destination selection completes exactly one operation.
use super::{markers, pending::PendingOperation};
/// Describes mathematical work without executing it or choosing a result destination.
///
/// Borrow the source, borrow it exclusively for an in-place result, or move it
/// for consuming semantics. Always finish with `write_result_to(destination)`.
/// The pending value cannot be initialized, observed or executed. Completion
/// checks the supported source, argument and destination combination at compile
/// time, then applies its ordinary mathematical validation.
pub trait MathematicalOperations: super::source::Source + Sized {
    /// Takes absolute value in the supported Real or Integer domain.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn absolute_value(self) -> PendingOperation<Self, markers::AbsoluteValue, ()>
    where
        Self: super::source::Supports<markers::AbsoluteValue>,
    {
        PendingOperation::new(self, ())
    }
    /// Copies the source values into the explicitly selected compatible destination.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn assignment(self) -> PendingOperation<Self, markers::Assignment, ()>
    where
        Self: super::source::Supports<markers::Assignment>,
    {
        PendingOperation::new(self, ())
    }
    /// Normalizes each vector along the selected component axis, rejecting zero vectors.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_euclidean_normalization<Argument0>(
        self,
        name: Argument0,
    ) -> PendingOperation<Self, markers::AxisEuclideanNormalization, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisEuclideanNormalization>,
    {
        PendingOperation::new(self, (name,))
    }
    /// Computes a Real Euclidean norm for each vector along the selected component axis.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_euclidean_norms<Argument0>(
        self,
        name: Argument0,
    ) -> PendingOperation<Self, markers::AxisEuclideanNorms, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisEuclideanNorms>,
    {
        PendingOperation::new(self, (name,))
    }
    /// Reorders tensor arguments by the supplied axis selectors without changing their index sets.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_permutation<Argument0>(
        self,
        names: Argument0,
    ) -> PendingOperation<Self, markers::AxisPermutation, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisPermutation>,
    {
        PendingOperation::new(self, (names,))
    }
    /// Reexpresses each argument on an explicitly compatible ordered index set.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_reindexing<Argument0>(
        self,
        axes: Argument0,
    ) -> PendingOperation<Self, markers::AxisReindexing, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisReindexing>,
    {
        PendingOperation::new(self, (axes,))
    }
    /// Changes local tensor argument names while retaining their ordered indices.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_renaming<Argument0>(
        self,
        renamings: Argument0,
    ) -> PendingOperation<Self, markers::AxisRenaming, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisRenaming>,
    {
        PendingOperation::new(self, (renamings,))
    }
    /// Scales vectors along one component axis by scalars indexed by all remaining axes.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_scalar_multiplication<Argument0, Argument1>(
        self,
        component_axis: Argument0,
        scales: Argument1,
    ) -> PendingOperation<Self, markers::AxisScalarMultiplication, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::AxisScalarMultiplication>,
    {
        PendingOperation::new(self, (component_axis, scales))
    }
    /// Computes a Real squared Euclidean norm along the selected component axis.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_squared_euclidean_norms<Argument0>(
        self,
        name: Argument0,
    ) -> PendingOperation<Self, markers::AxisSquaredEuclideanNorms, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisSquaredEuclideanNorms>,
    {
        PendingOperation::new(self, (name,))
    }
    /// Sums the selected tensor argument and removes that axis from the result.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn axis_summation<Argument0>(
        self,
        names: Argument0,
    ) -> PendingOperation<Self, markers::AxisSummation, (Argument0,)>
    where
        Self: super::source::Supports<markers::AxisSummation>,
    {
        PendingOperation::new(self, (names,))
    }
    /// Contracts paired axes while retaining explicitly matched batch axes.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn batched_contraction<Argument0, Argument1, Argument2>(
        self,
        right: Argument0,
        contracted: Argument1,
        batches: Argument2,
    ) -> PendingOperation<Self, markers::BatchedContraction, (Argument0, Argument1, Argument2)>
    where
        Self: super::source::Supports<markers::BatchedContraction>,
    {
        PendingOperation::new(self, (right, contracted, batches))
    }
    /// Sums products of corresponding entries without conjugating either operand.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn bilinear_inner_product<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::BilinearInnerProduct, (Argument0,)>
    where
        Self: super::source::Supports<markers::BilinearInnerProduct>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Applies a checked host function to corresponding tensor entries with compatible indices.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn binary_entrywise_mapping<Parameter0, Argument0, Argument1>(
        self,
        right: Argument0,
        function: Argument1,
    ) -> PendingOperation<Self, markers::BinaryEntrywiseMapping<Parameter0>, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::BinaryEntrywiseMapping<Parameter0>>,
    {
        PendingOperation::new(self, (right, function))
    }
    /// Applies a checked host function to two compatible scalar operands.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn binary_function_application<Parameter0, Argument0, Argument1>(
        self,
        right: Argument0,
        function: Argument1,
    ) -> PendingOperation<
        Self,
        markers::BinaryFunctionApplication<Parameter0>,
        (Argument0, Argument1),
    >
    where
        Self: super::source::Supports<markers::BinaryFunctionApplication<Parameter0>>,
    {
        PendingOperation::new(self, (right, function))
    }
    /// Explicitly extends a tensor over the declared additional arguments; arithmetic never broadcasts implicitly.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn broadcasting<Argument0, Argument1>(
        self,
        axes: Argument0,
        target_arguments: Argument1,
    ) -> PendingOperation<Self, markers::Broadcasting, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::Broadcasting>,
    {
        PendingOperation::new(self, (axes, target_arguments))
    }
    /// Counts labels in the declared category order.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn category_counts<Argument0>(
        self,
        categories: Argument0,
    ) -> PendingOperation<Self, markers::CategoryCounts, (Argument0,)>
    where
        Self: super::source::Supports<markers::CategoryCounts>,
    {
        PendingOperation::new(self, (categories,))
    }
    /// Rounds each supported Real value toward positive infinity.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn ceiling(self) -> PendingOperation<Self, markers::Ceiling, ()>
    where
        Self: super::source::Supports<markers::Ceiling>,
    {
        PendingOperation::new(self, ())
    }
    /// Factors a positive-definite symmetric or Hermitian matrix, rejecting invalid input.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn cholesky_factorization(self) -> PendingOperation<Self, markers::CholeskyFactorization, ()>
    where
        Self: super::source::Supports<markers::CholeskyFactorization>,
    {
        PendingOperation::new(self, ())
    }
    /// Reorders matrix columns with the supplied validated permutation.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn column_permutation(self) -> PendingOperation<Self, markers::ColumnPermutation, ()>
    where
        Self: super::source::Supports<markers::ColumnPermutation>,
    {
        PendingOperation::new(self, ())
    }
    /// Conjugates Complex entries and preserves supported Real entries.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn conjugation(self) -> PendingOperation<Self, markers::Conjugation, ()>
    where
        Self: super::source::Supports<markers::Conjugation>,
    {
        PendingOperation::new(self, ())
    }
    /// Fills the explicit destination with one compatible scalar value.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn constant_assignment<Argument0>(
        self,
        value: Argument0,
    ) -> PendingOperation<Self, markers::ConstantAssignment, (Argument0,)>
    where
        Self: super::source::Supports<markers::ConstantAssignment>,
    {
        PendingOperation::new(self, (value,))
    }
    /// Sums products over the explicitly paired tensor arguments.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn contraction<Argument0, Argument1>(
        self,
        right: Argument0,
        pairs: Argument1,
    ) -> PendingOperation<Self, markers::Contraction, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::Contraction>,
    {
        PendingOperation::new(self, (right, pairs))
    }
    /// Converts into the explicitly requested representation using the documented checked conversion rules.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn conversion<Parameter0>(self) -> PendingOperation<Self, markers::Conversion<Parameter0>, ()>
    where
        Self: super::source::Supports<markers::Conversion<Parameter0>>,
    {
        PendingOperation::new(self, ())
    }
    /// Solves for coordinates in an explicitly supplied full-rank basis.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn coordinates_in_basis<Argument0>(
        self,
        coordinates: Argument0,
    ) -> PendingOperation<Self, markers::CoordinatesInBasis, (Argument0,)>
    where
        Self: super::source::Supports<markers::CoordinatesInBasis>,
    {
        PendingOperation::new(self, (coordinates,))
    }
    /// Forms the oriented three-dimensional cross product in the declared component order.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn cross_product<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::CrossProduct, (Argument0,)>
    where
        Self: super::source::Supports<markers::CrossProduct>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Sums selected incident weights and divides by total degree; isolated nodes give zero.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn degree_normalized_selected_neighborhood_summation<Argument0>(
        self,
        source: Argument0,
    ) -> PendingOperation<Self, markers::DegreeNormalizedSelectedNeighborhoodSummation, (Argument0,)>
    where
        Self: super::source::Supports<markers::DegreeNormalizedSelectedNeighborhoodSummation>,
    {
        PendingOperation::new(self, (source,))
    }
    /// Computes the declared forward discrete Fourier transform with the explicit transform convention.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn discrete_fourier_transform<Argument0, Argument1, Argument2>(
        self,
        axis: Argument0,
        result_axis: Argument1,
        normalization: Argument2,
    ) -> PendingOperation<Self, markers::DiscreteFourierTransform, (Argument0, Argument1, Argument2)>
    where
        Self: super::source::Supports<markers::DiscreteFourierTransform>,
    {
        PendingOperation::new(self, (axis, result_axis, normalization))
    }
    /// Includes values in an explicitly selected mathematical superdomain without an implicit numeric cast.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn domain_embedding(self) -> PendingOperation<Self, markers::DomainEmbedding, ()>
    where
        Self: super::source::Supports<markers::DomainEmbedding>,
    {
        PendingOperation::new(self, ())
    }
    /// Computes a general Complex eigendecomposition with checked convergence and residuals.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn eigendecomposition(self) -> PendingOperation<Self, markers::Eigendecomposition, ()>
    where
        Self: super::source::Supports<markers::Eigendecomposition>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the eigenvalues of an admitted eigendecomposition.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn eigenvalues(self) -> PendingOperation<Self, markers::Eigenvalues, ()>
    where
        Self: super::source::Supports<markers::Eigenvalues>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the eigenvectors of an admitted eigendecomposition.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn eigenvectors(self) -> PendingOperation<Self, markers::Eigenvectors, ()>
    where
        Self: super::source::Supports<markers::Eigenvectors>,
    {
        PendingOperation::new(self, ())
    }
    /// Divides corresponding compatible entries, checking zero denominators and numerical range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn entrywise_division<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::EntrywiseDivision, (Argument0,)>
    where
        Self: super::source::Supports<markers::EntrywiseDivision>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Applies a checked host function to each tensor entry.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn entrywise_mapping<Parameter0, Argument0>(
        self,
        function: Argument0,
    ) -> PendingOperation<Self, markers::EntrywiseMapping<Parameter0>, (Argument0,)>
    where
        Self: super::source::Supports<markers::EntrywiseMapping<Parameter0>>,
    {
        PendingOperation::new(self, (function,))
    }
    /// Computes Integer Euclidean quotients with nonnegative remainders and checked range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn euclidean_division<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::EuclideanDivision, (Argument0,)>
    where
        Self: super::source::Supports<markers::EuclideanDivision>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Computes the Real Euclidean length, using conjugate magnitudes for Complex entries.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn euclidean_norm(self) -> PendingOperation<Self, markers::EuclideanNorm, ()>
    where
        Self: super::source::Supports<markers::EuclideanNorm>,
    {
        PendingOperation::new(self, ())
    }
    /// Produces unit Euclidean length, rejecting a zero vector.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn euclidean_normalization(self) -> PendingOperation<Self, markers::EuclideanNormalization, ()>
    where
        Self: super::source::Supports<markers::EuclideanNormalization>,
    {
        PendingOperation::new(self, ())
    }
    /// Computes the nonnegative Integer remainder of Euclidean division.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn euclidean_remainder<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::EuclideanRemainder, (Argument0,)>
    where
        Self: super::source::Supports<markers::EuclideanRemainder>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Converts only when every value is exactly representable in the requested representation.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn exact_conversion<Parameter0>(
        self,
    ) -> PendingOperation<Self, markers::ExactConversion<Parameter0>, ()>
    where
        Self: super::source::Supports<markers::ExactConversion<Parameter0>>,
    {
        PendingOperation::new(self, ())
    }
    /// Forms the antisymmetric exterior product in the declared component order.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn exterior_product<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::ExteriorProduct, (Argument0,)>
    where
        Self: super::source::Supports<markers::ExteriorProduct>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Adds fields with identical ordered lattice indices and boundary topology.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn field_addition<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::FieldAddition, (Argument0,)>
    where
        Self: super::source::Supports<markers::FieldAddition>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Copies compatible field values into an explicit destination with the same topology.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn field_assignment(self) -> PendingOperation<Self, markers::FieldAssignment, ()>
    where
        Self: super::source::Supports<markers::FieldAssignment>,
    {
        PendingOperation::new(self, ())
    }
    /// Subtracts fields with identical ordered lattice indices and boundary topology.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn field_subtraction<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::FieldSubtraction, (Argument0,)>
    where
        Self: super::source::Supports<markers::FieldSubtraction>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Rounds each supported Real value toward negative infinity.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn floor(self) -> PendingOperation<Self, markers::Floor, ()>
    where
        Self: super::source::Supports<markers::Floor>,
    {
        PendingOperation::new(self, ())
    }
    /// Computes the Integer quotient rounded toward negative infinity, with checked range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn floor_division<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::FloorDivision, (Argument0,)>
    where
        Self: super::source::Supports<markers::FloorDivision>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Computes the Real square root of the sum of squared entry magnitudes.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn frobenius_norm(self) -> PendingOperation<Self, markers::FrobeniusNorm, ()>
    where
        Self: super::source::Supports<markers::FrobeniusNorm>,
    {
        PendingOperation::new(self, ())
    }
    /// Produces unit Frobenius norm, rejecting the zero tensor.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn frobenius_normalization(self) -> PendingOperation<Self, markers::FrobeniusNormalization, ()>
    where
        Self: super::source::Supports<markers::FrobeniusNormalization>,
    {
        PendingOperation::new(self, ())
    }
    /// Applies a checked host function to a scalar value in the requested concrete representation.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn function_application<Parameter0, Argument0>(
        self,
        function: Argument0,
    ) -> PendingOperation<Self, markers::FunctionApplication<Parameter0>, (Argument0,)>
    where
        Self: super::source::Supports<markers::FunctionApplication<Parameter0>>,
    {
        PendingOperation::new(self, (function,))
    }
    /// Multiplies corresponding entries with compatible ordered indices; this is not matrix multiplication.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn hadamard_product<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::HadamardProduct, (Argument0,)>
    where
        Self: super::source::Supports<markers::HadamardProduct>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Computes eigenvalues and eigenvectors of verified symmetric or Hermitian input.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn hermitian_eigendecomposition(
        self,
    ) -> PendingOperation<Self, markers::HermitianEigendecomposition, ()>
    where
        Self: super::source::Supports<markers::HermitianEigendecomposition>,
    {
        PendingOperation::new(self, ())
    }
    /// Sums conjugate(first operand) times the second operand, following the physics convention.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn hermitian_inner_product<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::HermitianInnerProduct, (Argument0,)>
    where
        Self: super::source::Supports<markers::HermitianInnerProduct>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Interchanges matrix arguments and conjugates entries; no implicit metric is consulted.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn hermitian_transpose(self) -> PendingOperation<Self, markers::HermitianTranspose, ()>
    where
        Self: super::source::Supports<markers::HermitianTranspose>,
    {
        PendingOperation::new(self, ())
    }
    /// Creates independent numerical ownership with the same mathematical role and representation.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn independent_copy(self) -> PendingOperation<Self, markers::IndependentCopy, ()>
    where
        Self: super::source::Supports<markers::IndependentCopy>,
    {
        PendingOperation::new(self, ())
    }
    /// Computes the declared inverse discrete Fourier transform with the explicit normalization convention.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn inverse_discrete_fourier_transform<Argument0, Argument1, Argument2>(
        self,
        axis: Argument0,
        result_axis: Argument1,
        normalization: Argument2,
    ) -> PendingOperation<
        Self,
        markers::InverseDiscreteFourierTransform,
        (Argument0, Argument1, Argument2),
    >
    where
        Self: super::source::Supports<markers::InverseDiscreteFourierTransform>,
    {
        PendingOperation::new(self, (axis, result_axis, normalization))
    }
    /// Solves the admitted least-squares problem using retained factors and checked rank conditions.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn least_squares<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::LeastSquares, (Argument0,)>
    where
        Self: super::source::Supports<markers::LeastSquares>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Extracts the left singular vectors of an admitted singular-value decomposition.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn left_singular_vectors(self) -> PendingOperation<Self, markers::LeftSingularVectors, ()>
    where
        Self: super::source::Supports<markers::LeftSingularVectors>,
    {
        PendingOperation::new(self, ())
    }
    /// Forms a checked sum of the supplied coefficient-weighted compatible operands.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn linear_combination<Argument0>(
        self,
        coordinates: Argument0,
    ) -> PendingOperation<Self, markers::LinearCombination, (Argument0,)>
    where
        Self: super::source::Supports<markers::LinearCombination>,
    {
        PendingOperation::new(self, (coordinates,))
    }
    /// Solves the linear system using admitted matrix factors, checking dimensions, rank and residuals.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn linear_solve<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::LinearSolve, (Argument0,)>
    where
        Self: super::source::Supports<markers::LinearSolve>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Applies the coordinate map to a vector in its declared ordered source space.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn linear_transformation<Argument0>(
        self,
        coordinates: Argument0,
    ) -> PendingOperation<Self, markers::LinearTransformation, (Argument0,)>
    where
        Self: super::source::Supports<markers::LinearTransformation>,
    {
        PendingOperation::new(self, (coordinates,))
    }
    /// Combines compatible Boolean entries by logical conjunction.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn logical_conjunction<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::LogicalConjunction, (Argument0,)>
    where
        Self: super::source::Supports<markers::LogicalConjunction>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Combines compatible Boolean entries by logical disjunction.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn logical_disjunction<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::LogicalDisjunction, (Argument0,)>
    where
        Self: super::source::Supports<markers::LogicalDisjunction>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Negates Boolean entries.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn logical_negation(self) -> PendingOperation<Self, markers::LogicalNegation, ()>
    where
        Self: super::source::Supports<markers::LogicalNegation>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the lower triangular factor with the factorization's documented convention.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn lower_triangular_factor(self) -> PendingOperation<Self, markers::LowerTriangularFactor, ()>
    where
        Self: super::source::Supports<markers::LowerTriangularFactor>,
    {
        PendingOperation::new(self, ())
    }
    /// Solves a lower triangular system with checked diagonal and numerical range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn lower_triangular_solve<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::LowerTriangularSolve, (Argument0,)>
    where
        Self: super::source::Supports<markers::LowerTriangularSolve>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Computes the admitted pivoted LU factorization and retains rank diagnostics.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn lu_factorization(self) -> PendingOperation<Self, markers::LuFactorization, ()>
    where
        Self: super::source::Supports<markers::LuFactorization>,
    {
        PendingOperation::new(self, ())
    }
    /// Composes matrices by summing over their compatible inner argument.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn matrix_multiplication<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::MatrixMultiplication, (Argument0,)>
    where
        Self: super::source::Supports<markers::MatrixMultiplication>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Applies a matrix to a vector with compatible ordered column indices.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn matrix_vector_multiplication<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::MatrixVectorMultiplication, (Argument0,)>
    where
        Self: super::source::Supports<markers::MatrixVectorMultiplication>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Returns the largest entry magnitude in the Real component domain.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn maximum_absolute_magnitude(
        self,
    ) -> PendingOperation<Self, markers::MaximumAbsoluteMagnitude, ()>
    where
        Self: super::source::Supports<markers::MaximumAbsoluteMagnitude>,
    {
        PendingOperation::new(self, ())
    }
    /// Rounds supported Real values using the documented nearest-integer convention.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn nearest_integer(self) -> PendingOperation<Self, markers::NearestInteger, ()>
    where
        Self: super::source::Supports<markers::NearestInteger>,
    {
        PendingOperation::new(self, ())
    }
    /// Negates supported numerical entries with checked Integer range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn negation(self) -> PendingOperation<Self, markers::Negation, ()>
    where
        Self: super::source::Supports<markers::Negation>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the orthonormal column factor from the admitted QR factorization.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn orthonormal_column_factor(
        self,
    ) -> PendingOperation<Self, markers::OrthonormalColumnFactor, ()>
    where
        Self: super::source::Supports<markers::OrthonormalColumnFactor>,
    {
        PendingOperation::new(self, ())
    }
    /// Solves a verified positive-definite symmetric or Hermitian linear system.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn positive_definite_solve<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::PositiveDefiniteSolve, (Argument0,)>
    where
        Self: super::source::Supports<markers::PositiveDefiniteSolve>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Computes the admitted QR factorization with its documented column-pivot convention.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn qr_factorization(self) -> PendingOperation<Self, markers::QrFactorization, ()>
    where
        Self: super::source::Supports<markers::QrFactorization>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the Hermitian transpose of the right singular-vector factor.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn right_singular_vectors_adjoint(
        self,
    ) -> PendingOperation<Self, markers::RightSingularVectorsAdjoint, ()>
    where
        Self: super::source::Supports<markers::RightSingularVectorsAdjoint>,
    {
        PendingOperation::new(self, ())
    }
    /// Reorders matrix rows with the supplied validated permutation.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn row_permutation(self) -> PendingOperation<Self, markers::RowPermutation, ()>
    where
        Self: super::source::Supports<markers::RowPermutation>,
    {
        PendingOperation::new(self, ())
    }
    /// Adds one compatible scalar to the source entries with checked range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn scalar_addition<Argument0>(
        self,
        scalar: Argument0,
    ) -> PendingOperation<Self, markers::ScalarAddition, (Argument0,)>
    where
        Self: super::source::Supports<markers::ScalarAddition>,
    {
        PendingOperation::new(self, (scalar,))
    }
    /// Divides source entries by a compatible scalar, checking zero and numerical range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn scalar_division<Argument0>(
        self,
        scalar: Argument0,
    ) -> PendingOperation<Self, markers::ScalarDivision, (Argument0,)>
    where
        Self: super::source::Supports<markers::ScalarDivision>,
    {
        PendingOperation::new(self, (scalar,))
    }
    /// Multiplies source entries by a compatible scalar with checked range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn scalar_multiplication<Argument0>(
        self,
        scalar: Argument0,
    ) -> PendingOperation<Self, markers::ScalarMultiplication, (Argument0,)>
    where
        Self: super::source::Supports<markers::ScalarMultiplication>,
    {
        PendingOperation::new(self, (scalar,))
    }
    /// Subtracts a compatible scalar from the source entries with checked range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn scalar_subtraction<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::ScalarSubtraction, (Argument0,)>
    where
        Self: super::source::Supports<markers::ScalarSubtraction>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Computes the admitted Real or Complex Schur decomposition with checked convergence.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn schur_decomposition(self) -> PendingOperation<Self, markers::SchurDecomposition, ()>
    where
        Self: super::source::Supports<markers::SchurDecomposition>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the triangular or Real quasi-triangular Schur form.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn schur_form(self) -> PendingOperation<Self, markers::SchurForm, ()>
    where
        Self: super::source::Supports<markers::SchurForm>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the Schur-vector factor.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn schur_vectors(self) -> PendingOperation<Self, markers::SchurVectors, ()>
    where
        Self: super::source::Supports<markers::SchurVectors>,
    {
        PendingOperation::new(self, ())
    }
    /// Sums incident weights whose neighboring node is selected by the supplied Boolean field.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn selected_neighborhood_summation<Argument0>(
        self,
        source: Argument0,
    ) -> PendingOperation<Self, markers::SelectedNeighborhoodSummation, (Argument0,)>
    where
        Self: super::source::Supports<markers::SelectedNeighborhoodSummation>,
    {
        PendingOperation::new(self, (source,))
    }
    /// Computes the admitted singular-value decomposition with checked convergence.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn singular_value_decomposition(
        self,
    ) -> PendingOperation<Self, markers::SingularValueDecomposition, ()>
    where
        Self: super::source::Supports<markers::SingularValueDecomposition>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the Real nonnegative singular values.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn singular_values(self) -> PendingOperation<Self, markers::SingularValues, ()>
    where
        Self: super::source::Supports<markers::SingularValues>,
    {
        PendingOperation::new(self, ())
    }
    /// Takes the principal square root in the explicitly admitted result domain; invalid Real roots error.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn square_root(self) -> PendingOperation<Self, markers::SquareRoot, ()>
    where
        Self: super::source::Supports<markers::SquareRoot>,
    {
        PendingOperation::new(self, ())
    }
    /// Sums squared entry magnitudes into the Real component domain.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn squared_euclidean_norm(self) -> PendingOperation<Self, markers::SquaredEuclideanNorm, ()>
    where
        Self: super::source::Supports<markers::SquaredEuclideanNorm>,
    {
        PendingOperation::new(self, ())
    }
    /// Sums squared tensor-entry magnitudes into the Real component domain.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn squared_frobenius_norm(self) -> PendingOperation<Self, markers::SquaredFrobeniusNorm, ()>
    where
        Self: super::source::Supports<markers::SquaredFrobeniusNorm>,
    {
        PendingOperation::new(self, ())
    }
    /// Computes scalar magnitude squared in the Real component domain.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn squared_magnitude(self) -> PendingOperation<Self, markers::SquaredMagnitude, ()>
    where
        Self: super::source::Supports<markers::SquaredMagnitude>,
    {
        PendingOperation::new(self, ())
    }
    /// Creates an explicitly selected storage representation while retaining numerical precision.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn storage_conversion<Argument0>(
        self,
        storage: Argument0,
    ) -> PendingOperation<Self, markers::StorageConversion, (Argument0,)>
    where
        Self: super::source::Supports<markers::StorageConversion>,
    {
        PendingOperation::new(self, (storage,))
    }
    /// Sums entries in the documented mathematical traversal order with checked range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn summation(self) -> PendingOperation<Self, markers::Summation, ()>
    where
        Self: super::source::Supports<markers::Summation>,
    {
        PendingOperation::new(self, ())
    }
    /// Adds corresponding entries with identical ordered tensor arguments; there is no implicit broadcasting.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn tensor_addition<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::TensorAddition, (Argument0,)>
    where
        Self: super::source::Supports<markers::TensorAddition>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Forms the tensor product, concatenating the declared argument signatures.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn tensor_product<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::TensorProduct, (Argument0,)>
    where
        Self: super::source::Supports<markers::TensorProduct>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Subtracts corresponding entries with identical ordered tensor arguments; there is no implicit broadcasting.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn tensor_subtraction<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::TensorSubtraction, (Argument0,)>
    where
        Self: super::source::Supports<markers::TensorSubtraction>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Sums diagonal entries over compatible ordered row and column indices.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn trace(self) -> PendingOperation<Self, markers::Trace, ()>
    where
        Self: super::source::Supports<markers::Trace>,
    {
        PendingOperation::new(self, ())
    }
    /// Interchanges matrix arguments without conjugating entries.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn transpose(self) -> PendingOperation<Self, markers::Transpose, ()>
    where
        Self: super::source::Supports<markers::Transpose>,
    {
        PendingOperation::new(self, ())
    }
    /// Rounds supported Real values toward zero.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn truncation(self) -> PendingOperation<Self, markers::Truncation, ()>
    where
        Self: super::source::Supports<markers::Truncation>,
    {
        PendingOperation::new(self, ())
    }
    /// Extracts the upper triangular factor from an admitted factorization.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn upper_triangular_factor(self) -> PendingOperation<Self, markers::UpperTriangularFactor, ()>
    where
        Self: super::source::Supports<markers::UpperTriangularFactor>,
    {
        PendingOperation::new(self, ())
    }
    /// Solves an upper triangular system with checked diagonal and numerical range.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn upper_triangular_solve<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::UpperTriangularSolve, (Argument0,)>
    where
        Self: super::source::Supports<markers::UpperTriangularSolve>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Replaces the selected categorical weight, preserving the checked distribution invariant.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn weight_replacement<Argument0, Argument1>(
        self,
        item: Argument0,
        weight: Argument1,
    ) -> PendingOperation<Self, markers::WeightReplacement, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::WeightReplacement>,
    {
        PendingOperation::new(self, (item, weight))
    }
    /// Transfers the specified categorical weight between labels with checked bounds.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn weight_transfer<Argument0, Argument1, Argument2>(
        self,
        from: Argument0,
        to: Argument1,
        amount: Argument2,
    ) -> PendingOperation<Self, markers::WeightTransfer, (Argument0, Argument1, Argument2)>
    where
        Self: super::source::Supports<markers::WeightTransfer>,
    {
        PendingOperation::new(self, (from, to, amount))
    }
    /// Extracts categorical weights in their declared label order.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn weight_vector(self) -> PendingOperation<Self, markers::WeightVector, ()>
    where
        Self: super::source::Supports<markers::WeightVector>,
    {
        PendingOperation::new(self, ())
    }
    /// Sums incident weight times the neighboring numerical value in the supplied edge order.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn weighted_neighborhood_summation<Argument0>(
        self,
        source: Argument0,
    ) -> PendingOperation<Self, markers::WeightedNeighborhoodSummation, (Argument0,)>
    where
        Self: super::source::Supports<markers::WeightedNeighborhoodSummation>,
    {
        PendingOperation::new(self, (source,))
    }
    /// Samples from explicit categorical weights using the supplied random stream and coordinates.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn weighted_sampling<Argument0, Argument1>(
        self,
        random: Argument0,
        coordinates: Argument1,
    ) -> PendingOperation<Self, markers::WeightedSampling, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::WeightedSampling>,
    {
        PendingOperation::new(self, (random, coordinates))
    }
    /// Samples from explicit categorical weights while excluding the declared category.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn weighted_sampling_excluding<Argument0, Argument1, Argument2>(
        self,
        random: Argument0,
        coordinates: Argument1,
        excluded: Argument2,
    ) -> PendingOperation<Self, markers::WeightedSamplingExcluding, (Argument0, Argument1, Argument2)>
    where
        Self: super::source::Supports<markers::WeightedSamplingExcluding>,
    {
        PendingOperation::new(self, (random, coordinates, excluded))
    }
    /// Composes linear maps; the right argument is applied first, including for rectangular or singular maps.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn composition<Argument0>(
        self,
        right: Argument0,
    ) -> PendingOperation<Self, markers::Composition, (Argument0,)>
    where
        Self: super::source::Supports<markers::Composition>,
    {
        PendingOperation::new(self, (right,))
    }
    /// Changes coordinates between full-rank bases, reexpresses a map, or transforms a metric by Hermitian congruence.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn basis_transformation<Argument0>(
        self,
        bases: Argument0,
    ) -> PendingOperation<Self, markers::BasisTransformation, (Argument0,)>
    where
        Self: super::source::Supports<markers::BasisTransformation>,
    {
        PendingOperation::new(self, (bases,))
    }
    /// Solves G_source A_adjoint = A^H G_target using the two explicit nondegenerate metrics.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn adjoint<Argument0, Argument1>(
        self,
        source_metric: Argument0,
        target_metric: Argument1,
    ) -> PendingOperation<Self, markers::Adjoint, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::Adjoint>,
    {
        PendingOperation::new(self, (source_metric, target_metric))
    }
    /// Forms u^H G v with the first vector conjugated; indefinite nondegenerate metrics are permitted.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn metric_pairing<Argument0, Argument1>(
        self,
        left: Argument0,
        right: Argument1,
    ) -> PendingOperation<Self, markers::MetricPairing, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::MetricPairing>,
    {
        PendingOperation::new(self, (left, right))
    }
    /// Forms the Real quadratic form v^H G v after certifying positive-definite geometry.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn squared_norm<Argument0>(
        self,
        vector: Argument0,
    ) -> PendingOperation<Self, markers::SquaredNorm, (Argument0,)>
    where
        Self: super::source::Supports<markers::SquaredNorm>,
    {
        PendingOperation::new(self, (vector,))
    }
    /// Takes the nonnegative square root of the explicit metric squared norm.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn norm<Argument0>(
        self,
        vector: Argument0,
    ) -> PendingOperation<Self, markers::Norm, (Argument0,)>
    where
        Self: super::source::Supports<markers::Norm>,
    {
        PendingOperation::new(self, (vector,))
    }
    /// Forms the explicit positive-definite metric squared norm of the vector difference.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn squared_distance<Argument0, Argument1>(
        self,
        left: Argument0,
        right: Argument1,
    ) -> PendingOperation<Self, markers::SquaredDistance, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::SquaredDistance>,
    {
        PendingOperation::new(self, (left, right))
    }
    /// Forms the explicit positive-definite metric norm of the vector difference.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn distance<Argument0, Argument1>(
        self,
        left: Argument0,
        right: Argument1,
    ) -> PendingOperation<Self, markers::Distance, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::Distance>,
    {
        PendingOperation::new(self, (left, right))
    }
    /// Computes the Real positive-definite metric angle in radians; zero vectors and ambiguous Complex angles error.
    /// No numerical work, casts or source binding happen while this description is built.
    #[inline]
    fn angle<Argument0, Argument1>(
        self,
        left: Argument0,
        right: Argument1,
    ) -> PendingOperation<Self, markers::Angle, (Argument0, Argument1)>
    where
        Self: super::source::Supports<markers::Angle>,
    {
        PendingOperation::new(self, (left, right))
    }
}
impl<Source: super::source::Source> MathematicalOperations for Source {}
