//! Unnameable operation markers; values never contain a runtime operation tag.
use std::marker::PhantomData;
/// Type-level meaning of `absolute_value`.
#[doc(hidden)]
pub struct AbsoluteValue;
/// Type-level meaning of `assignment`.
#[doc(hidden)]
pub struct Assignment;
/// Type-level meaning of `axis_euclidean_normalization`.
#[doc(hidden)]
pub struct AxisEuclideanNormalization;
/// Type-level meaning of `axis_euclidean_norms`.
#[doc(hidden)]
pub struct AxisEuclideanNorms;
/// Type-level meaning of `axis_permutation`.
#[doc(hidden)]
pub struct AxisPermutation;
/// Type-level meaning of `axis_reindexing`.
#[doc(hidden)]
pub struct AxisReindexing;
/// Type-level meaning of `axis_renaming`.
#[doc(hidden)]
pub struct AxisRenaming;
/// Type-level meaning of `axis_scalar_multiplication`.
#[doc(hidden)]
pub struct AxisScalarMultiplication;
/// Type-level meaning of `axis_squared_euclidean_norms`.
#[doc(hidden)]
pub struct AxisSquaredEuclideanNorms;
/// Type-level meaning of `axis_summation`.
#[doc(hidden)]
pub struct AxisSummation;
/// Type-level meaning of `batched_contraction`.
#[doc(hidden)]
pub struct BatchedContraction;
/// Type-level meaning of `bilinear_inner_product`.
#[doc(hidden)]
pub struct BilinearInnerProduct;
/// Type-level meaning of `binary_entrywise_mapping`.
#[doc(hidden)]
pub struct BinaryEntrywiseMapping<Parameter0>(PhantomData<fn() -> (Parameter0,)>);
/// Type-level meaning of `binary_function_application`.
#[doc(hidden)]
pub struct BinaryFunctionApplication<Parameter0>(PhantomData<fn() -> (Parameter0,)>);
/// Type-level meaning of `broadcasting`.
#[doc(hidden)]
pub struct Broadcasting;
/// Type-level meaning of `category_counts`.
#[doc(hidden)]
pub struct CategoryCounts;
/// Type-level meaning of `ceiling`.
#[doc(hidden)]
pub struct Ceiling;
/// Type-level meaning of `cholesky_factorization`.
#[doc(hidden)]
pub struct CholeskyFactorization;
/// Type-level meaning of `column_permutation`.
#[doc(hidden)]
pub struct ColumnPermutation;
/// Type-level meaning of `conjugation`.
#[doc(hidden)]
pub struct Conjugation;
/// Type-level meaning of `constant_assignment`.
#[doc(hidden)]
pub struct ConstantAssignment;
/// Type-level meaning of `contraction`.
#[doc(hidden)]
pub struct Contraction;
/// Type-level meaning of `conversion`.
#[doc(hidden)]
pub struct Conversion<Parameter0>(PhantomData<fn() -> (Parameter0,)>);
/// Type-level meaning of `coordinates_in_basis`.
#[doc(hidden)]
pub struct CoordinatesInBasis;
/// Type-level meaning of `cross_product`.
#[doc(hidden)]
pub struct CrossProduct;
/// Type-level meaning of `degree_normalized_selected_neighborhood_summation`.
#[doc(hidden)]
pub struct DegreeNormalizedSelectedNeighborhoodSummation;
/// Type-level meaning of `discrete_fourier_transform`.
#[doc(hidden)]
pub struct DiscreteFourierTransform;
/// Type-level meaning of `domain_embedding`.
#[doc(hidden)]
pub struct DomainEmbedding;
/// Type-level meaning of `eigendecomposition`.
#[doc(hidden)]
pub struct Eigendecomposition;
/// Type-level meaning of `eigenvalues`.
#[doc(hidden)]
pub struct Eigenvalues;
/// Type-level meaning of `eigenvectors`.
#[doc(hidden)]
pub struct Eigenvectors;
/// Type-level meaning of `entrywise_division`.
#[doc(hidden)]
pub struct EntrywiseDivision;
/// Type-level meaning of `entrywise_mapping`.
#[doc(hidden)]
pub struct EntrywiseMapping<Parameter0>(PhantomData<fn() -> (Parameter0,)>);
/// Type-level meaning of `euclidean_division`.
#[doc(hidden)]
pub struct EuclideanDivision;
/// Type-level meaning of `euclidean_norm`.
#[doc(hidden)]
pub struct EuclideanNorm;
/// Type-level meaning of `euclidean_normalization`.
#[doc(hidden)]
pub struct EuclideanNormalization;
/// Type-level meaning of `euclidean_remainder`.
#[doc(hidden)]
pub struct EuclideanRemainder;
/// Type-level meaning of `exact_conversion`.
#[doc(hidden)]
pub struct ExactConversion<Parameter0>(PhantomData<fn() -> (Parameter0,)>);
/// Type-level meaning of `exterior_product`.
#[doc(hidden)]
pub struct ExteriorProduct;
/// Type-level meaning of `field_addition`.
#[doc(hidden)]
pub struct FieldAddition;
/// Type-level meaning of `field_assignment`.
#[doc(hidden)]
pub struct FieldAssignment;
/// Type-level meaning of `field_subtraction`.
#[doc(hidden)]
pub struct FieldSubtraction;
/// Type-level meaning of `floor`.
#[doc(hidden)]
pub struct Floor;
/// Type-level meaning of `floor_division`.
#[doc(hidden)]
pub struct FloorDivision;
/// Type-level meaning of `frobenius_norm`.
#[doc(hidden)]
pub struct FrobeniusNorm;
/// Type-level meaning of `frobenius_normalization`.
#[doc(hidden)]
pub struct FrobeniusNormalization;
/// Type-level meaning of `function_application`.
#[doc(hidden)]
pub struct FunctionApplication<Parameter0>(PhantomData<fn() -> (Parameter0,)>);
/// Type-level meaning of `hadamard_product`.
#[doc(hidden)]
pub struct HadamardProduct;
/// Type-level meaning of `hermitian_eigendecomposition`.
#[doc(hidden)]
pub struct HermitianEigendecomposition;
/// Type-level meaning of `hermitian_inner_product`.
#[doc(hidden)]
pub struct HermitianInnerProduct;
/// Type-level meaning of `hermitian_transpose`.
#[doc(hidden)]
pub struct HermitianTranspose;
/// Type-level meaning of `independent_copy`.
#[doc(hidden)]
pub struct IndependentCopy;
/// Type-level meaning of `inverse_discrete_fourier_transform`.
#[doc(hidden)]
pub struct InverseDiscreteFourierTransform;
/// Type-level meaning of `least_squares`.
#[doc(hidden)]
pub struct LeastSquares;
/// Type-level meaning of `left_singular_vectors`.
#[doc(hidden)]
pub struct LeftSingularVectors;
/// Type-level meaning of `linear_combination`.
#[doc(hidden)]
pub struct LinearCombination;
/// Type-level meaning of `linear_solve`.
#[doc(hidden)]
pub struct LinearSolve;
/// Type-level meaning of `linear_transformation`.
#[doc(hidden)]
pub struct LinearTransformation;
/// Type-level meaning of `logical_conjunction`.
#[doc(hidden)]
pub struct LogicalConjunction;
/// Type-level meaning of `logical_disjunction`.
#[doc(hidden)]
pub struct LogicalDisjunction;
/// Type-level meaning of `logical_negation`.
#[doc(hidden)]
pub struct LogicalNegation;
/// Type-level meaning of `lower_triangular_factor`.
#[doc(hidden)]
pub struct LowerTriangularFactor;
/// Type-level meaning of `lower_triangular_solve`.
#[doc(hidden)]
pub struct LowerTriangularSolve;
/// Type-level meaning of `lu_factorization`.
#[doc(hidden)]
pub struct LuFactorization;
/// Type-level meaning of `matrix_multiplication`.
#[doc(hidden)]
pub struct MatrixMultiplication;
/// Type-level meaning of `matrix_vector_multiplication`.
#[doc(hidden)]
pub struct MatrixVectorMultiplication;
/// Type-level meaning of `maximum_absolute_magnitude`.
#[doc(hidden)]
pub struct MaximumAbsoluteMagnitude;
/// Type-level meaning of `nearest_integer`.
#[doc(hidden)]
pub struct NearestInteger;
/// Type-level meaning of `negation`.
#[doc(hidden)]
pub struct Negation;
/// Type-level meaning of `orthonormal_column_factor`.
#[doc(hidden)]
pub struct OrthonormalColumnFactor;
/// Type-level meaning of `positive_definite_solve`.
#[doc(hidden)]
pub struct PositiveDefiniteSolve;
/// Type-level meaning of `qr_factorization`.
#[doc(hidden)]
pub struct QrFactorization;
/// Type-level meaning of `right_singular_vectors_adjoint`.
#[doc(hidden)]
pub struct RightSingularVectorsAdjoint;
/// Type-level meaning of `row_permutation`.
#[doc(hidden)]
pub struct RowPermutation;
/// Type-level meaning of `scalar_addition`.
#[doc(hidden)]
pub struct ScalarAddition;
/// Type-level meaning of `scalar_division`.
#[doc(hidden)]
pub struct ScalarDivision;
/// Type-level meaning of `scalar_multiplication`.
#[doc(hidden)]
pub struct ScalarMultiplication;
/// Type-level meaning of `scalar_subtraction`.
#[doc(hidden)]
pub struct ScalarSubtraction;
/// Type-level meaning of `schur_decomposition`.
#[doc(hidden)]
pub struct SchurDecomposition;
/// Type-level meaning of `schur_form`.
#[doc(hidden)]
pub struct SchurForm;
/// Type-level meaning of `schur_vectors`.
#[doc(hidden)]
pub struct SchurVectors;
/// Type-level meaning of `selected_neighborhood_summation`.
#[doc(hidden)]
pub struct SelectedNeighborhoodSummation;
/// Type-level meaning of `singular_value_decomposition`.
#[doc(hidden)]
pub struct SingularValueDecomposition;
/// Type-level meaning of `singular_values`.
#[doc(hidden)]
pub struct SingularValues;
/// Type-level meaning of `square_root`.
#[doc(hidden)]
pub struct SquareRoot;
/// Type-level meaning of `squared_euclidean_norm`.
#[doc(hidden)]
pub struct SquaredEuclideanNorm;
/// Type-level meaning of `squared_frobenius_norm`.
#[doc(hidden)]
pub struct SquaredFrobeniusNorm;
/// Type-level meaning of `squared_magnitude`.
#[doc(hidden)]
pub struct SquaredMagnitude;
/// Type-level meaning of `storage_conversion`.
#[doc(hidden)]
pub struct StorageConversion;
/// Type-level meaning of `summation`.
#[doc(hidden)]
pub struct Summation;
/// Type-level meaning of `tensor_addition`.
#[doc(hidden)]
pub struct TensorAddition;
/// Type-level meaning of `tensor_product`.
#[doc(hidden)]
pub struct TensorProduct;
/// Type-level meaning of `tensor_subtraction`.
#[doc(hidden)]
pub struct TensorSubtraction;
/// Type-level meaning of `trace`.
#[doc(hidden)]
pub struct Trace;
/// Type-level meaning of `transpose`.
#[doc(hidden)]
pub struct Transpose;
/// Type-level meaning of `truncation`.
#[doc(hidden)]
pub struct Truncation;
/// Type-level meaning of `upper_triangular_factor`.
#[doc(hidden)]
pub struct UpperTriangularFactor;
/// Type-level meaning of `upper_triangular_solve`.
#[doc(hidden)]
pub struct UpperTriangularSolve;
/// Type-level meaning of `weight_replacement`.
#[doc(hidden)]
pub struct WeightReplacement;
/// Type-level meaning of `weight_transfer`.
#[doc(hidden)]
pub struct WeightTransfer;
/// Type-level meaning of `weight_vector`.
#[doc(hidden)]
pub struct WeightVector;
/// Type-level meaning of `weighted_neighborhood_summation`.
#[doc(hidden)]
pub struct WeightedNeighborhoodSummation;
/// Type-level meaning of `weighted_sampling`.
#[doc(hidden)]
pub struct WeightedSampling;
/// Type-level meaning of `weighted_sampling_excluding`.
#[doc(hidden)]
pub struct WeightedSamplingExcluding;
/// Type-level meaning of `composition`.
#[doc(hidden)]
pub struct Composition;
/// Type-level meaning of `basis_transformation`.
#[doc(hidden)]
pub struct BasisTransformation;
/// Type-level meaning of `adjoint`.
#[doc(hidden)]
pub struct Adjoint;
/// Type-level meaning of `metric_pairing`.
#[doc(hidden)]
pub struct MetricPairing;
/// Type-level meaning of `squared_norm`.
#[doc(hidden)]
pub struct SquaredNorm;
/// Type-level meaning of `norm`.
#[doc(hidden)]
pub struct Norm;
/// Type-level meaning of `squared_distance`.
#[doc(hidden)]
pub struct SquaredDistance;
/// Type-level meaning of `distance`.
#[doc(hidden)]
pub struct Distance;
/// Type-level meaning of `angle`.
#[doc(hidden)]
pub struct Angle;
