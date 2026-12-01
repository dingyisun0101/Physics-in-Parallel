# Public API and tutorial coverage

Generated from all-feature public rustdoc. This accounts for exported names,
fields/variants and own method signatures, including generated overloads.
It is a documentation inventory, not numerical or backend qualification.
The [tutorial](TUTORIAL.md) explains each family and links runnable specialist
lessons; [coverage](COVERAGE.md) states actual support. Build `cargo doc` to
read the complete signatures, trait bounds and per-method contracts.

Public modules: `algorithm`, `domain`, `execution`, `initialization`, `input`, `scalar`, `tensor`.

Standard Rust trait implementations follow their standard contracts.
`ComplexValue` delegates its native interoperability API to num-complex;
our checked numerical capability implementations are inventoried here.

| Exported item | Tutorial lesson | Own methods and public data |
| --- | --- | --- |
| `algorithm::CholeskyFactorization` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::FactorSummary` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `algorithm`, `clone`, `columns`, `fmt`, `numerical_rank`, `representation`, `rows` |
| `algorithm::Factorization` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `Writer`, `clone`, `initialize`, `prepare`, `with_maximum_iterations`, `with_representation`, `write_result_to` |
| `algorithm::FactorizationState` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `Writer`, `diagnostics`, `representation_name`, `source_axes`, `write_result_to` |
| `algorithm::GeneralEigendecomposition` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::HermitianEigendecomposition` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::HouseholderQr` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::PivotedLu` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::PreparedFactorization` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `binding_report`, `initialize` |
| `algorithm::SchurDecomposition` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::SingularValueDecomposition` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | `clone`, `fmt` |
| `algorithm::FactorizationAlgorithm` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `algorithm::InitializedLinearSystemRightHandSide` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `algorithm::LeastSquaresSolver` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `algorithm::LinearSystemRightHandSide` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `algorithm::LinearSystemSolver` | [8. Dense linear algebra and reusable factorizations](TUTORIAL.md#8-dense-linear-algebra-and-reusable-factorizations) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `domain::Index` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Integer`, `Label`, `clone`, `eq`, `fmt`, `from` |
| `domain::IndexSet` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `ArithmeticProgression`, `ArithmeticProgression.first`, `ArithmeticProgression.length`, `ArithmeticProgression.step`, `Integers`, `Integers.first`, `Integers.length`, `Labels`, `clone`, `deserialize`, `eq`, `fmt`, `is_empty`, `len`, `serialize` |
| `domain::Axis` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `clone`, `deserialize`, `eq`, `fmt`, `index_set`, `is_empty`, `len`, `name`, `renamed`, `serialize`, `with_index_progression`, `with_integer_indices`, `with_labels`, `with_length` |
| `domain::Boolean` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `NAME`, `clone`, `eq`, `fmt` |
| `domain::Complex` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `NAME`, `Output`, `clone`, `embed`, `embed_in_domain`, `eq`, `fmt` |
| `domain::Integer` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `NAME`, `Output`, `clone`, `embed_in_domain`, `eq`, `fmt` |
| `domain::Real` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `NAME`, `Output`, `clone`, `embed`, `embed_in_domain`, `eq`, `fmt` |
| `domain::Selection` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `clone`, `default`, `fix_index`, `fmt`, `new`, `select_progression`, `select_range` |
| `domain::Domain` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `NAME` |
| `domain::EmbedsInto` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `domain::FieldDomain` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `domain::NumericDomain` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `domain::OrderedNumericDomain` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `ErrorKind` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `Aliasing`, `Domain`, `Execution`, `Indices`, `Inexact`, `NonFinite`, `Overflow`, `Representation`, `Unsupported`, `clone`, `eq`, `fmt` |
| `execution::DeviceId` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `Cpu`, `Cuda`, `Err`, `clone`, `eq`, `fmt`, `from_str`, `hash` |
| `execution::ExecutionMode` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `Cpu`, `Mixed`, `clone`, `default`, `eq`, `fmt` |
| `execution::ExecutionTarget` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `Cpu`, `Gpu`, `clone`, `default`, `eq`, `fmt` |
| `execution::BindingReport` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `clone`, `fmt`, `objects`, `outputs`, `placements` |
| `execution::ComputeEnvironment` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `clone`, `cpu`, `cuda`, `fmt`, `gpus`, `inspect` |
| `execution::CpuResources` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `capacity`, `clone`, `exclusive`, `fmt`, `memory_limit`, `process`, `with_memory_limit` |
| `execution::ExecutionContext` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `builder`, `clone`, `cpu`, `cpu_with_resources`, `gpu_capabilities`, `gpu_payload_limit`, `mixed`, `placement_for`, `report`, `resident_bytes`, `resources`, `verify` |
| `execution::ExecutionReport` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `clone`, `cpu_capacity`, `cpu_resident_bytes`, `fmt`, `gpu`, `gpu_diagnostic`, `gpu_resident_bytes`, `mode`, `transfers` |
| `execution::ObjectBinding` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `axes`, `clone`, `component`, `domain`, `fmt`, `integer_bounds`, `intermediate_integer_bounds`, `object`, `representation`, `storage` |
| `execution::ObjectCollection` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `default`, `include`, `initialize`, `new`, `prepare`, `with_transition` |
| `execution::ObjectCollectionState` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `binding_report`, `observe`, `representation_of` |
| `execution::PlacementReport` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `clone`, `estimate_sources`, `estimated_cpu`, `estimated_gpu`, `fmt`, `reason`, `target` |
| `execution::PreparedObjectCollection` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `binding_report`, `initialize`, `representation_of` |
| `execution::PreparedStatefulObjectCollection` | [10. Retained execution and orchestration boundaries](TUTORIAL.md#10-retained-execution-and-orchestration-boundaries) | `binding_report`, `initialize`, `representation_of` |
| `execution::StatefulObjectCollection` | [10. Retained execution and orchestration boundaries](TUTORIAL.md#10-retained-execution-and-orchestration-boundaries) | `initialize`, `prepare` |
| `execution::StatefulObjectCollectionState` | [10. Retained execution and orchestration boundaries](TUTORIAL.md#10-retained-execution-and-orchestration-boundaries) | `binding_report`, `completed_steps`, `execute`, `is_failed`, `observe`, `representation_of` |
| `execution::Update` | [10. Retained execution and orchestration boundaries](TUTORIAL.md#10-retained-execution-and-orchestration-boundaries) | `clone`, `from` |
| `execution::UpdatePlan` | [10. Retained execution and orchestration boundaries](TUTORIAL.md#10-retained-execution-and-orchestration-boundaries) | `clone`, `include`, `ordered`, `simultaneous` |
| `execution::MathematicalObject` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `Observation` |
| `initialization::arithmetic_progression` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::canonical_entries` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::constant` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::generated_native` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::identity_matrix` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::ones` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::zeros` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `initialization::ArithmeticProgression` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `along_axis`, `clone`, `define`, `fmt` |
| `initialization::CanonicalEntries` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `clone`, `define`, `fmt` |
| `initialization::GeneratedNative` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `define` |
| `initialization::Initializer` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `clone`, `define`, `fmt`, `from` |
| `initialization::InitializerRecipe` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `define` |
| `input::COMPACT_ENCODED_OBJECT_SCHEMA_VERSION` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::ENCODED_OBJECT_SCHEMA_VERSION` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::SPARSE_ENCODED_OBJECT_SCHEMA_VERSION` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::ByteOrder` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `BigEndian`, `LittleEndian`, `clone`, `deserialize`, `eq`, `fmt`, `serialize` |
| `input::SourceRepresentation` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `Boolean`, `Complex32`, `Complex64`, `F32`, `F64`, `I128`, `I16`, `I32`, `I64`, `I8`, `Isize`, `Isize.bytes`, `U128`, `U16`, `U32`, `U64`, `U8`, `Usize`, `Usize.bytes`, `clone`, `deserialize`, `domain_name`, `element_bytes`, `eq`, `fmt`, `serialize` |
| `input::encoded_values` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::native_entries` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::native_value` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::native_values` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `input::EncodedInput` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `clone`, `convert_as`, `convert_exact_as`, `define`, `fmt`, `from`, `is_empty`, `len` |
| `input::EncodedObject` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `axes`, `byte_order`, `clone`, `compact_storage`, `converted_matrix_definition`, `converted_scalar_definition`, `converted_tensor_definition`, `converted_vector_definition`, `deserialize`, `encoded_bytes`, `exactly_converted_matrix_definition`, `exactly_converted_scalar_definition`, `exactly_converted_tensor_definition`, `exactly_converted_vector_definition`, `fmt`, `from_compact_parts`, `from_parts`, `from_sparse_parts`, `integer_bounds`, `is_sparse`, `matrix_definition`, `scalar_definition`, `schema_version`, `serialize`, `source_representation`, `tensor_definition`, `vector_definition` |
| `input::NativeEntries` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `clone`, `define`, `fmt` |
| `input::EncodedRepresentation` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `ELEMENT_BYTES`, `decode_element`, `encode_element` |
| `integer` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `real` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `scalar::BindingReport` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `clone`, `fmt`, `objects`, `outputs`, `placements` |
| `scalar::ComplexValue` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `Domain`, `ELEMENT_BYTES`, `Output`, `Real`, `addition`, `additive_identity`, `conjugation`, `convert_explicitly`, `decode_element`, `division`, `embed`, `embed_in_domain`, `encode_element`, `ieee_addition`, `ieee_conjugation`, `ieee_division`, `ieee_multiplication`, `ieee_negation`, `ieee_square_root`, `ieee_subtraction`, `im`, `magnitude`, `multiplication`, `multiplicative_identity`, `negation`, `re`, `square_root`, `subtraction`, `validate`, `validate_ieee` |
| `scalar::Finite` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `PROPAGATE_NONFINITE`, `clone`, `eq`, `fmt` |
| `scalar::Ieee754Propagation` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `PROPAGATE_NONFINITE`, `clone`, `eq`, `fmt` |
| `scalar::IntegerBounds` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `clone`, `contains`, `deserialize`, `eq`, `fmt`, `inclusive`, `representation_name`, `serialize` |
| `scalar::Literal` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `clone`, `fmt`, `token` |
| `scalar::ObjectBinding` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `axes`, `clone`, `component`, `domain`, `fmt`, `integer_bounds`, `intermediate_integer_bounds`, `object`, `representation`, `storage` |
| `scalar::PreparedScalar` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `binding_report`, `initialize` |
| `scalar::Scalar` | [3. Definitions, initializers and source data](TUTORIAL.md#3-definitions-initializers-and-source-data) | `Observation`, `Writer`, `clone`, `define`, `fmt`, `from_cartesian`, `from_decimal`, `from_initializer`, `imaginary_unit`, `initialize`, `literal_descriptor`, `prepare`, `with_integer_bounds`, `with_representation`, `write_result_to` |
| `scalar::ScalarObservation` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `byte_len`, `encoded_object`, `fmt`, `native_value`, `representation_name` |
| `scalar::ScalarState` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `Writer`, `encoded_object`, `execution_context`, `from_cartesian`, `integer_bounds`, `observe`, `representation_name`, `try_clone`, `try_clone_as`, `try_clone_exact_as`, `try_into_representation`, `write_native_value`, `write_result_to` |
| `scalar::ScalarUpdate` | [5. Preparation, environment and joint binding](TUTORIAL.md#5-preparation-environment-and-joint-binding) | `destination`, `fmt`, `from`, `values` |
| `scalar::ScalarValue` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `Writer`, `additive_identity`, `clone`, `eq`, `fmt`, `imaginary_unit`, `multiplicative_identity`, `native_value`, `try_clone_as`, `try_clone_exact_as`, `try_from_native`, `try_from_native_with_policy`, `try_into_representation`, `write_result_to` |
| `scalar::BooleanLogic` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `conjunction`, `disjunction`, `negation` |
| `scalar::DomainArithmetic` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `Output`, `embed` |
| `scalar::ExplicitConversion` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `convert_explicitly` |
| `scalar::IntegerArithmetic` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `euclidean_division`, `euclidean_remainder`, `floor_division` |
| `scalar::NonFinitePolicy` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `PROPAGATE_NONFINITE` |
| `scalar::RealRounding` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `ceiling`, `floor`, `ieee_ceiling`, `ieee_floor`, `ieee_nearest_integer`, `ieee_truncation`, `nearest_integer`, `truncation` |
| `scalar::Representation` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `Domain`, `validate`, `validate_ieee` |
| `scalar::ScalarAbsoluteValue` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `absolute_value`, `ieee_absolute_value`, `ieee_squared_magnitude`, `squared_magnitude` |
| `scalar::ScalarArithmetic` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `addition`, `additive_identity`, `conjugation`, `ieee_addition`, `ieee_conjugation`, `ieee_multiplication`, `ieee_negation`, `ieee_subtraction`, `multiplication`, `multiplicative_identity`, `negation`, `subtraction` |
| `scalar::ScalarDivision` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `division`, `ieee_division` |
| `scalar::ScalarEmbedding` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `Output`, `embed_in_domain` |
| `scalar::ScalarMagnitude` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `Real`, `magnitude` |
| `scalar::ScalarSquareRoot` | [2. Scalar-only programs](TUTORIAL.md#2-scalar-only-programs) | `ieee_square_root`, `square_root` |
| `CodomainDestination` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `Error` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `clone`, `eq`, `fmt`, `from`, `kind`, `new` |
| `NewObject` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `clone`, `codomain`, `fmt` |
| `OperationFailure` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `error`, `fmt`, `from`, `into_source`, `source` |
| `ResultWriter` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | Every method is listed in the operation catalog below; overload signatures are retained in the reviewed JSON inventory. |
| `ThisObject` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `clone`, `fmt` |
| `tensor::Storage` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Antisymmetric`, `Dense`, `Diagonal`, `LowerTriangular`, `Sparse`, `StrictLowerTriangular`, `StrictUpperTriangular`, `Symmetric`, `UpperTriangular`, `clone`, `default`, `eq`, `fmt`, `name` |
| `tensor::BindingReport` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `clone`, `fmt`, `objects`, `outputs`, `placements` |
| `tensor::Matrix` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Observation`, `Writer`, `as_tensor`, `axes`, `clone`, `column_axis`, `define`, `element_view`, `fmt`, `from_initializer`, `from_tensor`, `initialize`, `into_tensor`, `prepare`, `reindexed_view`, `renamed_view`, `row_axis`, `view`, `view_mut`, `with_integer_bounds`, `with_representation`, `with_storage`, `write_result_to` |
| `tensor::MatrixObservation` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `as_tensor`, `axes`, `byte_len`, `column_axis`, `encoded_object`, `fmt`, `for_each_stored_entry`, `integer_bounds`, `into_tensor`, `native_value_at`, `native_values`, `representation_name`, `row_axis`, `stored_entries`, `stored_entry_count` |
| `tensor::MatrixState` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Writer`, `as_tensor`, `axes`, `column_axis`, `encoded_object`, `execution_context`, `integer_bounds`, `into_tensor`, `observe`, `observe_element`, `representation_name`, `row_axis`, `split_views_mut`, `storage`, `try_clone`, `try_clone_as`, `try_clone_exact_as`, `try_clone_with_storage`, `try_into_representation`, `try_into_storage`, `view`, `view_mut`, `write_native_element`, `write_native_values`, `write_result_to` |
| `tensor::MatrixUpdate` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `destination_axes`, `fmt`, `from`, `value_axes` |
| `tensor::ObjectBinding` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `axes`, `clone`, `component`, `domain`, `fmt`, `integer_bounds`, `intermediate_integer_bounds`, `object`, `representation`, `storage` |
| `tensor::PreparedMatrix` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `binding_report`, `initialize` |
| `tensor::PreparedTensor` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `binding_report`, `initialize` |
| `tensor::PreparedVector` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `binding_report`, `initialize` |
| `tensor::ReadyTensorView` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `axes`, `observe`, `representation_name`, `try_clone`, `try_clone_as` |
| `tensor::ReadyTensorViewMut` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `axes`, `observe`, `representation_name`, `try_clone`, `write_native_values` |
| `tensor::StoredEntry` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `clone`, `fmt`, `indices`, `native_value` |
| `tensor::Tensor` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Observation`, `Writer`, `axes`, `clone`, `define`, `element_view`, `fmt`, `from_initializer`, `initialize`, `permuted_view`, `prepare`, `reindexed_view`, `renamed_view`, `view`, `view_mut`, `with_integer_bounds`, `with_representation`, `with_storage`, `write_result_to` |
| `tensor::TensorObservation` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `axes`, `byte_len`, `encoded_object`, `fmt`, `for_each_stored_entry`, `integer_bounds`, `native_value_at`, `native_values`, `representation_name`, `storage`, `stored_entries`, `stored_entry_count` |
| `tensor::TensorState` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Writer`, `axes`, `encoded_object`, `execution_context`, `integer_bounds`, `observe`, `observe_element`, `representation_name`, `split_views_mut`, `storage`, `try_clone`, `try_clone_as`, `try_clone_exact_as`, `try_clone_with_storage`, `try_into_representation`, `try_into_storage`, `view`, `view_mut`, `write_native_element`, `write_native_values`, `write_result_to` |
| `tensor::TensorUpdate` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `destination_axes`, `fmt`, `from`, `value_axes` |
| `tensor::TensorViewMut` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | Marker, role bound, free function, macro or constant; see its public rustdoc contract. |
| `tensor::Vector` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Observation`, `Writer`, `as_tensor`, `axes`, `clone`, `component_axis`, `define`, `element_view`, `fmt`, `from_initializer`, `from_tensor`, `initialize`, `into_tensor`, `prepare`, `reindexed_view`, `renamed_view`, `view`, `view_mut`, `with_integer_bounds`, `with_representation`, `with_storage`, `write_result_to` |
| `tensor::VectorObservation` | [9. Observation, sparse traversal and persistence](TUTORIAL.md#9-observation-sparse-traversal-and-persistence) | `as_tensor`, `axes`, `byte_len`, `component_axis`, `encoded_object`, `fmt`, `for_each_stored_entry`, `integer_bounds`, `into_tensor`, `native_value_at`, `native_values`, `representation_name`, `stored_entries`, `stored_entry_count` |
| `tensor::VectorState` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `Writer`, `as_tensor`, `axes`, `component_axis`, `encoded_object`, `execution_context`, `integer_bounds`, `into_tensor`, `observe`, `observe_element`, `representation_name`, `split_views_mut`, `storage`, `try_clone`, `try_clone_as`, `try_clone_exact_as`, `try_clone_with_storage`, `try_into_representation`, `try_into_storage`, `view`, `view_mut`, `write_native_element`, `write_native_values`, `write_result_to` |
| `tensor::VectorUpdate` | [4. Mathematical indices and borrowed views](TUTORIAL.md#4-mathematical-indices-and-borrowed-views) | `destination_axes`, `fmt`, `from`, `value_axes` |
| `WriteResultTo` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `Writer`, `write_result_to` |
| `Result` | [6. Explicit ownership, destinations and errors](TUTORIAL.md#6-explicit-ownership-destinations-and-errors) | `Err`, `Ok` |

## ResultWriter operation catalog

Each name below may have several source/destination/domain overloads. The
ownership lesson applies to each existing overload; a missing overload is
not inferred from this index. Read the role-specific signature in rustdoc.

`absolute_value`, `axis_euclidean_normalization`, `axis_euclidean_norms`, `axis_permutation`, `axis_reindexing`, `axis_renaming`, `axis_scalar_multiplication`, `axis_squared_euclidean_norms`, `axis_summation`, `batched_contraction`, `bilinear_inner_product`, `binary_entrywise_mapping`, `binary_function_application`, `broadcasting`, `ceiling`, `cholesky_factorization`, `column_permutation`, `conjugation`, `constant_assignment`, `contraction`, `conversion`, `cross_product`, `domain_embedding`, `eigendecomposition`, `eigenvalues`, `eigenvectors`, `entrywise_division`, `entrywise_mapping`, `euclidean_division`, `euclidean_norm`, `euclidean_normalization`, `euclidean_remainder`, `exact_conversion`, `exterior_product`, `floor`, `floor_division`, `frobenius_norm`, `frobenius_normalization`, `function_application`, `hadamard_product`, `hermitian_eigendecomposition`, `hermitian_inner_product`, `hermitian_transpose`, `independent_copy`, `least_squares`, `left_singular_vectors`, `linear_solve`, `logical_conjunction`, `logical_disjunction`, `logical_negation`, `lower_triangular_factor`, `lower_triangular_solve`, `lu_factorization`, `matrix_multiplication`, `matrix_vector_multiplication`, `maximum_absolute_magnitude`, `nearest_integer`, `negation`, `orthonormal_column_factor`, `positive_definite_solve`, `qr_factorization`, `right_singular_vectors_adjoint`, `row_permutation`, `scalar_addition`, `scalar_division`, `scalar_multiplication`, `scalar_subtraction`, `schur_decomposition`, `schur_form`, `schur_vectors`, `singular_value_decomposition`, `singular_values`, `square_root`, `squared_euclidean_norm`, `squared_frobenius_norm`, `squared_magnitude`, `storage_conversion`, `summation`, `tensor_addition`, `tensor_product`, `tensor_subtraction`, `trace`, `transpose`, `truncation`, `upper_triangular_factor`, `upper_triangular_solve`.

The [reviewed machine-readable inventory](../../../tests/staged-math-consumer/public_api_catalog.json)
retains every own signature and implementation bound. The audit rejects an
added/removed export, method overload or signature until the documentation
inventory is explicitly reviewed and regenerated. A regenerated inventory
does not itself prove that prose or numerical tests are complete.

Verification: build all-feature public docs, then run
`python3 tests/staged-math-consumer/audit_public_api.py`. Use `--write` only
after reviewing corresponding tutorial changes; frozen numerical assets are
never generated or modified by this audit.
