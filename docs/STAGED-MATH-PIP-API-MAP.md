# Legacy PiP mathematical API map

This finite source audit complements the [coverage ledger](../crates/staged-math/docs/COVERAGE.md).
It maps mathematical meaning; it does **not** certify all domains, storage formats,
layouts, destinations, backends or performance. The [completion requirements](STAGED-MATH-COMPLETION.md)
remain binding. Evidence filenames refer to `tests/staged-math-consumer/tests`.

`mapped` identifies an implemented equivalent; `semantic` records an intentional
contract change; `partial` requires more coverage/composition work; `pending`
is a required missing implementation. Old operator aliases, indexing wrappers
and unchecked mutation are replaced by the approved named, checked grammar.

Each declaration gets its own row, including builder methods with the same name.
The checks below inspect source only and never regenerate frozen numerical references.

## `universal.rs`

Source SHA-256: `83b674e985ef39ef20dccb77b7ed7873d75cd016cb2f87751340ef1a4f9a037e`.

| Legacy declaration | Disposition | New meaning | Evidence and remaining difference |
| --- | --- | --- | --- |
| [`shape`:92](../src/math/tensor/universal.rs#L92) | mapped | axes(); each Axis::len() | `containers.rs`. Builder shape is metadata available before initialization. |
| [`set`:97](../src/math/tensor/universal.rs#L97) | mapped | write_native_element; selected assignment after initialization | `ready_writes.rs`. Builder writes become a complete input or generated recipe, without allocating a partial owner. |
| [`finish`:123](../src/math/tensor/universal.rs#L123) | semantic | from_initializer(...); prepare(...); initialize() | `initializers.rs`. No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe. |
| [`empty`:164](../src/math/tensor/universal.rs#L164) | semantic | from_initializer(...); prepare(...); initialize() | `initializers.rs`. No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe. |
| [`from_values`:172](../src/math/tensor/universal.rs#L172) | mapped | input::native_values with from_initializer | `cpu.rs`. Native source representation is a hard requirement. |
| [`from_entries`:191](../src/math/tensor/universal.rs#L191) | mapped | input::native_entries with from_initializer | `sparse.rs`. Coordinates are mathematical labels; duplicates error, rather than implicitly overwrite or accumulate. |
| [`zeros`:226](../src/math/tensor/universal.rs#L226) | mapped | initialization::zeros | `initializers.rs`.  |
| [`filled`:238](../src/math/tensor/universal.rs#L238) | mapped | initialization::constant | `initializers.rs`.  |
| [`from_fn`:256](../src/math/tensor/universal.rs#L256) | mapped | initialization::generated_native | `host_functions.rs`. The callback receives mathematical labels at launch; native result type is explicit. |
| [`identity`:274](../src/math/tensor/universal.rs#L274) | mapped | initialization::identity_matrix | `initializers.rs`.  |
| [`set_backend`:293](../src/math/tensor/universal.rs#L293) | semantic | with_storage before launch; try_clone_with_storage / try_into_storage afterwards | `sparse.rs`. Ready owners never rebind their storage or dtype. |
| [`shape`:306](../src/math/tensor/universal.rs#L306) | mapped | axes(); each Axis::len() | `containers.rs`. Builder shape is metadata available before initialization. |
| [`rank`:314](../src/math/tensor/universal.rs#L314) | semantic | axes().len() | `containers.rs`. Tensor order is distinct from algebraic matrix rank. |
| [`size`:319](../src/math/tensor/universal.rs#L319) | mapped | checked product of Axis::len() | `definitions.rs`. No implicit materialization or dtype selection is needed to inspect axes. |
| [`get`:324](../src/math/tensor/universal.rs#L324) | mapped | element_view; observe_element; native_value_at | `reindex_access.rs`. Indices are declared labels; one-based defaults do not wrap out-of-range coordinates. |
| [`set`:330](../src/math/tensor/universal.rs#L330) | mapped | write_native_element; selected assignment after initialization | `ready_writes.rs`. Builder writes become a complete input or generated recipe, without allocating a partial owner. |
| [`values`:343](../src/math/tensor/universal.rs#L343) | semantic | observe()?.native_values::<R>() | `sparse.rs`. Observation is independent host data; a dense slice explicitly materializes sparse values. |
| [`sum`:353](../src/math/tensor/universal.rs#L353) | mapped | summation | `reductions.rs`. Logical-order accumulation; checked intermediate overflow. |
| [`fill`:374](../src/math/tensor/universal.rs#L374) | mapped | constant_assignment | `filling_and_metrics.rs`. The receiver and scalar must agree in representation. |
| [`map`:399](../src/math/tensor/universal.rs#L399) | mapped | entrywise_mapping with explicit destination | `host_functions.rs`. Host callbacks have a declared native ABI and checked finite output. |
| [`map_in_place`:426](../src/math/tensor/universal.rs#L426) | mapped | entrywise_mapping with explicit destination | `host_functions.rs`. Host callbacks have a declared native ABI and checked finite output. |
| [`add`:440](../src/math/tensor/universal.rs#L440) | mapped | tensor_addition with NewObject or supplied destination | `destinations.rs`.  |
| [`subtract`:445](../src/math/tensor/universal.rs#L445) | mapped | tensor_subtraction with explicit destination | `algebra.rs`.  |
| [`multiply`:450](../src/math/tensor/universal.rs#L450) | mapped | hadamard_product with explicit destination | `algebra.rs`.  |
| [`divide`:455](../src/math/tensor/universal.rs#L455) | semantic | entrywise_division in a Field domain | `arithmetic_contract.rs`. Integers require an explicit quotient meaning or explicit field embedding; zero divisors error. |
| [`add_into`:469](../src/math/tensor/universal.rs#L469) | mapped | tensor_addition with NewObject or supplied destination | `destinations.rs`.  |
| [`subtract_into`:483](../src/math/tensor/universal.rs#L483) | mapped | tensor_subtraction with explicit destination | `algebra.rs`.  |
| [`multiply_into`:497](../src/math/tensor/universal.rs#L497) | mapped | hadamard_product with explicit destination | `algebra.rs`.  |
| [`divide_into`:511](../src/math/tensor/universal.rs#L511) | semantic | entrywise_division in a Field domain | `arithmetic_contract.rs`. Integers require an explicit quotient meaning or explicit field embedding; zero divisors error. |
| [`scale`:518](../src/math/tensor/universal.rs#L518) | mapped | scalar_multiplication | `algebra.rs`.  |
| [`conjugate`:527](../src/math/tensor/universal.rs#L527) | mapped | conjugation | `native_unary.rs`.  |
| [`abs`:532](../src/math/tensor/universal.rs#L532) | semantic | absolute_value; Complex uses an explicit Real codomain | `domain_embedding.rs`. Magnitude is Real, rather than a Complex value with a zero imaginary component. |
| [`norm_squared`:537](../src/math/tensor/universal.rs#L537) | semantic | entrywise squared_magnitude | `squared_magnitude.rs`. This old name describes entrywise squares, not a reduced norm; Complex results are Real. |
| [`sqrt`:542](../src/math/tensor/universal.rs#L542) | semantic | square_root | `native_unary.rs`. Principal branch, explicit admissible codomain; negative Real input errors unless explicitly embedded in Complex. |
| [`transpose`:547](../src/math/tensor/universal.rs#L547) | mapped | Matrix::transpose / hermitian_transpose; general Tensor axis_permutation and conjugation | `ranked_destinations.rs`.  |
| [`hermitian_transpose`:553](../src/math/tensor/universal.rs#L553) | mapped | Matrix::transpose / hermitian_transpose; general Tensor axis_permutation and conjugation | `ranked_destinations.rs`.  |
| [`dot`:593](../src/math/tensor/universal.rs#L593) | mapped | Tensor / Vector bilinear_inner_product and hermitian_inner_product | `tensor_inner_products.rs`. Fused logical-order pairing returns Scalar directly; ordered index sets must agree by argument position. |
| [`hermitian_dot`:609](../src/math/tensor/universal.rs#L609) | mapped | Tensor / Vector bilinear_inner_product and hermitian_inner_product | `tensor_inner_products.rs`. Fused logical-order pairing returns Scalar directly; ordered index sets must agree by argument position. |
| [`norm_squared_real`:624](../src/math/tensor/universal.rs#L624) | semantic | squared_euclidean_norm / euclidean_norm; Matrix uses Frobenius names | `filling_and_metrics.rs`. The scalar result is Real. Integer-to-Real is an explicit codomain change. |
| [`norm`:642](../src/math/tensor/universal.rs#L642) | semantic | squared_euclidean_norm / euclidean_norm; Matrix uses Frobenius names | `filling_and_metrics.rs`. The scalar result is Real. Integer-to-Real is an explicit codomain change. |
| [`cross`:647](../src/math/tensor/universal.rs#L647) | mapped | Vector::cross_product / exterior_product | `ranked_destinations.rs`. Three ordered components for cross product; explicit free-axis names for exterior product. |
| [`wedge`:678](../src/math/tensor/universal.rs#L678) | mapped | Vector::cross_product / exterior_product | `ranked_destinations.rs`. Three ordered components for cross product; explicit free-axis names for exterior product. |
| [`matmul`:719](../src/math/tensor/universal.rs#L719) | mapped | matrix_multiplication or explicit named-axis contraction | `ranked_destinations.rs`. A supplied destination keeps its own storage; every output is checked before publication. |
| [`matmul_into`:738](../src/math/tensor/universal.rs#L738) | mapped | matrix_multiplication or explicit named-axis contraction | `ranked_destinations.rs`. A supplied destination keeps its own storage; every output is checked before publication. |
| [`try_cast`:830](../src/math/tensor/universal.rs#L830) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |
| [`try_clone_as`:835](../src/math/tensor/universal.rs#L835) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |
| [`cast`:839](../src/math/tensor/universal.rs#L839) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |

## `universal_matrix.rs`

Source SHA-256: `8c4795ac385d58853bae4f3805c108c04bee23828da90b98593282197a5b8853`.

| Legacy declaration | Disposition | New meaning | Evidence and remaining difference |
| --- | --- | --- | --- |
| [`shape`:78](../src/math/tensor/universal_matrix.rs#L78) | mapped | axes(); each Axis::len() | `containers.rs`. Builder shape is metadata available before initialization. |
| [`set`:83](../src/math/tensor/universal_matrix.rs#L83) | mapped | write_native_element; selected assignment after initialization | `ready_writes.rs`. Builder writes become a complete input or generated recipe, without allocating a partial owner. |
| [`finish`:88](../src/math/tensor/universal_matrix.rs#L88) | semantic | from_initializer(...); prepare(...); initialize() | `initializers.rs`. No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe. |
| [`empty`:97](../src/math/tensor/universal_matrix.rs#L97) | semantic | from_initializer(...); prepare(...); initialize() | `initializers.rs`. No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe. |
| [`from_values`:108](../src/math/tensor/universal_matrix.rs#L108) | mapped | input::native_values with from_initializer | `cpu.rs`. Native source representation is a hard requirement. |
| [`from_entries`:118](../src/math/tensor/universal_matrix.rs#L118) | mapped | input::native_entries with from_initializer | `sparse.rs`. Coordinates are mathematical labels; duplicates error, rather than implicitly overwrite or accumulate. |
| [`zeros`:131](../src/math/tensor/universal_matrix.rs#L131) | mapped | initialization::zeros | `initializers.rs`.  |
| [`filled`:136](../src/math/tensor/universal_matrix.rs#L136) | mapped | initialization::constant | `initializers.rs`.  |
| [`from_fn`:146](../src/math/tensor/universal_matrix.rs#L146) | mapped | initialization::generated_native | `host_functions.rs`. The callback receives mathematical labels at launch; native result type is explicit. |
| [`identity`:161](../src/math/tensor/universal_matrix.rs#L161) | mapped | initialization::identity_matrix | `initializers.rs`.  |
| [`set_backend`:171](../src/math/tensor/universal_matrix.rs#L171) | semantic | with_storage before launch; try_clone_with_storage / try_into_storage afterwards | `sparse.rs`. Ready owners never rebind their storage or dtype. |
| [`rows`:175](../src/math/tensor/universal_matrix.rs#L175) | mapped | row_axis / column_axis / component_axis; len() | `containers.rs`. A vector batch is a Tensor or Matrix with explicit batch/component axes. |
| [`columns`:179](../src/math/tensor/universal_matrix.rs#L179) | mapped | row_axis / column_axis / component_axis; len() | `containers.rs`. A vector batch is a Tensor or Matrix with explicit batch/component axes. |
| [`shape`:183](../src/math/tensor/universal_matrix.rs#L183) | mapped | axes(); each Axis::len() | `containers.rs`. Builder shape is metadata available before initialization. |
| [`size`:187](../src/math/tensor/universal_matrix.rs#L187) | mapped | checked product of Axis::len() | `definitions.rs`. No implicit materialization or dtype selection is needed to inspect axes. |
| [`get`:191](../src/math/tensor/universal_matrix.rs#L191) | mapped | element_view; observe_element; native_value_at | `reindex_access.rs`. Indices are declared labels; one-based defaults do not wrap out-of-range coordinates. |
| [`set`:195](../src/math/tensor/universal_matrix.rs#L195) | mapped | write_native_element; selected assignment after initialization | `ready_writes.rs`. Builder writes become a complete input or generated recipe, without allocating a partial owner. |
| [`values`:204](../src/math/tensor/universal_matrix.rs#L204) | semantic | observe()?.native_values::<R>() | `sparse.rs`. Observation is independent host data; a dense slice explicitly materializes sparse values. |
| [`fill`:208](../src/math/tensor/universal_matrix.rs#L208) | mapped | constant_assignment | `filling_and_metrics.rs`. The receiver and scalar must agree in representation. |
| [`add`:217](../src/math/tensor/universal_matrix.rs#L217) | mapped | tensor_addition with NewObject or supplied destination | `destinations.rs`.  |
| [`subtract`:221](../src/math/tensor/universal_matrix.rs#L221) | mapped | tensor_subtraction with explicit destination | `algebra.rs`.  |
| [`multiply`:225](../src/math/tensor/universal_matrix.rs#L225) | mapped | hadamard_product with explicit destination | `algebra.rs`.  |
| [`divide`:229](../src/math/tensor/universal_matrix.rs#L229) | semantic | entrywise_division in a Field domain | `arithmetic_contract.rs`. Integers require an explicit quotient meaning or explicit field embedding; zero divisors error. |
| [`add_into`:233](../src/math/tensor/universal_matrix.rs#L233) | mapped | tensor_addition with NewObject or supplied destination | `destinations.rs`.  |
| [`subtract_into`:237](../src/math/tensor/universal_matrix.rs#L237) | mapped | tensor_subtraction with explicit destination | `algebra.rs`.  |
| [`multiply_into`:241](../src/math/tensor/universal_matrix.rs#L241) | mapped | hadamard_product with explicit destination | `algebra.rs`.  |
| [`divide_into`:245](../src/math/tensor/universal_matrix.rs#L245) | semantic | entrywise_division in a Field domain | `arithmetic_contract.rs`. Integers require an explicit quotient meaning or explicit field embedding; zero divisors error. |
| [`scale`:249](../src/math/tensor/universal_matrix.rs#L249) | mapped | scalar_multiplication | `algebra.rs`.  |
| [`abs`:255](../src/math/tensor/universal_matrix.rs#L255) | semantic | absolute_value; Complex uses an explicit Real codomain | `domain_embedding.rs`. Magnitude is Real, rather than a Complex value with a zero imaginary component. |
| [`transpose`:261](../src/math/tensor/universal_matrix.rs#L261) | mapped | Matrix::transpose / hermitian_transpose; general Tensor axis_permutation and conjugation | `ranked_destinations.rs`.  |
| [`hermitian_transpose`:265](../src/math/tensor/universal_matrix.rs#L265) | mapped | Matrix::transpose / hermitian_transpose; general Tensor axis_permutation and conjugation | `ranked_destinations.rs`.  |
| [`matmul`:279](../src/math/tensor/universal_matrix.rs#L279) | mapped | matrix_multiplication or explicit named-axis contraction | `ranked_destinations.rs`. A supplied destination keeps its own storage; every output is checked before publication. |
| [`matmul_into`:285](../src/math/tensor/universal_matrix.rs#L285) | mapped | matrix_multiplication or explicit named-axis contraction | `ranked_destinations.rs`. A supplied destination keeps its own storage; every output is checked before publication. |
| [`trace`:289](../src/math/tensor/universal_matrix.rs#L289) | semantic | trace | `ranked_destinations.rs`. The new trace requires matching square index sets; old rectangular diagonal summation is expressible explicitly. |
| [`max_abs_real`:297](../src/math/tensor/universal_matrix.rs#L297) | semantic | maximum_absolute_magnitude with Real result | `filling_and_metrics.rs`. The maximum of an empty set errors; the old method returned zero. |
| [`mul_vector_into`:312](../src/math/tensor/universal_matrix.rs#L312) | mapped | matrix_vector_multiplication with a supplied Vector destination | `ranked_destinations.rs`.  |
| [`mul_vectors_into`:358](../src/math/tensor/universal_matrix.rs#L358) | partial | Tensor contraction over the component axis, with explicit free-axis permutation | `algebra.rs`. Batched contraction exists; the complete batch-layout/destination/performance qualification remains pending. |
| [`try_cast`:388](../src/math/tensor/universal_matrix.rs#L388) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |
| [`try_clone_as`:393](../src/math/tensor/universal_matrix.rs#L393) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |
| [`cast`:397](../src/math/tensor/universal_matrix.rs#L397) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |

## `universal_vector_list.rs`

Source SHA-256: `3b046a780850e7691d0111aff0a08e71c74458094bd347eee30fd802c3e0e2cd`.

| Legacy declaration | Disposition | New meaning | Evidence and remaining difference |
| --- | --- | --- | --- |
| [`shape`:77](../src/math/tensor/universal_vector_list.rs#L77) | mapped | axes(); each Axis::len() | `containers.rs`. Builder shape is metadata available before initialization. |
| [`set`:82](../src/math/tensor/universal_vector_list.rs#L82) | mapped | write_native_element; selected assignment after initialization | `ready_writes.rs`. Builder writes become a complete input or generated recipe, without allocating a partial owner. |
| [`set_vector`:92](../src/math/tensor/universal_vector_list.rs#L92) | mapped | selected view write_native_values or retained assignment | `ready_writes.rs`. All selected values are validated before publication; no escaping mutable native slice. |
| [`finish`:107](../src/math/tensor/universal_vector_list.rs#L107) | semantic | from_initializer(...); prepare(...); initialize() | `initializers.rs`. No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe. |
| [`empty`:116](../src/math/tensor/universal_vector_list.rs#L116) | semantic | from_initializer(...); prepare(...); initialize() | `initializers.rs`. No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe. |
| [`from_values`:127](../src/math/tensor/universal_vector_list.rs#L127) | mapped | input::native_values with from_initializer | `cpu.rs`. Native source representation is a hard requirement. |
| [`from_entries`:141](../src/math/tensor/universal_vector_list.rs#L141) | mapped | input::native_entries with from_initializer | `sparse.rs`. Coordinates are mathematical labels; duplicates error, rather than implicitly overwrite or accumulate. |
| [`zeros`:158](../src/math/tensor/universal_vector_list.rs#L158) | mapped | initialization::zeros | `initializers.rs`.  |
| [`filled`:167](../src/math/tensor/universal_vector_list.rs#L167) | mapped | initialization::constant | `initializers.rs`.  |
| [`from_fn`:177](../src/math/tensor/universal_vector_list.rs#L177) | mapped | initialization::generated_native | `host_functions.rs`. The callback receives mathematical labels at launch; native result type is explicit. |
| [`set_backend`:199](../src/math/tensor/universal_vector_list.rs#L199) | semantic | with_storage before launch; try_clone_with_storage / try_into_storage afterwards | `sparse.rs`. Ready owners never rebind their storage or dtype. |
| [`dim`:203](../src/math/tensor/universal_vector_list.rs#L203) | mapped | row_axis / column_axis / component_axis; len() | `containers.rs`. A vector batch is a Tensor or Matrix with explicit batch/component axes. |
| [`num_vectors`:207](../src/math/tensor/universal_vector_list.rs#L207) | mapped | row_axis / column_axis / component_axis; len() | `containers.rs`. A vector batch is a Tensor or Matrix with explicit batch/component axes. |
| [`shape`:211](../src/math/tensor/universal_vector_list.rs#L211) | mapped | axes(); each Axis::len() | `containers.rs`. Builder shape is metadata available before initialization. |
| [`get`:215](../src/math/tensor/universal_vector_list.rs#L215) | mapped | element_view; observe_element; native_value_at | `reindex_access.rs`. Indices are declared labels; one-based defaults do not wrap out-of-range coordinates. |
| [`set`:219](../src/math/tensor/universal_vector_list.rs#L219) | mapped | write_native_element; selected assignment after initialization | `ready_writes.rs`. Builder writes become a complete input or generated recipe, without allocating a partial owner. |
| [`vector`:228](../src/math/tensor/universal_vector_list.rs#L228) | mapped | fixed-index Selection and selected observation | `strided_views.rs`. Selections preserve the remaining mathematical index sets; public observations own their values. |
| [`vector_into`:246](../src/math/tensor/universal_vector_list.rs#L246) | mapped | fixed-index Selection and selected observation | `strided_views.rs`. Selections preserve the remaining mathematical index sets; public observations own their values. |
| [`axis_into`:272](../src/math/tensor/universal_vector_list.rs#L272) | mapped | fixed-index Selection and selected observation | `strided_views.rs`. Selections preserve the remaining mathematical index sets; public observations own their values. |
| [`set_vector`:295](../src/math/tensor/universal_vector_list.rs#L295) | mapped | selected view write_native_values or retained assignment | `ready_writes.rs`. All selected values are validated before publication; no escaping mutable native slice. |
| [`axis`:308](../src/math/tensor/universal_vector_list.rs#L308) | mapped | fixed-index Selection and selected observation | `strided_views.rs`. Selections preserve the remaining mathematical index sets; public observations own their values. |
| [`set_axis`:325](../src/math/tensor/universal_vector_list.rs#L325) | mapped | selected view write_native_values or retained assignment | `ready_writes.rs`. All selected values are validated before publication; no escaping mutable native slice. |
| [`values`:343](../src/math/tensor/universal_vector_list.rs#L343) | semantic | observe()?.native_values::<R>() | `sparse.rs`. Observation is independent host data; a dense slice explicitly materializes sparse values. |
| [`fill`:347](../src/math/tensor/universal_vector_list.rs#L347) | mapped | constant_assignment | `filling_and_metrics.rs`. The receiver and scalar must agree in representation. |
| [`scale_vectors`:356](../src/math/tensor/universal_vector_list.rs#L356) | mapped | axis_scalar_multiplication | `filling_and_metrics.rs`. Scales have exactly the remaining ordered index sets, without a broadcast temporary. |
| [`norms`:394](../src/math/tensor/universal_vector_list.rs#L394) | semantic | axis_euclidean_norms with Real codomain | `algebra.rs`. Complex magnitudes return Real; integer metrics need explicit Real domain selection. |
| [`norms_real`:403](../src/math/tensor/universal_vector_list.rs#L403) | semantic | axis_euclidean_norms with Real codomain | `algebra.rs`. Complex magnitudes return Real; integer metrics need explicit Real domain selection. |
| [`normalize`:435](../src/math/tensor/universal_vector_list.rs#L435) | semantic | axis_euclidean_normalization | `algebra.rs`. A zero vector reports a domain error; it is not silently left unchanged. |
| [`to_polar`:450](../src/math/tensor/universal_vector_list.rs#L450) | partial | axis_euclidean_norms and axis_euclidean_normalization | `algebra.rs`. Old polar meant magnitude plus unit direction in any dimension, not spherical angles. Nonzero vectors compose; explicit treatment of zero directions is still required. |
| [`add`:473](../src/math/tensor/universal_vector_list.rs#L473) | mapped | tensor_addition with NewObject or supplied destination | `destinations.rs`.  |
| [`subtract`:477](../src/math/tensor/universal_vector_list.rs#L477) | mapped | tensor_subtraction with explicit destination | `algebra.rs`.  |
| [`multiply`:481](../src/math/tensor/universal_vector_list.rs#L481) | mapped | hadamard_product with explicit destination | `algebra.rs`.  |
| [`divide`:485](../src/math/tensor/universal_vector_list.rs#L485) | semantic | entrywise_division in a Field domain | `arithmetic_contract.rs`. Integers require an explicit quotient meaning or explicit field embedding; zero divisors error. |
| [`add_into`:493](../src/math/tensor/universal_vector_list.rs#L493) | mapped | tensor_addition with NewObject or supplied destination | `destinations.rs`.  |
| [`subtract_into`:501](../src/math/tensor/universal_vector_list.rs#L501) | mapped | tensor_subtraction with explicit destination | `algebra.rs`.  |
| [`multiply_into`:509](../src/math/tensor/universal_vector_list.rs#L509) | mapped | hadamard_product with explicit destination | `algebra.rs`.  |
| [`divide_into`:517](../src/math/tensor/universal_vector_list.rs#L517) | semantic | entrywise_division in a Field domain | `arithmetic_contract.rs`. Integers require an explicit quotient meaning or explicit field embedding; zero divisors error. |
| [`scale`:521](../src/math/tensor/universal_vector_list.rs#L521) | mapped | scalar_multiplication | `algebra.rs`.  |
| [`try_cast`:529](../src/math/tensor/universal_vector_list.rs#L529) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |
| [`try_clone_as`:534](../src/math/tensor/universal_vector_list.rs#L534) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |
| [`cast`:538](../src/math/tensor/universal_vector_list.rs#L538) | semantic | try_into_representation / try_clone_as; exact_conversion when required | `conversions.rs`. Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source. |

## `rank_2/matrix/generic.rs`

Source SHA-256: `4835038e4e633e8736537af8918c5411530114fbe60bfafe2ad71ea2b0d0c258`.

These declarations include methods inherited by the publicly exported structured
matrix aliases and concrete-backend-only methods retained here for reference.
Structured representation invariants, canonical-entry filling and preservation
are implemented for all seven compact storage families; the complete inherited
operation/layout/performance qualification remains pending.

| Legacy declaration | Disposition | New meaning | Evidence and remaining difference |
| --- | --- | --- | --- |
| [`empty`:144](../src/math/tensor/rank_2/matrix/generic.rs#L144) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`zeros`:150](../src/math/tensor/rank_2/matrix/generic.rs#L150) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`rows`:156](../src/math/tensor/rank_2/matrix/generic.rs#L156) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`cols`:162](../src/math/tensor/rank_2/matrix/generic.rs#L162) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`max_abs_real`:172](../src/math/tensor/rank_2/matrix/generic.rs#L172) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`shape`:204](../src/math/tensor/rank_2/matrix/generic.rs#L204) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`size`:210](../src/math/tensor/rank_2/matrix/generic.rs#L210) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`get`:216](../src/math/tensor/rank_2/matrix/generic.rs#L216) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`get_flat`:222](../src/math/tensor/rank_2/matrix/generic.rs#L222) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`mul_vector_into`:233](../src/math/tensor/rank_2/matrix/generic.rs#L233) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`mul_vectors_into`:289](../src/math/tensor/rank_2/matrix/generic.rs#L289) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`set`:388](../src/math/tensor/rank_2/matrix/generic.rs#L388) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`set_flat`:394](../src/math/tensor/rank_2/matrix/generic.rs#L394) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`fill`:405](../src/math/tensor/rank_2/matrix/generic.rs#L405) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`to_dense_matrix`:498](../src/math/tensor/rank_2/matrix/generic.rs#L498) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`add`:511](../src/math/tensor/rank_2/matrix/generic.rs#L511) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`sub`:520](../src/math/tensor/rank_2/matrix/generic.rs#L520) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`elem_mul`:529](../src/math/tensor/rank_2/matrix/generic.rs#L529) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`elem_div`:538](../src/math/tensor/rank_2/matrix/generic.rs#L538) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`scalar_mul`:547](../src/math/tensor/rank_2/matrix/generic.rs#L547) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`transpose`:586](../src/math/tensor/rank_2/matrix/generic.rs#L586) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`hermitian_transpose`:598](../src/math/tensor/rank_2/matrix/generic.rs#L598) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`matmul`:611](../src/math/tensor/rank_2/matrix/generic.rs#L611) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`add_to_dense`:628](../src/math/tensor/rank_2/matrix/generic.rs#L628) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`sub_to_dense`:639](../src/math/tensor/rank_2/matrix/generic.rs#L639) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`elem_mul_to_dense`:650](../src/math/tensor/rank_2/matrix/generic.rs#L650) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`elem_div_to_dense`:661](../src/math/tensor/rank_2/matrix/generic.rs#L661) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`scalar_mul_to_dense`:672](../src/math/tensor/rank_2/matrix/generic.rs#L672) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`transpose_to_dense`:680](../src/math/tensor/rank_2/matrix/generic.rs#L680) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`hermitian_transpose_to_dense`:688](../src/math/tensor/rank_2/matrix/generic.rs#L688) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`matmul_to_dense`:696](../src/math/tensor/rank_2/matrix/generic.rs#L696) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`trace`:712](../src/math/tensor/rank_2/matrix/generic.rs#L712) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`abs`:724](../src/math/tensor/rank_2/matrix/generic.rs#L724) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`try_from_vec`:734](../src/math/tensor/rank_2/matrix/generic.rs#L734) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`from_vec`:760](../src/math/tensor/rank_2/matrix/generic.rs#L760) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`from_fn`:766](../src/math/tensor/rank_2/matrix/generic.rs#L766) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`try_cast_to`:779](../src/math/tensor/rank_2/matrix/generic.rs#L779) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`cast_to`:788](../src/math/tensor/rank_2/matrix/generic.rs#L788) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`to_sparse`:796](../src/math/tensor/rank_2/matrix/generic.rs#L796) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`from_triplets`:805](../src/math/tensor/rank_2/matrix/generic.rs#L805) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`try_cast_to`:820](../src/math/tensor/rank_2/matrix/generic.rs#L820) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`cast_to`:829](../src/math/tensor/rank_2/matrix/generic.rs#L829) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`to_dense`:837](../src/math/tensor/rank_2/matrix/generic.rs#L837) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |
| [`nnz`:845](../src/math/tensor/rank_2/matrix/generic.rs#L845) | pending | Structured Matrix equivalent | Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior. |

## `rank_n/dense_rand.rs`

Source SHA-256: `d7abdb0610dac737368b217796a7c13fbf0b40a68e01b19b37cd7af5626547c7`.

| Legacy declaration | Disposition | New meaning | Evidence and remaining difference |
| --- | --- | --- | --- |
| [`new`:176](../src/math/tensor/rank_n/dense_rand.rs#L176) | pending | Explicit random initializer and retained stream state | Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart. |
| [`fill`:265](../src/math/tensor/rank_n/dense_rand.rs#L265) | pending | Explicit random initializer and retained stream state | Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart. |
| [`fill_at`:287](../src/math/tensor/rank_n/dense_rand.rs#L287) | pending | Explicit random initializer and retained stream state | Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart. |
| [`kind`:363](../src/math/tensor/rank_n/dense_rand.rs#L363) | pending | Explicit random initializer and retained stream state | Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart. |
| [`set_kind`:368](../src/math/tensor/rank_n/dense_rand.rs#L368) | pending | Explicit random initializer and retained stream state | Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart. |
| [`resolved_rng`:373](../src/math/tensor/rank_n/dense_rand.rs#L373) | pending | Explicit random initializer and retained stream state | Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart. |

## Public structured aliases

Source SHA-256: `326c6c4ac9a66bb0dd3d700bcd510be5df3673c086f9ce4b678eb51fc8c97bb5`.

| Legacy type | Disposition | Required behavior |
| --- | --- | --- |
| [`DiagonalMatrix`:50](../src/math/tensor/rank_2/matrix/structured.rs#L50) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |
| [`SymmetricMatrix`:51](../src/math/tensor/rank_2/matrix/structured.rs#L51) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |
| [`AntiSymmetricMatrix`:52](../src/math/tensor/rank_2/matrix/structured.rs#L52) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |
| [`UpperTriangularMatrix`:53](../src/math/tensor/rank_2/matrix/structured.rs#L53) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |
| [`StrictUpperTriangularMatrix`:54](../src/math/tensor/rank_2/matrix/structured.rs#L54) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |
| [`LowerTriangularMatrix`:55](../src/math/tensor/rank_2/matrix/structured.rs#L55) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |
| [`StrictLowerTriangularMatrix`:56](../src/math/tensor/rank_2/matrix/structured.rs#L56) | partial | The common Matrix API supplies all seven Storage forms; packed.rs, reflected.rs and canonical_initializers.rs cover native representations, canonical recipe composition, checked whole/selected/retained writes and independent copies. compact_encoding.rs covers schema-three deferred persistence. structured_algebra.rs covers structurally bounded products and direct compact triangular substitution. Complete inherited operation/layout and representative performance qualification remains pending. |

## Public random-fill capability

| Legacy declaration | Disposition | Required behavior |
| --- | --- | --- |
| [`TensorRandElement::try_fill_slice`:475](../src/math/tensor/rank_n/dense_rand.rs#L475) | pending | Explicit native and indexed random filling with preserved stream coordinates and validated distributions. |
| [`TensorRandElement::try_fill_slice_indexed`:480](../src/math/tensor/rank_n/dense_rand.rs#L480) | pending | Explicit native and indexed random filling with preserved stream coordinates and validated distributions. |
| [`TensorRandElement::try_fill`:489](../src/math/tensor/rank_n/dense_rand.rs#L489) | pending | Explicit native and indexed random filling with preserved stream coordinates and validated distributions. |
| [`TensorRandElement::fill`:497](../src/math/tensor/rank_n/dense_rand.rs#L497) | pending | Explicit native and indexed random filling with preserved stream coordinates and validated distributions. |

## Advanced raw storage

Source SHA-256: `060616842bd41ad4b4d8dc4aba3fdab5fb90b7b00fa0d1cc4029738a02154230`.

`advanced::RawStorage` exposes flat ordinal reads/writes, optional dense slices,
collected entries and visitor traversal. The new API has checked mathematical
point access, coherent selected observation and host mapping, but no public
mutable native slice. This is a deliberate ownership boundary. Observations
provide typed collected entries and a checked visitor in mathematical
coordinates, including sparse/reversed/permuted forms without dense expansion.

| Legacy declaration | Disposition | New meaning |
| --- | --- | --- |
| [`RawStorage::value_at_index`:84](../src/advanced.rs#L84) | semantic | Mathematical point access, independent typed observation or transactional native writes; no public escaping mutable slice. |
| [`RawStorage::set_value_at_index`:85](../src/advanced.rs#L85) | semantic | Mathematical point access, independent typed observation or transactional native writes; no public escaping mutable slice. |
| [`RawStorage::dense_values`:86](../src/advanced.rs#L86) | semantic | Mathematical point access, independent typed observation or transactional native writes; no public escaping mutable slice. |
| [`RawStorage::dense_values_mut`:87](../src/advanced.rs#L87) | semantic | Mathematical point access, independent typed observation or transactional native writes; no public escaping mutable slice. |
| [`RawStorage::stored_entries`:88](../src/advanced.rs#L88) | mapped | Observation.stored_entries / for_each_stored_entry: exact native values and mathematical coordinates; stored_entries.rs covers all 17 representations and sparse/strided forms. Sparse point reads never expand a dense cache. Performance qualification remains separate. |
| [`RawStorage::for_each_stored_entry`:92](../src/advanced.rs#L92) | mapped | Observation.stored_entries / for_each_stored_entry: exact native values and mathematical coordinates; stored_entries.rs covers all 17 representations and sparse/strided forms. Sparse point reads never expand a dense cache. Performance qualification remains separate. |

The old private generic tensor and layout modules are implementation references,
not separately importable public layers. Public structured aliases above are
included because their inherited methods remain externally callable.

## Audit gate

Declarations and aliases: **195**; mapped: 89, partial: 9, pending: 54, semantic: 43.

Run `python3 tests/migration/audit_math_surface.py` to check that every current
declaration and reviewed source hash still matches this map. Updating it requires
explicit `--write`; this command never changes baseline assets.
