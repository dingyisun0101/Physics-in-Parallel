//! Shared first-binding compiler and lifecycle, independent of public math layers.
#[macro_use]
mod output;
#[cfg(all(feature = "sparse", feature = "algorithms", feature = "cpu"))]
pub(crate) use output::produce_sparse_canonical;
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) use output::produce_values;
mod allocation;
#[cfg(feature = "algorithms")]
mod snapshot;
#[cfg(feature = "algorithms")]
pub(crate) use snapshot::RunSnapshot;
mod arithmetic;
#[cfg(feature = "cpu")]
mod cpu_bulk;
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
mod cpu_bulk_sse2;
#[cfg(feature = "transforms")]
pub(crate) use arithmetic::Arithmetic as KernelArithmetic;
#[cfg(feature = "tensor")]
mod array_literal;
#[cfg(feature = "tensor")]
mod assignment;
#[cfg(feature = "tensor")]
mod fold;
#[cfg(feature = "tensor")]
mod inner_product;
#[cfg(feature = "tensor")]
mod progression;
#[cfg(feature = "tensor")]
pub(crate) use array_literal::ArrayLiteral;
#[cfg(feature = "tensor")]
pub(crate) use assignment::{AxisScalarMultiplication, ConstantAssignment};
#[cfg(feature = "tensor")]
pub(crate) use inner_product::InnerProduct;
#[cfg(feature = "tensor")]
pub(crate) use progression::ArithmeticProgression;
mod constants;
#[cfg(feature = "tensor")]
mod packed;
#[cfg(feature = "tensor")]
pub(crate) use packed::canonical::CanonicalEntries;
#[cfg(feature = "sparse")]
mod sparse;
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) use allocation::host_allocation;
pub(crate) use constants::{CartesianComponents, ImaginaryUnit};
#[cfg(all(feature = "tensor", feature = "cpu"))]
mod dense_metric;
mod metric;
mod scaled_norm;
pub(crate) use metric::MetricPrimitive;
#[cfg(feature = "tensor")]
pub(crate) use metric::{AxisMetric, Normalization};
#[cfg(feature = "algorithms")]
pub(crate) use scaled_norm::{norm_f32 as stable_f32_norm, norm_f64 as stable_f64_norm};
#[cfg(feature = "tensor")]
mod algebra;
#[cfg(all(feature = "tensor", feature = "cpu"))]
mod contraction_shape;
#[cfg(all(feature = "tensor", feature = "cpu"))]
mod dense_algebra;
#[cfg(all(feature = "tensor", feature = "cpu"))]
mod dense_contraction;
#[cfg(feature = "tensor")]
mod index_iteration;
#[cfg(all(feature = "tensor", feature = "cpu"))]
mod matrix_kernel;
#[cfg(feature = "tensor")]
mod vector;
#[cfg(feature = "tensor")]
pub(crate) use algebra::{BroadcastPrimitive, NativeProduct, ProductPrimitive, ReductionPrimitive};
#[cfg(feature = "tensor")]
pub(crate) use vector::{TracePrimitive, VectorProduct};
mod bounds;
mod embedding;
mod operations;
pub(crate) use embedding::{
    DomainInclusion, default_embedding_representation, embedding_representation,
    embedding_requirement,
};
pub(crate) use operations::{BinaryPrimitive, CastPrimitive, CopyPrimitive, UnaryPrimitive};
#[cfg(feature = "tensor")]
pub(crate) use operations::{IdentityMatrix, PermutationPrimitive, StorageCopyPrimitive};
mod checkpoint;
mod collection;
#[cfg(feature = "structures")]
mod composite;
pub(crate) use checkpoint::CheckpointObservation;
#[cfg(feature = "structures")]
pub(crate) use composite::CompositeBinding;
mod retained;
pub(crate) use retained::{PreparedRetained, prepare_retained};
mod collector;
mod compiled;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(crate) use cuda::select as cuda_select;
mod destination_unary;
mod diagnostic;
mod domain_checks;
mod domain_resolution;
pub(crate) use destination_unary::DestinationUnary;
#[cfg(feature = "algorithms")]
pub(crate) use diagnostic::at_local_entry as kernel_entry_error;
pub(crate) use domain_checks::validate_primitive_domains;
mod element;
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) use element::Element as KernelElement;
mod general;
mod host;
#[cfg(feature = "sparse")]
mod indexed;
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) use general::failure as kernel_failure;
pub(crate) use host::{BinaryMapping, GeneratedNative, UnaryMapping};
#[cfg(feature = "sparse")]
pub(crate) use indexed::{IndexedEncoded, IndexedNative};
mod graph;
#[cfg(test)]
mod inference_tests;
mod instruction;
mod layout;
#[cfg(all(test, feature = "cpu", feature = "tensor"))]
mod layout_tests;
mod placement;
mod plan;
mod ready;
mod resolve;
pub(crate) use resolve::representation_domain;
mod native_data;
#[cfg(feature = "cpu")]
mod reuse;
pub(crate) mod runtime;
#[cfg(all(feature = "cpu", feature = "tensor"))]
mod zeroed;
pub(crate) use ready::{assign as ready_assign, binary as ready_binary, unary as ready_unary};
mod storage;
mod write;
pub(crate) use write::WriteNative;
pub(crate) mod value;
#[cfg(all(feature = "structures", feature = "serde"))]
pub(crate) use collection::observe_roots;
pub(crate) use collection::{
    CollectionBindings, PreparedCollection, ResidentObjects, RootObservation, observe_root,
    prepare_collection,
};
#[cfg(feature = "structures")]
pub(crate) use collection::{convert_roots, derive_roots};
pub(crate) use collector::{CapturedObject, ObjectRequirements};
pub use plan::{BindingReport, ObjectBinding, OperationPlacement, WorkingStorageRequirement};
pub(crate) use plan::{PreparedObject, execution_error};
pub(crate) type InferredPreparedObject = PreparedObject<crate::domain::Inferred>;

#[cfg(all(feature = "cuda", feature = "algorithms"))]
pub(crate) use cuda::algebra::transpose as cuda_transpose;

#[cfg(feature = "cuda")]
pub(crate) use cuda::PreparedCudaPrimitive;

#[cfg(all(feature = "cuda", any(feature = "algorithms", feature = "structures")))]
pub(crate) mod device;

#[cfg(all(test, feature = "cuda", feature = "tensor"))]
pub(crate) use cuda::elementwise_tests::device as test_initialize_device;
