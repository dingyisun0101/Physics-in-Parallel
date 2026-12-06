# Canonical numerical encoding

The package owns the numerical format. Users choose a source or destination;
they do not choose byte order. `encoded_object()` captures coherent current
values and metadata, preserving the bound dtype and its exact native bits.
Restoration retains bytes until admitted numerical initialization.

One `ENCODED_OBJECT_SCHEMA_VERSION` (currently 4) covers every supported scalar
representation and Dense, Sparse and compact storage. The envelope records the
source representation, ordered mathematical axes, optional names, permanent
Integer bounds and storage support. Storage metadata determines the canonical
payload layout; an object is never silently converted to a different storage.

The internal element encoding is little endian. Complex entries contain real
then imaginary components in their recorded precision. Booleans are exactly
zero or one. Dense values follow the declared logical axis order. Sparse records
contain a fixed-width unsigned 64-bit logical ordinal and one native value,
ordered by increasing ordinal. Compact values follow their documented canonical
support. Signed zero and full-width Integer values survive without a floating
intermediate. Pointer-width integers record their source width and require
explicit conversion on an incompatible host.

Metadata validation precedes numerical decoding. Wrong versions, unknown fields,
inconsistent byte counts, duplicate or out-of-range sparse ordinals, invalid
indices and incompatible compact support are errors. Invalid numerical values
are reported at initialization; reading metadata does not fill an owner.
Experimental envelopes from before this contract are rejected. In particular,
there is no legacy byte-order switch or silent reinterpretation.

`encoded_values::<R>` and `EncodedRepresentation` describe already canonical
source bytes. Their format validates the object representation selected by its
requirements or documented default; it never chooses the target dtype.
`EncodedObject` itself is a recipe: declare the required role and attach it
through `with_initializer`. Its `convert_as::<T>` and `convert_exact_as::<T>`
recipes describe explicit numerical conversions at launch. There are no
per-rank source-to-object convenience constructors.

The `serde` feature supplies deferred file/stream preparation. Ready scalar and
container owners or observations use `prepare_serialization_to(destination)`;
the corresponding definition type supplies `prepare_deserialization_from(source)`.
Both return one-shot operations. Preparation performs no reads or writes; owned
streams retain their ordinary Rust drop behavior. Saving observes values only at execution.
Loading retains validated raw sources; the returned definition still initializes
through compute. Prepared reads can also attach with `with_initializer`, or supply
independent per-run plans through `prepare_from`.
Numerical load plans accept one explicit `with_conversion_to::<T>()` or
`with_exact_conversion_to::<T>()` request. This also supports foreign pointer-width
sources through an explicit portable integer conversion. Conversion and exactness
checks occur at numerical initialization. Exact conversion preserves the
mathematical value; unchanged-dtype encoding retains the original native bits.
Paths are owned by the prepared operation. `serialization::reader` and `writer`
accept owned or borrowed `Read + Send` / `Write + Send` streams, respectively.
`SerializationSource::with_maximum_bytes` caps complete encoded input bytes.

Canonical files start with `STGMATH4`, an internal little-endian 64-bit header
byte count, a compact UTF-8 JSON metadata header and the numerical payloads in
header order. Serde JSON is the existing pinned internal metadata implementation;
payloads remain native binary bytes. The header records schema version, object
role, structural metadata and each payload's dtype, axes, bounds, support and byte
count. Unknown fields, unsupported roles, mismatched payload counts, truncation,
trailing bytes and requested byte-limit violations return contextual errors.
There are no alternative writer formats to select.

Supported role adapters cover Scalar, Tensor, Vector, Matrix, Field, LinearMap,
Basis, Factorization, NeighborGraph, SpatialIndex, CartesianLattice,
CoordinateSpace and StateCheckpoint. Fields retain full
lattice metadata; maps retain both coordinate spaces even when local coefficient
axis names differ. Bases save generating vectors and revalidate independence at
initialization. Factorizations save the original operator, mathematical algorithm
and iteration limit; their numerical factors are rebuilt on initialization.
Neighbor graphs retain the complete node index set, supplied edge orientation
and order, and exact weight source, including storage and Integer lifetime bounds.
Spatial indices save four authoritative inputs in order: positions, lower bounds,
upper bounds and cell width. One coherent observation captures these sources;
their optional local axis names remain distinct. Graph adjacency and nonperiodic
cell membership are rebuilt under compute admission when the loaded definition
initializes. A spatial load conversion selects one Real precision for all four
inputs. Structural errors fail while reading or preparing; invalid numerical
weights/geometry and inexact conversions fail during initialization, releasing
partial owners. Loading never adds periodicity or a distance filter.
Structural descriptors carry no numerical payload. Checkpoints
retain the program revision, completed transition count and canonical owners;
the existing prepared program supplies equations and alias reconstruction.

File destinations use a private same-directory temporary, preserve existing
regular-file permissions and replace the destination after a complete flushed
write. Failed publication removes the temporary and preserves the old destination.
New files use private permissions on Unix. Stream writes retain their standard
partial-write behavior on failure. Numerical source owners remain unchanged.

`ModelInputSchema` also supplies stable whole-model input files. A captured
`ModelInputBatch` stores semantic field keys, role/structural descriptors and
canonical numerical sources under a schema revision. `prepare_model_inputs_from`
loads it through the ordinary model `materialize` call. Field association
uses semantic keys, never allocation addresses or matching shapes. Generic Serde
adapters remain available for application containers; executable closures and
native advancing stream state are outside the canonical numerical snapshot.
