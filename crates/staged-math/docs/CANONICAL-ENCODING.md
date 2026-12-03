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

`encoded_values::<R>` and `EncodedRepresentation` are low-level native ABI tools
for already canonical element bytes. Ordinary object restoration obtains its
dtype from the envelope and does not require a type annotation. Explicit
`converted_*_definition` and `exactly_converted_*_definition` methods retain the
existing deliberate conversion contract.

This increment standardizes numerical envelopes and retained owner payloads.
The accepted deferred file/stream preparation methods and stable whole-model
input schemas are still being implemented; this document does not claim their
completion. Generic Serde adapters remain available for application containers.
