# CPU Fourier backend selection

Historical dependency-approval proposal. RustFFT is now implemented; current
operation-first usage is in the [tutorial](../crates/staged-math/docs/TUTORIAL.md#15-explicit-fourier-transforms).
The sketches below preserve the original approval record.

Approved by the user on 2026-12-02: pinned RustFFT 6.4.1, optional internal CPU
backend, with RealFFT packing adapted as MIT-licensed source.

The remaining DSES ring-statistics comparison needs real forward/inverse FFTs.
Its current lock already pins RustFFT 6.4.1 and RealFFT 3.5.1. Staged-math currently
has no transform dependency. Rebuilding a historical producer is unnecessary.

The proposed upstream is optional pinned `rustfft = 6.4.1`, selected only by the
transform feature. It adds no worker pool or vendor deployment. SIMD selection
stays internal. The much smaller RealFFT real/complex packing algorithm may be
adapted from its MIT-licensed 3.5.1 source, retaining copyright, license and exact
provenance, rather than adding that wrapper as an upstream. This follows the
large-upstream/source-reference distinction requested by the user.

Public mathematical operations use the existing explicit result writer:

```text
(&signal).write_result_to(NewObject.codomain::<Complex>())
    .discrete_fourier_transform("sample", frequency_axis, normalization)

(&spectrum).write_result_to(NewObject.codomain::<Real>())
    .inverse_discrete_fourier_transform("frequency", sample_axis, normalization)
```

The source's component precision binds once; real/complex changes are explicit.
Axis labels describe samples/frequencies, with zero-frequency labels permitted.
Normalization is a named required choice. Finite values, cardinalities, Hermitian
endpoint constraints and overflow are checked before a result is published.
Borrowed operands remain unchanged. Supplied/consuming forms retain the established
ownership contract. Backend types and planner handles remain private.

A native CPU plan will additionally support already represented scratch buffers,
with explicit destructive-workspace grammar, so DSES can keep its existing
allocation-free transform schedule. Its precision is fixed at construction.

Qualification will compare small direct DFT references, real/complex round trips,
Parseval/scaling identities, odd/even and non-power-of-two lengths, invalid spectra,
precision conflicts and destination preservation. The DSES candidate must retain
its original FFT arithmetic/order and exact frozen results. Performance samples
will be bounded under the standing 20% CPU/RAM cap, one measured CPU, preserving
all raw samples and existing reference assets. No GPU execution is proposed.

This is the concrete dependency selection record, not a passed implementation or
an authorization to add other dependencies or change ecological/model rules.
