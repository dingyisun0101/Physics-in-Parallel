# CPU primitive optimization

The subsequent [cache diagnostic](CPU-CACHE-DIAGNOSTIC.md) qualifies the
one-million-element f64 addition result below: isolated staged/native execution
is comparable, while alternating independent buffer sets produces a substantial
penalty. The historical measurements below remain unchanged. A larger isolated
f64 working set still trails native.

This round implements CPU launch selection, explicit SIMD stencil/pointwise
kernels, and an ordered pointwise fusion example in the external primitive-author
consumer. The generic compute crate, its public API and existing PiP numerical
source are unchanged. No downstream update, new dependency, native fallback,
worker pool, mathematical DSL or GPU implementation is introduced.

This ownership is deliberate: the primitive author knows the operation, shape,
precision, boundaries, aliasing and whether repeated tuning trials are legal.
Compute continues to own deferred initialization, resource admission lifetime,
checked buffer ownership/completion and independent observations. A future math
crate can adopt this lowering pattern without putting numerical policy in compute.

## Implemented path

- A prepared primitive shares an immutable `PreparedKernel` recipe across
  independent instances. Preparation performs no numerical trials. First
  execution warms legal variants, measures ordinary caller-thread launch plus
  checked completion, and retains one choice in a plan-local `OnceLock`.
- Candidates use powers-of-two active units bounded by the accepted capacity and
  useful tile count, and 1/2/4/8 SIMD lanes. Five rotating batches of eight calls
  rank candidates by their median. All original samples are retained. The result
  is a measured choice, not a guarantee of the fastest future call.
- The recipe caches configuration and timings only. It retains no client,
  handle, buffer, external admission token or numerical state. Raw and staged
  benchmark controls share the immutable choice and own separate buffers.
- Pointwise vector arithmetic and periodic stencil lane shifts use full-vector
  extents. Scalar tails handle all remaining elements, including lengths below
  a vector width. No padding or out-of-bounds masked read is required.
- `((a + b) + b) + b` is lowered either into one fused kernel/memory pass or three
  separate kernels under one checked transition. Both preserve the addition
  order. The equal-size scratch allocation remains in both benchmark controls
  so the comparison isolates execution rather than changing storage budgets.

The [fixture contract](../../../tests/staged-consumer/src/performance/docs/contract.md)
defines the exact arithmetic, periodic boundaries, source values and all timing
boundaries. This is not an in-place or stochastic tuner: candidates overwrite
declared outputs while reading immutable inputs. Such updates would need separate
owner-allocated reference/scratch state before this pattern could be used safely.

## Why the selector measures host latency

CubeCL's existing native `LocalTuner` was evaluated first. Its profiling path runs
through the device thread; ordinary checked CPU dispatch also pays caller-thread
scheduling and completion costs. Two saved diagnostic runs selected configurations
that were much slower through the normal CPU call path. Preserving the scoped
stream throughout profiling fixed a stream-context mismatch but did not make those
rankings reliable for this objective.

The final plan-local selector reuses standard-library timing helpers in the
measurement consumer. It measures exactly the launch/completion path being
optimized, introduces no tuning dependency or global selection cache, and leaves
CubeCL responsible for execution and its existing CPU pool. This result concerns
the tested CPU objective; it is not a rejection of device timing for GPU kernels.

## Verification and saved comparison

The saved pre-optimization reference is commit `d048405`, particularly the
eight-unit report in `performance-2026-11-30/final-units-8.json.gz`. Those files
remain unchanged; comparisons read them directly instead of rerunning the old
implementation. New runs retain all medians, ranges, individual samples,
calibration trials, selected configurations, source hashes, binary identity,
compiler/profile/hardware/resource details and first-dispatch cost.

Correctness covers both precisions, unit counts 1/4, SIMD widths 1/2/4/8, empty
and tiny lengths, odd/vector/tile tails, periodic edges and repeated execution.
The direct variant matrix performs 1,632 exact output comparisons. Additional
rounding checks at 2^24/2^53 verify that fusion preserves ordered IEEE additions
in vector bodies and scalar tails. Independent prepared instances, snapshots,
fixed selections and complete release of charged payload are checked separately.

No stress/endurance test, CUDA qualification, publication or main-branch merge is
part of this round. Tiny-call latency, calibration variability and any remaining
native-reference regressions must remain explicit in the measured outcome.

## Measured outcome

Two fresh-process runs completed the final 30-case matrix, each with 180 exact output checks. The table shows ranges of the two staged median batch means, in microseconds, at 1,048,576 elements. These are retained observations on the recorded i9-13900KF host with 32 visible CPUs, not confidence bounds or portable guarantees. Native references execute separately with the same visible capacity.

| Operation | Precision | Saved eight-unit baseline | Optimized staged | Current native |
| --- | --- | ---: | ---: | ---: |
| Add | f32 | 28.18 | 30.39–30.50 | 39.55–41.83 |
| Add | f64 | 113.70 | 111.54–117.98 | 76.40–79.98 |
| Sum | f32 | 63.35 | 62.70–65.64 | 404.10–404.39 |
| Sum | f64 | 63.69 | 63.13–64.26 | 404.52–404.52 |
| Stencil | f32 | 95.87 | 24.07–30.42 | 47.32–48.01 |
| Stencil | f64 | 124.22 | 51.17–51.85 | 82.03–92.13 |
| Chain | f32 | — | 29.17–29.41 | 142.08–217.42 |
| Chain | f64 | — | 113.38–114.39 | 253.92–254.24 |
| SeparateChain | f32 | — | 251.99–261.86 | 142.60–152.97 |
| SeparateChain | f64 | — | 613.62–752.20 | 242.88–252.46 |

The f32 stencil improved about 3.2–4.0× against the saved best eight-unit reference; f64 improved about 2.4×. Both beat the contemporaneous native stencil reference on this fixture. The large f32 fused chain was about 8.6–8.9× faster than its separate-kernel control; f64 fusion was about 5.4–6.6× faster. These gains combine reduced memory traffic, SIMD lowering and dispatch; they must not be attributed solely to compute abstraction overhead. The native reduction remains serial logical order, while CubeCL uses block partials and a final resident reduction.

Performance acceptance remains incomplete. Large f64 addition still takes roughly 112–118 µs versus native 76–80 µs. f32 addition is about 30 µs versus the saved 28 µs reference, so this round does not establish equality with that previous best sample. Small calls retain roughly microsecond-scale wrapper cost and a larger backend launch floor. Calibration may choose different configurations under scheduling noise; both selections and every candidate sample are saved. No universal no-slowdown or zero-cost per-call claim is made.

First dispatch, including JIT, all candidate compilation warmups and calibration, reached about 1.8 seconds. The steady-state gains do not erase that startup cost. It is paid once per reusable prepared primitive plan and shared across its independent instances; it is not a new default policy in the generic compute crate. Short-lived or one-shot mathematical work needs a separately justified lowering policy before a future math API adopts such calibration.

The final backend processes peaked around 327–328 MiB RSS and ended around 290 MiB, including raw/staged buffers, compiled variants, workers, reporting state and caches. Charged staged payload returned to zero after every case. No hard process-memory bound follows from payload accounting.

The [optimization evidence manifest](optimization-2026-11-30/manifest.json) retains both final reports, all calibration/benchmark samples, source/executable provenance, the numerical comparison, verification logs and the two rejected CubeCL-tuner pilots. Historical performance and numerical assets remain unchanged.
