# Qualification

## Phase 1 — CPU vertical path

Implemented a real CubeCL CPU path, generic definition/input/operation contracts,
resolved policies, reusable preparation, independent initialized values, checked
completion and owned observations. The external consumer supplies its own numeric
policy and kernels; compute defines no scalar precision policy.

Basic checks: definition-only cargo check and strict Clippy for the compute and
consumer packages passed. External integration: three tests passed, including an
actual CubeCL kernel, deferred/reusable public initialization and an attributed
initialization failure with released storage. No GPU or performance test ran.

The first CPU LLVM build succeeded on Rust 1.97.0 with CubeCL 0.11.4. The execution
uses CubeCL's public Device facade. New workspace dependencies retain every
previous registry package version from the original PiP lockfile.

Commands use an isolated reusable Cargo home/target beneath target/ with four
build jobs and one integration-test thread. Detailed logs are under
`target/staged-qualification/phase1/`; the versioned report records their hashes.

No performance or stress qualification is claimed.

## Phase 2 — Composition and deferred inputs

Implemented typed zip composition, immutable input ownership and whole-graph
policy resolution. Hard requirements and explicit overrides resolve independently
of traversal order; unused policies and incompatible constraints fail before
materialization. Initializers are conservatively ordered effects, with no
structural CSE or implicit graph parallelism.

Four definition-only policy tests and eight external CPU integration tests passed.
The integrated cases include a shared diamond graph at lengths 0/1/7/17 in both
f32/f64, independent observations, distinct initializer identity, deferred decoding
and malformed input, pre-initialization binding/lowering rejection, and an actual
f32/f64 rounding difference for 2^24 + 1. Strict Clippy passed.

Representation policy and numeric kernels belong entirely to the consumer fixture.
No mathematical precision policy or tensor type was added to compute.

## Phase 3 — Retained execution

Implemented explicit Transition/PreparedTransition contracts and distinct stateful
definitions, prepared state and live instances. Stateless instances have no execute
method. Initialization and transition requirements resolve together once. Each
successful execute checks authoritative buffers before incrementing its completed
transition count; any partial failure poisons observation and retry of that instance.
There is no rollback claim or automatic retry.

Four core policy tests and fourteen external CPU tests passed; strict Clippy passed.
New cases cover both precisions, independent instances and prior snapshots, stable
resident storage across four updates, transition-imposed f64 binding, a failure
after a real queued write, illegal in-place rebinding, initializer panic cleanup
and explicit nested-scope rejection instead of same-thread deadlock.

Per-element arithmetic remains in CubeCL kernels. No performance measurements or
GPU execution occurred. StatefulDefinition/PreparedState/StatefulInstance make the
retained capability explicit; ordinary code infers these types from with_transition.


## Phase 4 — Resources and Scientific-Workflow

Implemented backend-neutral exclusive CPU admission in Workflow and an opaque
CPU token retained through the last backend owner. Backend-managed unit calls
bypass Rayon. Admission and reporting remain reserved if a resident object
outlives its task host. Study rejects partial process-CPU budgets before any
initialization. The application adapter is the only place that composes the two
crates; neither library imports the other's types.

Four core tests, sixteen public CPU consumer tests and four real engine/socket/
artifact integration tests passed. The engine runs two independent tasks in each
precision, records independent host snapshots at iterations 0/2/4/5, reads them
through verified artifact APIs, rejects unsupported admission without output,
retains the last successful observation after failure without a success receipt,
and cancels after observed retained progress. Two additional resource cases cover
buffer budget exhaustion/recovery, foreign-context rejection and a buffer alias
retaining admission after its context drops. Ownership identity remains alive
through all surviving buffers.

The example adapter intentionally batches two arithmetic transitions per Workflow
observation boundary. It does not implement future math-owned GPU serialization.
Memory accounting counts live payload bytes, excluding upstream alignment,
allocator caches, host snapshots and compiler/process memory. Provider regression
uses a local Drive API emulator, not a live account. Performance/stress/GPU tests
remain outside this round.


## Phase 5 — Independent CPU acceptance

All five CPU phases passed. The final pinned external consumer passed 28 core,
public CPU, engine and documentation checks, with f32 automatic admission and
f64 isolated admission. Partial isolated requests are rejected before launch.
The direct package has zero default dependencies; its CPU graph excludes Rayon,
CUDA/HIP/WGPU, Workflow and PiP. Client/protocol/dashboard Workflow selections
also exclude the numerical/execution stack. Optional GPU entries in Cargo.lock
are dependency-resolution facts, not compiled GPU runtimes.

Cargo packaged and verified staged-compute independently. A separate consumer
compiled the unpacked archive with cpu enabled and ran both representations,
independent instances, four retained transitions, independent observations and
buffer release. Its Rust source, original manifest and license matched the
workspace source exactly. No sibling checkout is required by the pinned consumer.

All 156 existing PiP tests including documentation passed; all 19 frozen baseline
assets verified without rebuilding or executing old implementations. Existing
PiP numerical source and every prior registry dependency version remain intact.
Workflow acceptance passed 184 workspace tests including documentation, two
additional captured NumPy cases, 49 Python tests, 16 socket/campaign tests, four
TLS storage-emulator cases and the captured nested-Python pipeline. Native Drive
was tested with a local API emulator. No live provider account was used.

Strict Clippy, formatting, Rustdoc, documentation links, the complete Workflow
feature matrix and package inventory passed. Reusable LLVM/CPU dependencies are
kept in one ignored cache; disposable environments, wheel output, test executables
and incremental build state are removed after acceptance. Versioned JSON reports
retain source identity and log hashes.

This qualifies computation machinery and test-owned arithmetic. Mathematical
objects, numeric-domain defaults, conversion semantics, physical models and their
optional checkpoint serialization remain with their future owning crates. No
CUDA, performance or stress qualification is claimed; buffer budgets count payload
bytes and do not establish a hard process-memory bound.

## Bounded CPU performance measurements

The separately approved Stage 3 run completed an 18-case arithmetic/precision/
shape matrix at five launch unit limits. All 540 exact output comparisons passed;
the complete 28-check integration/documentation selection and strict Clippy also
passed with both optional consumer features enabled. All 19 frozen numerical
assets verified without rerunning historical implementations. A sandbox-only
local engine startup denial was isolated and the identical selection passed
outside that restriction.

Raw CubeCL and staged execution share kernels and checked buffer completion;
native PiP references run in a separate process with the same CPU grant. Source
identity, original samples, lifecycle costs, memory totals, diagnostic failures
and verification logs are retained under the
[performance evidence manifest](performance-2026-11-30/manifest.json).
See [PERFORMANCE.md](PERFORMANCE.md) for
the methodology, full launch sweep and measured limits.

Performance acceptance remains open: reductions can benefit, but these kernels
regress on other workloads and small calls have measurable dispatch overhead.
The result does not establish universal native-speed execution or a zero-cost
per-call contract. No math implementation, CUDA execution, stress test or release
was added. Numerical library source and compute implementation are unchanged.

## CPU primitive optimization

The external consumer now supplies explicit SIMD interiors/scalar tails, measured
plan-local CPU launch selection, and equivalent fused/separate ordered-addition
chains. The generic compute API and implementation remain unchanged, with zero
default dependencies and no numerical/native fallback or extra worker pool.

Both final 30-case runs passed all 180 exact output checks. Three new integrated
kernel checks cover 1,632 variant output comparisons, precision-sensitive IEEE
rounding, periodic/tile/vector tails, independent instances and payload release.
The complete selection now contains 31 core/public CPU/Workflow/documentation
checks. Strict Clippy and frozen-asset verification also pass. Final verification
logs and source identities are retained with the
[optimization report](CPU-OPTIMIZATION.md).

Large stencils and ordered fusion improved materially. Native-speed acceptance
remains incomplete: large f64 addition, small-call latency, calibration variability
and first-dispatch cost remain explicit limits. The helper is a primitive-author
reference, not a new default numerical policy in compute or a public math API.
