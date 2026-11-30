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

Phases 4–5 remain pending. No performance or stress qualification is claimed.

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
