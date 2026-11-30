# CPU performance qualification

The `staged-consumer` performance feature is an external measurement application.
Its optional PiP/Rayon dependencies are native references; neither becomes an
upstream dependency or fallback of staged-compute. Execution remains CubeCL CPU.

The [fixture contract](../../../tests/staged-consumer/src/performance/docs/contract.md)
defines inputs, operation order, boundary conditions, storage, launch geometry,
timing boundaries and exact checks. It covers f32/f64 addition, reduction and a
periodic one-dimensional stencil at 256, 65,536 and 1,048,576 input elements.
Raw-versus-staged uses identical kernels and synchronous buffer-aware completion.
Native comparisons use existing public PiP numerical implementations unchanged.

Build and run explicitly from the repository root:

```sh
CARGO_HOME="$PWD/target/staged-cargo-home" \
CARGO_TARGET_DIR="$PWD/target/staged-build" \
cargo +1.97.0 build --offline --release -p staged-consumer \
  --features performance --bin staged-performance -j 2
python3 tests/staged-consumer/performance.py --run \
  --output target/staged-performance/run-01
```

The runner executes backend and native measurements in separate fresh processes;
the backend process never creates a Rayon pool. The runner refuses an existing
output directory and retains all samples, failures,
source hashes, executable identity and before/after hardware/load/resource data.
It does not rebuild old baselines or change CPU affinity/governor/runtime-global
tuning. Optional `--units N` bounds only the fixture's primitive launch width
within the unchanged whole-process CPU grant. This permits a bounded launch sweep
without claiming that CubeCL's global pool has been resized.
`python3 tests/migration/frozen.py --verify-only` independently checks saved
historical numerical assets without rerunning the old implementations.

The workspace release profile is opt-level 3, fat LTO, one codegen unit, without
fast math or an explicit Rust target-cpu override. CubeCL 0.11.4's LLVM JIT detects
the host CPU/features through `TargetMachine::native`; it uses its own compiler
pipeline. The compiler pipelines therefore differ for native-versus-CubeCL.
Only raw-versus-staged controls that difference completely. First dispatch is
reported separately from warmed execution, with dispatch order recorded; the two
adapters share a process JIT cache and do not provide independent cold-JIT samples.

This bounded benchmark is performance qualification, not stress or endurance
testing. Timings are observations on the recorded host, not portable latency
guarantees or a chosen percentage acceptance threshold. Logical payload bytes
exclude upstream allocation alignment/caches and process memory.

## Recorded outcome — 2026-11-30

All measurements completed on the i9-13900KF host with the same 32 visible logical CPUs. The launch sweep used limits of 1, 4, 8, 16 and 32 active units within that unchanged grant. Eight units gave the best overall large-case results in this sweep; this is a host/workload observation, not a library default. CubeCL still owned its process-wide pool.

Performance acceptance remains open. The staged layer adds a measurable call cost, and these blocked kernels do not uniformly match the existing native implementations. No zero-cost or universal no-slowdown claim follows from the functional acceptance.

At 1,048,576 input elements, the eight-unit run recorded these median batch means, in microseconds:

| Operation | Precision | Raw CubeCL | Staged | Native PiP | Staged/native |
| --- | --- | ---: | ---: | ---: | ---: |
| Add | f32 | 27.53 | 28.18 | 38.11 | 0.74× |
| Sum | f32 | 61.95 | 63.35 | 404.14 | 0.16× |
| Stencil | f32 | 100.31 | 95.87 | 48.70 | 1.97× |
| Add | f64 | 95.60 | 113.70 | 76.78 | 1.48× |
| Sum | f64 | 62.19 | 63.69 | 404.31 | 0.16× |
| Stencil | f64 | 108.82 | 124.22 | 82.94 | 1.50× |

The reduction comparison includes a parallel two-pass CubeCL algorithm and PiP’s serial logical-order Tensor::sum; it does not isolate abstraction cost. All outputs in these bounded dyadic fixtures matched exactly. Stencil and addition retain immutable inputs and reusable outputs. These are test-owned kernels, not a claim about CubeCL’s optimized throughput ceiling or downstream scientific workloads.

At 256 elements, staged-minus-raw median differences were 0.57–1.09 µs across the six cases. The same shared kernels establish identical element arithmetic; checked ownership, metadata, dispatch and completion still cost time per call. Larger-case differences include substantial scheduling/cache variability and must not be interpreted as a precise fixed wrapper surcharge. Negative differences do not establish a staged speedup. Every original sample and min/max is retained.

Using all 32 active units caused large regressions in several cases. The following table retains the complete large-case sweep rather than selecting favorable measurements; entries are staged median microseconds:

| Unit limit | f32 add | f32 sum | f32 stencil | f64 add | f64 sum | f64 stencil |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 224.09 | 402.74 | 375.55 | 538.83 | 424.33 | 447.52 |
| 4 | 72.97 | 112.23 | 190.92 | 208.42 | 120.06 | 222.21 |
| 8 | 28.18 | 63.35 | 95.87 | 113.70 | 63.69 | 124.22 |
| 16 | 49.80 | 64.35 | 274.90 | 127.17 | 64.31 | 223.32 |
| 32 | 33.53 | 1979.34 | 1983.45 | 1854.86 | 2238.08 | 2539.71 |

The eight-unit run separately recorded graph preparation medians of 0.14–0.20 µs, initialization/upload medians of 6.50 µs–9.10 ms, and owned staged observation medians of 5.16 µs–1.17 ms across all cases. First dispatch reached 18.90 ms and includes compilation when needed; first-dispatch order and both measurements are saved. Compilation caches are shared, so these are not independent compiler-only cold-JIT samples. Packing and context construction are also saved separately.

The corrected backend process peaked at about 190.5 MiB RSS in the eight-unit run and ended at about 144.9 MiB; native-only process totals are recorded independently. Logical staged payload was checked against exact buffer sizes and returned to zero after every case. RSS includes both raw and staged instances, allocator caches, workers and JIT; it cannot be attributed to staged payload alone.

Two early diagnostic runs are retained with explicit superseded status. One interleaved native and backend worker pools. Both recreated the raw stream for every initialization, repeatedly creating allocator pools; the corrected harness reuses one stable raw stream, matching the staged context. Neither diagnostic is used for acceptance.

The next performance work is kernel-aware CPU launch selection and SIMD/stencil lowering, plus fusion or batching of small operations. Keep that tuning with primitive authors; do not hard-code this host’s eight-unit result into the generic compute resource contract. A backend launch per tiny mathematical operation would fragment both latency and the intended deferred API. Further work needs to demonstrate improvement against these retained results before claiming native-speed execution.

All 28 core/public CPU/Workflow/documentation checks and strict Clippy passed with both optional consumer features enabled. The sandbox initially denied local engine startup with EPERM; the identical selection passed outside it. All 19 frozen numerical assets verified without running or regenerating the historical implementations. PiP numerical source and staged-compute library source are unchanged in this round.

The [evidence manifest](performance-2026-11-30/manifest.json) hashes every compressed report and verification log. Each final report contains all raw timing samples, source-file hashes, executable identity, profile/compiler details, before/after hardware/load/resource metadata and exact-check totals. Future comparisons can read these files directly; historical baselines remain immutable.

## CPU optimization follow-up

[CPU-OPTIMIZATION.md](CPU-OPTIMIZATION.md) records the subsequent SIMD, launch
selection and ordered fusion implementation, comparisons against these retained
measurements, full calibration evidence and remaining startup/native-speed limits.
The original measurements and evidence assets above remain unchanged.
