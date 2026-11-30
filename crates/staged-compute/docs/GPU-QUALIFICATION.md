# CPU/mixed backend qualification — 2026-11-30

This implements the approved GPU foundation before staged-math. Ordinary programs
use our environment/context/observation APIs. Primitive implementations use the
existing expert backend adapter. Mathematical precision and physical algorithms
remain with their owners; no downstream physical model is migrated in this round.

## Implemented contract

- `ComputeEnvironment::inspect()` reports CPU capacity and CUDA availability,
  stable device identity, memory and capability facts without executing a model.
- `ExecutionContext::cpu()` preserves CPU execution; `mixed()` admits optional
  CUDA with explained CPU fallback. The builder accepts device/budget restrictions,
  caller-owned resources and `require_gpu()`. `verify()` exercises selected runtimes.
- Preparation chooses one connected CPU/GPU placement before filling values.
  Owner-supplied complete-cost estimates, required formats and budgets control
  selection. Unknown numerical work stays on CPU. No precision downcast occurs.
- Logical buffers retain coherent CPU/GPU replicas, valid byte regions, bounded
  read caches and resource ownership. Reads/edits transfer required regions;
  complete overwrites avoid copying old values. Submitted transfers own their
  staging snapshot. Returned observations are independent values.
- CPU-only observations remain compatible. Portable resident reductions can read
  back just their scalar result. Failed writes poison exported aliases; completion
  drains both runtimes before ownership is released.
- Workflow admits combined backend resources and records actual initialized device
  facts. It imports no staged or CubeCL types and creates no numerical worker pool.

See [the API and limitations](GPU.md) for the complete contract.

## Integrated verification

The final compute/consumer all-feature suite passed 64 checks, including real
f32/f64 CUDA transitions, exact ordered observations, deferred initialization,
independent launches, region overwrites, cached reads, immediate CPU edits after
upload submission, allocation lifetimes and failure poisoning. Hardware-required
cases ran explicitly rather than passing through CPU fallback. Definition-only
and CPU-only selections separately passed 9 and 12 checks.

Workflow passed 190 Rust checks; two existing tests remain ignored. All nine
feature selections and lightweight client/protocol/dashboard dependency checks
passed. Strict Clippy, rustdoc, formatting, documentation checks and package source
listings passed. Its installed Python companion passed 49 reader/converter checks,
all 16 engine/campaign/capture cases and four local HTTPS storage/fault cases. One
dashboard helper initially used the wrong shared-build path; its corrected-path
rerun passed and the original failure is retained. The nested global-prefix
pipeline completed six observations and verified processed readback after removing
its interpreter and workspace. HTTPS checks use an emulator, not a live provider.

The consumer pins Workflow commit
`c48994b7625b752d839c3f196e19d41a08d14e04`. All 173 tracked files in its Rust/helper
package trees and workspace manifests match the tested checkout byte for byte.
A final real GPU engine/socket/recording check also passed through that Git pin.
No local Workflow dependency override remains in the manifest or lockfile.

The public environment example verified both CPU and the actual CUDA device.
Separate child processes with no visible CUDA devices verified explained fallback
and required-GPU rejection without changing the parent's environment.

## CPU performance against stored PiP

The original qualified PiP timing archive is reused; the baseline is never rerun.
The established criterion is the larger of 10% and 100 ns added steady latency.
Each candidate comparison uses the median of three fresh-process median batch
means, matching the archived operation, precision, shape, affinity and controls.
These are bounded performance checks, not stress/endurance tests.

The CPU-only build passed all 384 comparisons: 1,152 candidate processes and 2,304
exact checks. The largest slowdown among baselines of at least 1 µs was 6.15%.
The CUDA-enabled CPU-mode build passed 383 of 384 comparisons with all 2,304
numerical checks passing. Its f64 addition at 2,097,152 elements initially took
317.48 µs against the stored 277.24 µs (14.52% slower). A bounded paired diagnostic
then alternated five fresh processes per build using the same controls. Its
medians were 290.44 µs for CPU-only and 289.05 µs for CUDA-enabled: 4.76% and 4.26%
above the stored baseline, respectively. CUDA-enabled was 0.48% faster in that pair.
The original miss and every follow-up sample remain retained. This finds no
reproducible CUDA feature penalty in that case; it does not erase the initial
target miss or establish a worst-case latency guarantee. No timing-driven code
or threshold change was made.

The matrix covers the existing add/chain/stencil/sum fixtures and qualified
size/thread/affinity controls; it is not a proof about arbitrary future algorithms.

## Measured GPU latency

Hardware: RTX 4090, compute capability 8.9, driver 580.178.04, CUDA driver API
13000; i9-13900KF with 32 process-visible logical CPUs. Rust 1.97.0 and CubeCL
0.11.4 are pinned. GPU memory inventory is a total-capacity fact, not free memory.

Completed resident add-one updates, median µs (host launch and checked completion
included; initialization and observation measured separately):

| Elements | f32 | f64 |
| ---: | ---: | ---: |
| 1 | 10.91 | 8.39 |
| 129 | 8.24 | 8.29 |
| 65,536 | 8.43 | 8.78 |
| 1,048,576 | 11.13 | 12.69 |

These eight fresh-process fixtures use synthetic cost inputs to force GPU
selection; those inputs are not measured cost models. First dispatch took roughly
4–8 ms with ambient compiler/driver caches. They are not forced cache-cold runs.
Each case passed three exact checks and released all charged payload; a scalar
observation downloaded only 4 or 8 bytes. The reference total preserves logical
order and is not a production parallel reduction. No GPU/PiP speedup is inferred.

## Evidence and remaining work

The [manifest](gpu-2026-11-30/manifest.json) records source hashes, raw measurement
and verification archives, pinned dependency correspondence and acceptance results.
All 19 frozen scientific baseline assets retain their hashes. Meaningful failed
attempts remain in the verification archive. [Cleanup](gpu-2026-11-30/cleanup.json)
records disposable artifact removal separately from retained evidence.

This first planner selects one connected group per definition and one GPU per
context. Secondary mirrors allocate the full logical buffer even when transfers
are smaller. Transfers currently wait for source readback before destination
submission; there is no speculative prefetch, double buffering, Unified Memory or
multi-GPU qualification. Memory budgets cover payload, not compiler/driver caches
or complete process usage. GPU admission is local to the active Workflow authority.

The next work is qualified mathematical operations and measured reusable cost
profiles, then real downstream model migration against the stored baselines.
Automatic calibration, general graph partitioning, universal performance parity,
crate publication and stress/endurance qualification are not claimed here.
