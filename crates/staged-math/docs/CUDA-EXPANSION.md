# CUDA expansion contract and execution record

The user authorized the complete expansion on 4 December 2026, including
implementation, integrated correctness and performance qualification. Work stays
on the existing test branches; scoped commits and pushes are authorized. Heavy
jobs remain serial under verified 30% CPU, host-memory and GPU limits.

## Scope

Extend the existing mathematical API through general primitive lowering,
resident elementwise chains and layouts, reductions/metrics, products and batched
linear algebra, reusable solves/factors, Fourier transforms, sparse actions and
graph reductions. Compute owns admission, buffers, coherence, streams and vendor
interop. Math owns operation definitions, typed kernels and numerical contracts.
Existing CPU paths, independent layers, one representation binding per owner,
canonical persistence, explicit result destinations and failure preservation stay
in force. No silent conversion or backend-specific mathematical grammar is added.

Ordered summation retains its existing logical fold. GPU parallelism may distribute
independent outputs without changing that fold. Qualified matrix/norm/transform
algorithms retain their documented finite-precision contracts and scientifically
appropriate tolerances. Unsupported device formats retain their exact bound type
through CPU placement. CPU fallback is never reported as a GPU kernel pass.

## Required evidence

Each family needs actual-device oracles, invalid/empty/strided/alias and numerical
edge cases, resource and transfer receipts, CPU regressions, and matched complete
costs. Final qualification covers the full current CPU suite, public API/docs,
Workflow integration and the 36 immutable downstream comparisons. All 19 frozen
assets remain immutable; historical producers are never rebuilt. Placement must
account for crossings, residency, reuse, launch/compilation and observation.

## Progress

Started from synchronized PiP commit `fcb0a638164fee07c1c5dcac34ef19bbd4c291ce`.
The following source-stable, partitioned actual-device development gates passed:

- `device-foundation/20261205T014130141276Z`: scoped vendor interop passed; the
  subsequent primitive build failed and its original log remains retained.
- `device-foundation/20261205T014504927105Z`: real elementary arithmetic passed,
  including signed zero, subnormal values, rounding and checked failures.
- `tensor-products/20261205T015422355973Z`: real tensor contractions, axis sums,
  traces, broadcasts and native-precision cuBLAS matrix products passed.
- `domains-fourier/20261205T020330259028Z`: all native 8/16/32/64-bit integer
  widths, pointer-sized integers, Booleans, both complex precisions, and batched
  real Fourier transforms passed. Device payload assertions exclude CPU fallback.

Resource receipts, source archives and raw logs accompany those reports under
`qualification/cuda-expansion`. Numerical paths subsequently changed are subject
to requalification; these are development gates, not final expansion approval.

Further source-stable development gates:

- `resident-metrics-sparse/20261205T021600370468Z`: ten device tests passed,
  including scaled norms, compressed actions and coherent native-owner writes.
- `graph-solves/20261205T023416369727Z`: twelve device tests passed, adding
  reusable native Cholesky/triangular solutions and graph reductions.
- The retained `complex-failure` and `fusion-state` attempts each failed one
  assertion that expected the word "limit" instead of "budget exceeded". The
  intended allocation rejection occurred. Original failed receipts are retained.
- `family-qualification/20261205T032326253802Z`: all 23 selected tests passed,
  including five measurement fixtures. Thirty representation/operation profiles
  produced 180 records: three rounds, nine alternating CPU/GPU samples each,
  with and without complete observation. These are forced provider comparisons,
  not automatic mixed-mode results. GPU payload/dispatch assertions exclude CPU
  fallback as a numerical device pass.

The implementation now includes all planned families and exclusive real chain
fusion. The subsequent review improves full-span native snapshot decoding,
physical/sparse transfer estimates, first-use cost accounting, per-operation
eligibility reports and actual backend callback telemetry. Empty reusable solve
results honor explicit sparse destination storage. The complete final CPU, device, integration, documentation and three-round
CPU/mixed performance gates now pass on the same runtime. The audited current
[readiness](READINESS.md) and [performance](PERFORMANCE.md) reports supersede
these development checkpoints; original failed attempts remain retained.

Pinned optional NVIDIA runtimes were installed only under ignored
`target/cuda-libraries` for qualification. No system installation or Python
user environment was changed. Obsolete debug builds were pruned, reclaiming
7.4 GiB; release evidence and all frozen assets were preserved.

The final campaign passed 426 CPU tests, 73 device-suite tests, 88 doctests,
36 exact downstream comparisons and the two-precision Workflow integration.
Each of three CPU/mixed rounds passed all 1,122/1,130 fixed-budget cases. All
19 frozen assets are unchanged. Source archives and completed CPU/MPS receipts
are linked by the final aggregate. Periodic cleanup removed completed debug
executables and obsolete incremental state while preserving numerical evidence.
