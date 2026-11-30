# CPU addition cache diagnostic

The previously observed 39–54% f64 addition gap at 1,048,576 elements does not
survive an isolated, equally warmed comparison. The earlier fixture alternates
independent raw/staged buffers while measuring native PiP in a separate process.
The controls below strongly support cache pressure from that arrangement as the
main explanation. Hardware cache-miss counters were unavailable, so this is an
experimentally supported explanation rather than a directly counted mechanism.

## Contract and controls

The test-owned diagnostic reuses existing raw/staged/native adapters and numerical
kernels. It changes no production API, mathematical operation, scalar binding,
dependency, resource grant, affinity or governor. All runs use release opt-level 3,
fat LTO and one codegen unit with Rust 1.97.0 on the recorded i9-13900KF host.
Native PiP retains its existing SIMD path. CubeCL receives a fixed eight-unit,
eight-lane launch, avoiding calibration/selection changes between controls.

Each mode/precision/length starts in a fresh process. Every instance executes and
passes an exact output check, then receives 16 completed warmups. Each process
retains 15 unfiltered batch means. Normal batches contain eight completed calls;
the longer-batch control contains 64. Paired modes alternate buffers by batch and
rotate the first implementation each round. Process order rotates across three
repetitions. Packing, preparation, allocation, JIT and snapshots are outside
execution timing. Initial/final exact checks and zero charged staged payload after
drop are mandatory. The [fixture contract](../../../tests/staged-consumer/src/performance/docs/contract.md)
records the numerical laws and adapter semantics.

## Results

The table gives ranges of process median batch means, in microseconds. The paired
native range includes both independently owned native instances in each process.
These ranges are retained observations, not confidence bounds.

| f64 addition, 1,048,576 elements | Isolated, batch 8 | Paired, batch 8 | Paired, batch 64 |
| --- | ---: | ---: | ---: |
| Raw CubeCL | 72.95–77.96 | 112.87–116.68 | 78.94–82.84 |
| Staged | 77.90–79.55 | 113.30–118.44 | 83.23–84.70 |
| Native PiP | 79.48–84.36 | 106.51–112.06 | 80.54–84.40 |

Paired raw/staged uses one object of each kind with independent arrays. Paired
native uses two native objects. Only the requested backend initializes in each
process. Longer batches amortize the effect of changing to another object's data;
the penalty decreases in both the CubeCL and native paired controls.

Addition accesses three full arrays per object. At this length, the two f32
objects access 24 MiB and the two f64 objects access 48 MiB. Recorded L3 capacity
is 36 MiB. One isolated f64 addition object accesses 24 MiB. These counts describe
the numerical arrays accessed by the kernel, excluding unused storage and other
process state; they are not a measurement of actual cache occupancy or traffic.

A byte-footprint control reinforces this explanation: f32 addition at 2,097,152
elements has the same array sizes as f64 addition at 1,048,576. Isolated staged
f32 takes 80.21–83.42 µs, while paired staged takes 116.33–120.01 µs. The effect
therefore also occurs for f32 when its arrays reach the same byte size.

For the one-million-element f64 stencil, the two CubeCL objects access 32 MiB of
numerical arrays. Isolated staged takes 47.81–50.12 µs and paired staged takes
50.48–52.58 µs. Its smaller footprint and limited paired penalty agree with the
prediction. Native stencil has its own model/geometry state and execution path;
array counts alone do not explain all native behavior.

## Remaining limits

This result qualifies the earlier one-million-element comparison; it does not
establish universally equal throughput. At 2,097,152 f64 elements, isolated
staged takes 356.39–361.35 µs versus native 268.59–278.25 µs: 28–35% more time
in matched repetitions. Raw CubeCL also trails native there. This larger working
set needs separate investigation of streaming memory access, scheduling and code
generation before assigning a cause or choosing another lowering policy.

Fresh-process scheduling/frequency variability is visible elsewhere in the size
sweep, particularly some f32 CubeCL controls. All samples are retained without
outlier removal. A fixed launch makes the cache controls comparable; it is not a
claim that eight units/eight lanes is optimal for every operation or length.

The ordinary `perf stat` probe failed because the host's perf policy restricts
counter access (`perf_event_paranoid=4`). No cache counts are reported and no
system permissions were changed. The evidence does not distinguish each level
of the memory hierarchy or isolate every residual source of latency.

## Reproduction and evidence

Build the same opt-in benchmark, then invoke the diagnostic with a new output
directory (existing evidence is never overwritten):

```sh
CARGO_HOME="$PWD/target/staged-cargo-home" CARGO_TARGET_DIR="$PWD/target/staged-build" \
  cargo +1.97.0 build --offline --release -p staged-consumer --features performance --bin staged-performance -j 2
python3 tests/staged-consumer/cache_diagnostic.py --run \
  --output target/new-cache-diagnostic \
  --lengths 65536 262144 524288 786432 1048576 1572864 2097152 \
  --precisions f32 f64 --modes native raw staged raw-staged native-pair \
  --repeats 3 --batch 8 --samples 15 --warmup 16 --warmup-ms 0 --units 8 --lanes 8
```

The explicit mode list and zero minimum-time warmup preserve this historical
protocol with the later diagnostic CLI. The parity follow-up adds native modes
and a default settling period; it does not replace the data reported here.

The [evidence manifest](cache-diagnostic-2026-11-30/manifest.json) indexes the
seven-size addition sweep, one-million-element stencil control, longer-batch
addition control and small/odd-length smoke checks. Archives retain parsed JSON
report/provenance values, unchanged log text, invocations, binary/source hashes,
machine envelopes and every timing sample. JSON whitespace is normalized during
packaging; archive hashes identify the packaged evidence. Original per-file
hashes were verified before packaging and are retained in provenance.
The [comparison](cache-diagnostic-2026-11-30/comparison.json) retains every process
median and unfiltered aggregate range. There are 285 successful fresh-process
cases and 798 exact initial/final comparisons, including 30 smoke cases. All 19
consumer tests and strict Clippy pass; all 19 frozen assets remain unchanged.

The historical alternating raw/staged fixture remains useful for comparing equal
CubeCL kernels under a shared measurement arrangement. Comparisons with a
separately measured native implementation must also use isolated controls.
