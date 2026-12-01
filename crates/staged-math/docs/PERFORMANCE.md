# Mathematical CPU measurements

## Native scalar addition

The [retained report](qualification/native-scalar/report.json) contains every
declared case, raw paired samples, compiler, CPU/affinity and source hashes.
Its source archive preserves the measured revision. The independent-buffer pilot
is retained separately; the refined run makes all variants borrow identical
allocations to remove that source of cache/address bias.

All 192 declared cases ran: sixteen numerical representations, four lengths and
three explicit destination forms. All met the predeclared facade budget against
the direct kernel with the same checked numerical policy. That budget does not
accept the cost of the policy itself and does not establish parity with PiP.

Representative ratios for 1,048,576 entries and an existing destination are:

| Representation | staged / unchecked PiP | staged / direct checked kernel |
| --- | ---: | ---: |
| i8 | 3.809 | 1.000 |
| i128 | 1.002 | 1.003 |
| f32 | 1.400 | 1.000 |
| f64 | 1.182 | 1.045 |
| Complex f32 | 5.878 | 1.000 |
| Complex f64 | 2.331 | 0.998 |

This isolates checked scalar addition and destination grammar. It does not
measure tensor initialization, reductions, mutable views, GPU kernels or models.
Setup/validation occurs outside the preallocated core timing and is recorded
separately. Runtime maximum RSS was 84,236 KiB; build memory is not included.

The meaningful remaining slowdowns are in checked paths. Native scalar operations
still check their result. Dense initialization now has an independently tested
range-proof path: immutable source ranges establish representable endpoint sums
before entering a native loop. An inconclusive proof falls back to checking actual
paired results. These initialization facts are not lifetime guarantees for later
mutations. Dense and retained execution require their own measured qualification;
the scalar measurements do not establish their performance.

Reproduce this bounded corpus with:

```sh
python3 tests/staged-math-consumer/performance.py
```

Preserve the prior run before replacing its evidence. Do not compare an unchecked
reference with a checked candidate and attribute the entire difference to the API.

## Prepared dense initialization

The [dense CPU run index](qualification/dense-cpu/latest.json) identifies a
separately retained 72-case run, with its own source archive and predeclared
case ledger. All cases completed within the declared 1.20× PiP plus 2 µs
per-launch triage budget. Source hashes remained unchanged during the run.

Both variants import the same exact fixture values, evaluate additions in the
same order, allocate results and drop all per-launch owners. Warm staged launches
reuse a prepared typed controller and cached validation of immutable input.
Construction, preparation, first initialization and observation are separate.
Each staged launch has a strict charged-payload budget of three arrays; consumed
intermediates are released at their statically compiled last use. Views still
retain their aliased source allocation.

For 1,048,576 entries, median staged/PiP initialization ratios were:

| Representation | One addition | 64 additions |
| --- | ---: | ---: |
| i8 | 0.995 | 0.859 |
| u32 | 1.000 | 0.772 |
| f32 | 0.978 | 0.774 |
| f64 | 1.017 | 0.813 |
| Complex f32 | 0.904 | 0.765 |
| Complex f64 | 0.864 | 0.646 |

Tiny launches have a real relative gap: a one-element single addition took
0.203–0.216 µs through staged initialization, about 5.05–5.64× the direct PiP
path. The fixed overhead is below the predeclared absolute allowance, but that
does not mean the relative slowdown disappeared. A one-element 64-addition
launch took 3.11–3.39 µs, about 1.73–1.94× PiP. Native scalar use avoids the
prepared execution lifecycle and has its own measurements above.

For the million-entry single f32 addition, construction took 1.147 ms,
preparation 2.120 µs, first initialization 2.863 ms and observation 0.174 ms.
Maximum measured process RSS across this corpus was 151,536 KiB. Charged native
payload, immutable descriptors, host snapshots and allocator caches are distinct.

These measurements qualify this bounded contiguous initialization corpus. They
do not cover retained mutation, strided arithmetic, reductions, GPU or models.
Reproduce it with `python3 tests/staged-math-consumer/dense_performance.py`;
each invocation retains a separate timestamped run, including failures.
