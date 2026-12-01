# Mathematical CPU measurements

## Native scalar addition

The [latest run index](qualification/native-scalar/latest.json) identifies the
retained report containing every
declared case, raw paired samples, compiler, CPU/affinity and source hashes.
Each timestamped source archive preserves its measured revision; earlier reports
remain unchanged. The latest native run is `20261201T023039981997Z`. The independent-buffer pilot
is retained separately; the refined run makes all variants borrow identical
allocations to remove that source of cache/address bias.

All 192 declared cases ran: sixteen numerical representations, four lengths and
three explicit destination forms. All met the predeclared facade budget against
the direct kernel with the same checked numerical policy. That budget does not
accept the cost of the policy itself and does not establish parity with PiP.

Representative ratios for 1,048,576 entries and an existing destination are:

| Representation | staged / unchecked PiP | staged / direct checked kernel |
| --- | ---: | ---: |
| i8 | 3.859 | 1.000 |
| i128 | 1.035 | 1.017 |
| f32 | 1.405 | 1.002 |
| f64 | 1.076 | 0.991 |
| Complex f32 | 1.202 | 0.864 |
| Complex f64 | 1.131 | 0.997 |

Inputs are validated outside timing for both checked variants. The direct
checked reference checks only new results, matching validated ScalarValue
semantics; it does not repeat the raw public capability's input checks. Complex
kernels now inline through their private proof boundary.

This isolates checked scalar addition and destination grammar. It does not
measure tensor initialization, reductions, mutable views, GPU kernels or models.
Setup/validation occurs outside the preallocated core timing and is recorded
separately. Runtime maximum RSS was 84,208 KiB; build memory is not included.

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

Each invocation retains a separate timestamped run, including failures. Do not compare an unchecked
reference with a checked candidate and attribute the entire difference to the API.

## Prepared dense initialization

The [dense CPU run index](qualification/dense-cpu/latest.json) identifies a
separately retained 72-case run, with its own source archive and predeclared
case ledger. All cases completed within the declared 1.20× PiP plus 2 µs
per-launch triage budget. Source hashes remained unchanged during the run. The latest dense run is
`20261201T023150874570Z`, after shared scalar/container compilation, diagnostic
context and fallible payload allocation were added.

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
| i8 | 0.970 | 0.897 |
| u32 | 1.003 | 0.769 |
| f32 | 0.992 | 0.773 |
| f64 | 1.001 | 0.807 |
| Complex f32 | 0.886 | 0.770 |
| Complex f64 | 0.872 | 0.643 |

Tiny launches have a real relative gap: a one-element single addition took
0.214–0.244 µs through staged initialization, about 5.34–6.32× the direct PiP
path. The fixed overhead is below the predeclared absolute allowance, but that
does not mean the relative slowdown disappeared. A one-element 64-addition
launch took 3.51–3.80 µs, about 1.92–2.20× PiP. Native scalar use avoids the
prepared execution lifecycle and has its own measurements above.

For the million-entry single f32 addition, construction took 1.047 ms,
preparation 2.088 µs, first initialization 2.902 ms and observation 0.172 ms.
Maximum measured process RSS across this corpus was 151,968 KiB. Charged native
payload, immutable descriptors, host snapshots and allocator caches are distinct.

These measurements qualify this bounded contiguous initialization corpus. They
do not cover retained mutation, strided arithmetic, reductions, GPU or models.
Reproduce it with `python3 tests/staged-math-consumer/dense_performance.py`;
each invocation retains a separate timestamped run, including failures.

The complete measured case identities, samples and archived source hashes can be
verified without rerunning measurements:

```sh
python3 tests/staged-math-consumer/verify_evidence.py
```

## Ranked container comparison

The [container run index](qualification/container-cpu/latest.json) identifies run
`20261201T030129809577Z`. All 72 declared cases ran through four variants: PiP,
Tensor, Vector and Matrix, with nine rotating paired trials per variant. Values
and arithmetic order match exactly before timing. The staged variants share the
same immutable typed input and each launch has the same three-array charged
payload limit. A matrix has one row and `length` columns in this timing corpus;
asymmetric multirow/strided layouts have separate correctness tests.

All cases pass the existing PiP budget of 1.20× plus 2 µs per launch. Vector and
Matrix also pass a predeclared wrapper budget of 1.10× Tensor plus 100 ns per
launch. Source hashes remained unchanged during measurement. No budgets were
adjusted after measurement; the archived source includes the original case ledger.

Across million-entry cases, median Vector/Tensor ratios range from 0.974 to
1.031; Matrix/Tensor from 0.984 to 1.026. Across the full corpus the respective
ranges are 0.962–1.079 and 0.968–1.079. These are measured ratios, not a claim of
exactly zero elapsed-time overhead or statistical significance. The wrappers are
transparent one-field owners; they add no storage fields, payload copies or
numerical loops. Consumer checks cover that layout and unchanged allocation when
moving a ready wrapper into the general Tensor interface.

For million-entry cases, median wrapper/Tensor ratios were:

| Representation | Vector: one addition | Matrix: one addition | Vector: 64 additions | Matrix: 64 additions |
| --- | ---: | ---: | ---: | ---: |
| i8 | 0.983 | 0.999 | 0.999 | 0.997 |
| u32 | 1.007 | 0.998 | 0.997 | 1.001 |
| f32 | 0.986 | 0.988 | 1.004 | 1.005 |
| f64 | 1.031 | 1.026 | 0.999 | 0.999 |
| Complex f32 | 0.993 | 1.012 | 1.002 | 1.004 |
| Complex f64 | 1.021 | 1.005 | 1.000 | 1.001 |

The existing tiny-launch gap remains: one-element single-addition Vector and
Matrix launches take 0.223–0.238 µs, about 5.52–6.21× PiP. This stays visible even
though absolute allowances pass. Maximum process RSS was 151,372 KiB.

This qualifies contiguous prepared addition initialization through these wrappers,
not matrix products, retained mutation, GPU or downstream models. Reproduce with
`python3 tests/staged-math-consumer/container_performance.py`; each run preserves
its own reports, raw samples, source archive and failures.
