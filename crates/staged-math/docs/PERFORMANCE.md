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
`20261201T042719866469Z`, after joint per-object binding was added to the shared
resolver. Earlier source archives and reports remain available.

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
| i8 | 0.985 | 0.862 |
| u32 | 1.021 | 0.772 |
| f32 | 0.995 | 0.771 |
| f64 | 0.972 | 0.807 |
| Complex f32 | 0.866 | 0.772 |
| Complex f64 | 0.873 | 0.622 |

Tiny launches have a real relative gap: a one-element single addition took
0.218–0.222 µs through staged initialization, about 5.41–5.92× the direct PiP
path. The fixed overhead is below the predeclared absolute allowance, but that
does not mean the relative slowdown disappeared. A one-element 64-addition
launch took 3.49–3.78 µs, about 1.90–2.14× PiP. Native scalar use avoids the
prepared execution lifecycle and has its own measurements above.

For the million-entry single f32 addition, construction took 1.153 ms,
preparation 2.906 µs, first initialization 2.879 ms and observation 0.182 ms.
Maximum measured process RSS across this corpus was 152,064 KiB. Charged native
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
`20261201T043507832271Z`. All 72 declared cases ran through four variants: PiP,
Tensor, Vector and Matrix, with nine rotating paired trials per variant. Values
and arithmetic order match exactly before timing. The staged variants share the
same immutable typed input and each launch has the same three-array charged
payload limit. A matrix has one row and `length` columns in this timing corpus;
asymmetric multirow/strided layouts have separate correctness tests.

All cases pass the existing PiP budget of 1.20× plus 2 µs per launch. Vector and
Matrix also pass a predeclared wrapper budget of 1.10× Tensor plus 100 ns per
launch. Source hashes remained unchanged during measurement. No budgets were
adjusted after measurement; the archived source includes the original case ledger.

The earlier run `20261201T043228237978Z` is retained with its wrapper-budget
failure for f32, 4,096 entries and one addition. Its roughly 10 µs trials show a
frequency/timing transition and an outlier: Matrix/Tensor median time was 1.334×.
The new measurement protocol calibrates a common repetition count until every
variant takes at least 5 ms, then retains nine rotating trials. It changes sample
duration, not mathematical work or comparison budgets. The rerun measures that
case at 1.007× Matrix/Tensor. This resolves the observed measurement instability;
it does not prove that all future timing variation is absent.

Across million-entry cases, median Vector/Tensor ratios range from 0.973 to
1.019; Matrix/Tensor from 0.974 to 1.018. Across the full corpus the respective
ranges are 0.973–1.039 and 0.974–1.042. These are measured ratios, not a claim of
exactly zero elapsed-time overhead or statistical significance. The wrappers are
transparent one-field owners; they add no storage fields, payload copies or
numerical loops. Consumer checks cover that layout and unchanged allocation when
moving a ready wrapper into the general Tensor interface.

For million-entry cases, median wrapper/Tensor ratios were:

| Representation | Vector: one addition | Matrix: one addition | Vector: 64 additions | Matrix: 64 additions |
| --- | ---: | ---: | ---: | ---: |
| i8 | 0.998 | 0.995 | 1.002 | 1.000 |
| u32 | 1.019 | 0.992 | 0.998 | 1.000 |
| f32 | 0.973 | 0.977 | 0.998 | 0.999 |
| f64 | 0.976 | 1.018 | 0.998 | 1.000 |
| Complex f32 | 1.005 | 0.992 | 1.009 | 1.007 |
| Complex f64 | 1.014 | 1.013 | 1.001 | 1.002 |

The existing tiny-launch gap remains: one-element single-addition Vector and
Matrix launches take 0.227–0.238 µs, about 5.75–6.45× PiP. This stays visible even
though absolute allowances pass. Maximum process RSS was 152,236 KiB.

This qualifies contiguous prepared addition initialization through these wrappers,
not matrix products, retained mutation, GPU or downstream models. Reproduce with
`python3 tests/staged-math-consumer/container_performance.py`; each run preserves
its own reports, raw samples, source archive and failures.

## Joint object initialization

The [joint-object run index](qualification/objects-cpu/latest.json) identifies run
`20261201T042532062643Z`. Its 24 declared cases cover real f32/f64 tensors,
four lengths and three addition-chain lengths. Each case also initializes an
independent Integer scalar, selected as u8 from its lifetime bounds, and a Boolean
scalar. All three variants produce exactly equal values before timing: allocating
PiP with native scalar fields, three separately prepared staged owners, and one
ObjectCollection. Each staged variant has the same charged budget of three real
arrays plus two scalar bytes. Construction, preparation, first launch and
observation are measured separately from warm initialization.

All cases pass the predeclared PiP triage budget of 1.20× plus 2 µs per launch
and the joint/separate budget of 1.10× plus 100 ns per launch. Nine rotating paired
trials are retained for each variant; measured source hashes remained unchanged.
Across this corpus, joint/separate median time ratios range from 0.787 to 1.019.

Representative million-entry ratios are:

| Representation | Joint / separate: one addition | Joint / PiP: one addition | Joint / separate: 64 additions | Joint / PiP: 64 additions |
| --- | ---: | ---: | ---: | ---: |
| f32 | 1.000 | 0.972 | 1.001 | 0.742 |
| f64 | 0.971 | 1.014 | 1.002 | 0.807 |

The tiny-launch gap remains material: a one-element single-addition collection
takes 0.449 µs, about 10.96–10.98× PiP's 0.041 µs, while taking 0.787–0.801×
the time of three separately prepared staged owners. Passing the absolute budget
does not establish PiP parity. Maximum process RSS was 94,960 KiB.

This corpus qualifies CPU joint initialization of independent equality components.
It does not measure retained writes, heterogeneous GPU placement, general
conversion relationships or downstream models. Reproduce it with
`python3 tests/staged-math-consumer/object_collection_performance.py`; reports,
samples, source archives and failures are retained per invocation.
