# Native scalar measurements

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
