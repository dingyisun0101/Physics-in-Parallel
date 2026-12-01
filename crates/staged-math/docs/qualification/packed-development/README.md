# Compact storage development evidence

Timestamped folders retain every focused compile/test attempt and its enforced
resource record. Initial failures were development checks: a redundant trait
import; test calls corrected to the existing selection/retained APIs; a useless
Vec allocation flagged by Clippy; sparse-only sealed helpers generalized to the
tensor feature; CPU-only copy/inverse-layout guards; confusion between an alias
and an allocating permutation in a test; and explicit Index wrappers required
by the benchmark. All were corrected before the full CPU qualification.

The fixture-expansion launcher also selected an existing JSON cleanup record as
its supplemental output directory. It raised NotADirectoryError before retaining
the Clippy result or running CUDA-compiled tests. Its scope exit is 1; it supplies
no CUDA test evidence. The completed packed performance report in that scope is
retained independently. The supplemental runner was corrected to select an actual
qualification directory and rerun. The final round is linked from PROGRESS.md.

The original zero-only performance sample is retained. A reviewed ledger then
added a nonzero canonical source fixture before measurement; no old samples,
thresholds or frozen scientific assets were replaced. This separates a
fixture-dependent zero-copy gap from nonzero-copy performance.
