# Numerical operation contract

Every supported operation must satisfy its declared mathematical, representation,
index, ordering and numerical policy, or return an error explaining the failure.
An unchecked placeholder, a fabricated zero, silent cast, clamped integer or
unqualified backend fallback is not a supported implementation. A finite final
value alone does not establish that intermediate calculations were valid.

## What success means

Integer arithmetic is exact in the fixed representation. Every partial result
must fit, even if a later operation could bring it back into range. Floor division
rounds toward negative infinity. Euclidean division satisfies
`a = b*q + r`, with `0 <= r < |b|`. Zero divisors error. The unrepresentable
signed `MIN / -1` pair also errors for remainder; it never wraps.

Real operations use their bound f32/f64 precision and native rounding, including
gradual underflow and signed zero. Rounding methods retain the Real domain;
`nearest_integer` resolves ties to even. Complex component arithmetic uses the
same component precision and its documented component formula. This is a finite
precision numerical contract, not exact real arithmetic or a universal guarantee
about a scientific model's conditioning. No reassociation, wider accumulation or
different reduction order is silently substituted. The documented native dense
matrix product and matrix–vector provider uses nalgebra's blocked/vectorized
field algorithm, including its reduction order. These provider-backed products
are deterministic for a fixed implementation and representation; they do not
promise bit equality with a scalar left fold. Integer products, general tensor
contractions, and the summation operation retain their checked logical fold.
Sparse matrix products retain increasing contracted-index accumulation order.
Scientific comparisons across these matrix algorithms use method-appropriate
floating tolerances, without widening the representation. GPU numerical
providers preserve component precision and the declared logical fold. CUDA may
contract multiply/add instructions, changing their rounding without reordering
the fold. CPU/GPU product/formula comparisons use method-appropriate scientific
tolerances; bitwise equality is not promised across every backend formula.
Observable checked complex component products still report invalid intermediates.


Finite Real/Complex inputs and outputs are the default. Raw checked capability
methods validate inputs too. A private operand proof lets validated scalar
objects and prepared arrays avoid repeating input validation. The proof cannot
be constructed by consumers. Output checks are removed only when a conservative
range proof establishes safety; an inconclusive proof retains checked execution.

Native initialization already records validated value ranges. A complete-owner
range inside a conservative power-of-two bound may prove every native square
finite, so subsequent elementwise squares need no redundant finite scan. This
proof permits underflow to zero exactly as the ordinary scalar operation does;
it is separate from the stronger qualification used by accurate norms. CPU and
GPU writes invalidate it under the owner's data guard. Selected subsets may use
a still-valid universal owner proof; other values retain checked execution and
the same first-failure diagnostic. No values or floating operations are changed.

`Ieee754Propagation` explicitly permits documented IEEE exceptional input/output
propagation. It does not relax integer overflow, conversions, index compatibility
or algorithm safety. Finite complex division still refuses unsafe intermediate
calculations under this policy.

Explicit floating conversion can round or underflow; exact conversion rejects
changed values. This differs from initial literal binding: a nonzero exact literal
that would become zero chooses a viable precision or errors. A hard f32 request
is never silently changed to f64. Real-to-integer conversion requires integrality
and range; Complex-to-Real conversion requires zero imaginary component.

Exact decimal source tokens remain text until first binding and parse directly
into the selected representation. Cartesian Complex construction copies both
components directly, including signed zeros; every real component must agree
with the result's component width. Imaginary-unit definitions are unresolved
until preparation. Squared magnitude preserves the Integer/Real domain;
Complex magnitude requires an explicitly requested Real result. Proven integer
absolute-value and squared ranges participate in unbound width selection.

Summation starts at the additive identity and visits entries in declared logical
axis order, with the last axis varying fastest. Views retain original labels.
Empty sums return the additive identity in the bound representation. Integer
partial-sum bounds participate in first binding independently of final bounds.
Floating addition-only overflow cannot later return to finite; successful folds
need one final finite check, and failed folds replay to locate the first unsafe
partial sum. This optimization does not apply to arbitrary operations.

## Explicit current limitation: complex division

The current CPU/native implementation uses the component formula
`(a+bi)/(c+di) = ((ac+bd) + (bc-ad)i)/(c*c+d*d)`.
It checks intermediate overflow, and rejects nonzero product underflow into zero
or subnormal values because subsequent division could amplify the lost precision.
Such a request can error even when its mathematical quotient is representable.
This is deliberate until a scaled algorithm has its own qualification. In
particular, `1/(MAX+MAX*i)` must never silently return a false finite zero.
Ordinary rounding/cancellation within the stated component formula remains
finite precision arithmetic; applications requiring stronger accuracy must request
an appropriate representation/qualified algorithm rather than infer it from
finiteness. The qualified CUDA component kernel enforces the same overflow and amplified-underflow checks.

## Errors and ownership

Errors expose a machine-readable `ErrorKind` and an explanation. Deferred
numerical errors retain their original category through compute, together with
the lifecycle phase, object ordinal, operation, representation and failing
mathematical coordinates where applicable. Object ordinals identify preparation
report entries; they are not mathematical element indices. `Inexact` also covers
an algorithm intermediate that cannot meet its accuracy contract.

Native operation failures leave in-place and supplied destinations unchanged.
Failed consuming casts return the unchanged source. Failed initialization never
publishes a ready object and releases charged payload; retrying does not reuse a
partial result. Payload allocation/readback uses fallible allocation and compute
resource admission. This does not promise recovery from process termination or
an operating-system kill.

Joint preparation gathers every included alias requirement before selecting a
representation. Independent equality components select independently; connected
addition, view, broadcast and summation objects agree without implicit casts.
An initialized collection has fixed bindings. Lookup cannot impose a new
representation or different integer lifetime bounds. Failure in any component
releases all partially initialized components and returns no ready collection.
Diagnostics use the collection's global report ordinals, including when a
component executes through a separate typed controller. General primitive
kernels report local mathematical coordinates; the prepared graph attaches the
actual report object and operation on failure, including retained transitions.
A kernel must not invent object zero when it does not own report identity.
Immediate ready operations have no report ordinal and use operation/coordinate
context. General-graph additions, sums and lifetime-bound validation retain
original mathematical labels, not flattened ordinal-only diagnostics. Failure decoration preserves the compute source chain until the math error
boundary; the public math error retains the numerical category and complete
display context. It does not expose a typed backend error chain. Decoration adds
no formatting or entry validation on successful numerical paths.

CUDA arithmetic validates native sources and checks results before publishing a
ready object. Checked kernels observe a compact first-failure status. Ordered
sums and contractions retain their logical fold and partial-overflow rules;
independent outputs may execute concurrently. Native integer arithmetic retains
its selected width and checked failures. CUDA compiler contraction and qualified
BLAS, Cholesky, scaled metric and Fourier algorithms follow their documented
scientific tolerances rather than a universal CPU/GPU bitwise-equality promise.
Backend/coherence failure remains distinct from numerical failure. Unsupported
representation, storage and algorithm combinations retain their supported CPU
implementation in mixed mode. [GPU coverage](GPU.md) lists the exact combinations;
hardware admission alone does not establish that an operation ran on GPU.

Unsupported mathematical domain combinations fail to compile. Unsupported
representations, shapes, requirements and backend requests return explicit errors
at the earliest boundary with sufficient information. Empty inputs do not make an
unsupported domain or backend admissible. Currently unimplemented operations do
not acquire successful stub methods.

## Admission rule for new operations

Before advertising an operation, record its domain/codomain, representations,
layout/index rules, destinations/alias rules, numerical algorithm and accuracy,
partial-result requirements and actual backend support. Provide independent small
references and failure tests for each supported combination, including empty,
boundary, exceptional and adversarial cases. Qualify optimized and fallback
paths against the same contract. A failed correctness gate blocks cutover; a
performance result cannot waive it. Scientific tolerances must be justified by
the method and observable, never enlarged merely to accept a failure.

The [progress record](PROGRESS.md) and retained consumer reports describe tested
coverage. They are evidence for that coverage, not a proof over all possible
programs, scientific models, platforms or future operations.

## Sparse storage

Storage and numerical precision are separate immutable owner bindings. Explicit
aliases cannot demand conflicting storage; independent numerical operands may
use different formats. Sparse absence denotes canonical positive zero or false.
Signed real/complex zeros remain explicit. Implicit values participate in domain
and lifetime checks, including zero divisors and bounds excluding zero. Kernels
never silently choose dense storage by occupancy. Current sparse CPU fills stream
indexed entries; an explicit full host slice observation may materialize a dense
independent cache. Compressed encoding uses stored entries directly. Sparse
results and dense results use the same mathematical ordering and failure rules.
Dense factorization providers on sparse or compact sources require the explicit
`.with_dense_workspace()` choice. This reports and admits temporary dense working
arrays; it preserves the source owner's declared storage.

## Intrinsic real result destinations

Euclidean/Frobenius norms and squared norms, selected-axis norms and maximum
absolute magnitude infer Real with `NewObject`; no domain annotation is needed.
Entrywise Complex magnitude and squared magnitude request
`NewObject.codomain::<Real>()`. An existing Real destination supplies its mathematical codomain and fixed
precision. Real/Complex sources preserve their component width. Integer sources
introduce a new field representation and bind directly to the supplied Real
width, without a provisional f32 computation. The original owner is unchanged;
this does not permit arithmetic to cast an existing field operand. Native values,
scalar-only execution and containers follow the same rule. Matrix entry norms
are Frobenius norms, distinct from spectral/operator norms.

## Qualified norm algorithms

Euclidean/Frobenius norms of contiguous/canonical entries use balanced native
sums of squared components in blocks of at most 256 entries, with eight partial
sums per block and a logarithmic merge. Other sparse/view traversal retains its
logical positive-term order. The direct algorithm applies only when the final
sum is normal and finite and every nonzero component has a normal square.
The component-range proof prevents losing a large population of individually
underflowing contributions behind one normal term. Other inputs use the
scaled recurrence in bounded blocks with a logarithmic merge tree, so
intermediate range loss cannot force a false zero or infinity when a represented
norm remains available. Bounded blocks also prevent a long binary32 accumulation
from stalling at the mantissa count limit. Short contiguous axis vectors use a
qualified same-precision native positive sum; long ones use bounded sums. Squared norms return the
qualified squared sum directly. Whole-vector normalization divides by the qualified norm at ordinary scales,
using reciprocal multiplication only when a power-of-two proof establishes
identical rounding. Extreme scales retain component scaling. These are explicitly qualified algorithms in the bound precision; they
can round differently from one another. They do not change the ordered summation
operation or widen the representation. Numerical tests cover independent dyadic
answers, signed zeros, subnormal and near-overflow cases.

Triangular substitution and solve diagnostics may exploit a proved narrow
bandwidth. Such kernels skip only mathematical zeros, operate in the selected
component precision and retain the same residual or stationarity threshold.
They do not convert Dense/Sparse owners. Structural and Hermiticity proofs are
owner-local, excluded from persistence and invalidated by every committed write.
