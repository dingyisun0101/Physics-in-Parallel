# Implemented mathematical coverage

This ledger lists current public operations, not the complete target API. All
rows follow the [numerical contract](NUMERICAL-CONTRACT.md). CUDA coverage is
limited to the explicitly listed real operations below; enabling a backend does
not imply support for other mathematical operations.

`Integer` below means all twelve primitive signed/unsigned native widths,
including i128/u128 and isize/usize. `Real` means f32/f64, and `Complex` means
paired f32/f64 components. Typed inputs retain their representation. First binding
of a connected component requires compatible representations; no row silently
casts between widths or mathematical domains.

| Operation | Domains / representations | Actual path and numerical restrictions | Consumer evidence |
| --- | --- | --- | --- |
| `scalar_addition`, `scalar_subtraction`, `scalar_multiplication` | Integer, Real, Complex | Native, all three explicit result destinations. Checked integer results; finite defaults; fixed component formula/order. | `native.rs`, `arithmetic_contract.rs`, `policy.rs` |
| `scalar_division` | Real, Complex | Native, all three destinations. Zero divisor errors by default. Complex unsafe intermediate calculations error as documented. | `native.rs`, `arithmetic_contract.rs`, `policy.rs` |
| `floor_division`, `euclidean_division`, `euclidean_remainder` | Integer | Native, all three destinations. Integral meanings and boundary errors are explicit. | `native.rs`, `conversions.rs`, exhaustive i8/u8 oracle in `arithmetic_contract.rs` |
| `floor`, `ceiling`, `truncation`, `nearest_integer` | Real | Native, all three destinations; codomain remains Real. Checked raw capabilities reject nonfinite input; explicit IEEE variants propagate it. | `conversions.rs`, `arithmetic_contract.rs` |
| `logical_conjunction`, `logical_disjunction`, `logical_negation` | Boolean | Native, all three destinations. No numerical arithmetic is admitted. | Complete Boolean truth tables in `arithmetic_contract.rs`, compile failures in `NATIVE-PROOFS.md` |
| Explicit codomain arithmetic | Integer/Real/Complex supported pairings | Native new-object arithmetic. Integer with Real/Complex uses the existing component width; same-width Real/Complex embedding; same native Integer pairing can explicitly request Real (f32). Other width/domain pairings are absent. | `conversions.rs`; implementations are enumerated in `scalar/codomain.rs` |
| `try_clone_as`, `try_clone_exact_as`, `try_into_representation` | Integer, Real, Complex, Boolean conversions | Native direct conversion matrix; exact fit/integrality/projection rules and optional exact round trip. Failed consuming conversion returns source. | `conversions.rs` |
| Native constructors and first initialization | All supported representations | Native or deferred CPU. Zero/one/constant/typed input; exact literals bind directly to selected precision. Nonzero literals cannot silently become zero. Boolean accepts only truth values. | `native.rs`, `definitions.rs`, `scalar_deferred.rs`, `cpu.rs`, `diagnostics.rs` |
| Deferred `scalar_addition` | Integer, Real, Complex | Scalar-only CPU feature, same shared compiler as tensors, new object. Other destination forms describe owned update recipes; execution of those recipes is not implemented. | `scalar_deferred.rs`, `diagnostics.rs`, `SCALAR-PROOFS.md` |
| `tensor_addition` | Integer, Real, Complex | Dense CPU new object, exact ordered index-set compatibility; contiguous and regular view addressing. Other destinations describe owned update recipes only. Range proof or checked per-entry fallback. | `cpu.rs`, `diagnostics.rs`, `TENSOR-PROOFS.md` |
| `summation` | Integer, Real, Complex | Dense CPU full logical-order fold into a Scalar, new object only; source precision unchanged; strided/empty input and intermediate overflow covered. | `reductions.rs`, `diagnostics.rs` |
| Range/fixed-index views and selected observation | All supported representations | Dense CPU regular injective mappings. Original signed/integer/component labels retained. Ready ownership borrows and checked disjoint mutable capabilities; no ready write operation yet. | `definitions.rs`, `cpu.rs`, `reductions.rs`, `TENSOR-PROOFS.md` |
| Vector and Matrix wrappers | All supported representations; numerical operations require NumericDomain | One component axis or row-then-column axes, across definition/prepared/state/observation. Same storage/compiler; addition preserves the wrapper, summation returns Scalar, general views may remove axes. Checked borrowed definition wrapping; consuming tensor access moves existing owners. | `containers.rs`, `CONTAINER-PROOFS.md` |
| Joint per-object binding and initialization | All supported scalar/container representations | ObjectCollection gathers every alias before selection. Independent equality components choose separate widths and supported CPU/GPU placement. Explicit roots retain shared allocations once; observation addresses only included identities and preserves frontend role. Numerical/resource failures release all partial outputs. | `object_collection.rs`, `OBJECT-COLLECTION-PROOFS.md`; standalone and joint preparation share the same resolver |
| CUDA initialization and addition | Finite Real f32/f64 | Typed native/literal/constant/broadcast initialization and contiguous addition. Per-result finite checks record the first failing logical ordinal before any ready state is returned. Views share coherent allocation; selected/strided observation preserves labels. Other arithmetic layouts stay on CPU. | Real-device private kernel tests in `preparation/cuda/tests.rs`; public `gpu.rs`; [GPU evidence](qualification/gpu-foundation/latest.json) |
| CUDA ordered summation | Finite Real f32/f64, contiguous input | One-unit logical fold preserves the current accumulation contract, including empty sums, subnormals and partial-overflow diagnostics. Correctness coverage only; no parallel-reduction speed claim. Conservative automatic placement normally chooses CPU. | Real-device cancellation, empty and partial-overflow cases in `preparation/cuda/tests.rs` |
| Automatic mixed placement | Per equality component; f32/f64 GPU candidates, other current types on CPU | Actual placement and cost provenance in `BindingReport.placements`. Initial conservative cost model includes startup, crossings, completion and ordered-sum cost; capabilities/budget can reject GPU before filling. No manual user transport. | Public `gpu.rs`: large matrix chains plus independent u8 state, two launches, cached partial observation, later CPU failure cleanup and budget rejection |

The external consumer files live under `tests/staged-math-consumer/tests`.
Qualification runs native, deferred-only, scalar CPU, tensor-definition and
combined CPU feature configurations. Counts overlap between feature runs. Source
and dependency checks reject upward imports in shared compiler support and ensure
scalar-only execution does not require the tensor feature.

CPU performance evidence covers scalar addition and contiguous prepared CPU
addition chains. Mixed-mode measurements are recorded separately in
[PERFORMANCE.md](PERFORMANCE.md). Other tensor algebra, retained
updates, ready writes, tensor casts, encoded persistence and downstream scientific
cutover remain incomplete. Absence here means unimplemented/unqualified; it must
not be inferred from a similar native operation or another compute backend.
