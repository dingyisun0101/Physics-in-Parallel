# Public layers and private implementation boundaries

Each public layer is independently usable. Preparation adds a way to compose
numerical operations; it is not a gateway required to use numbers, containers,
geometry, randomness or particle dynamics. See the [public import map](NEXT-API.md#use-the-layer-you-need).

The [extracted primitives](PRIMITIVES.md) follow these boundaries: counted labels
belong to `math`, numerical graph neighborhoods to `space`, and canonical particle
access to `models`. Their implementation modules are private. Scientific rules,
event order and independent model checks stay downstream.

## Ownership and scope

| Component | Owns | Scope and allowed boundary |
| --- | --- | --- |
| `math::scalar` | One scalar contract, primitive/complex arithmetic, exact setup values | Public facade; implementation modules private. No model or CPU-state dependency. |
| `math` | Concrete containers, storage and algebra | Public numerical operations; kernel/storage machinery stays crate-private. |
| `rng`, `space`, `models` | Random coordinates, geometry, physical components | Direct public APIs remain usable. Scientific and application policy stays with the caller. |
| `formulation::{Model, Field, Expression}` | Mathematical definitions, identities and simultaneous assignments | AST modules private; AST members use `pub(super)`. CPU execution cannot inspect them. |
| `formulation::preparation` | Validate shapes/domains, convert setup values, allocate buffers and compile a typed plan | Private sibling of AST modules; the only AST-to-CPU bridge. |
| `plan` | Bound instructions, primitive constants, logical indices and prepared scratch | Private root module; `pub(crate)` protocol shared by compiler and executor. No AST or conversion logic. |
| `execution` | CPU buffers, bulk evaluation and simultaneous commit | Private root and child modules; only the compiler protocol is reexported crate-wide. Buffer reads/writes/swaps use `pub(super)`. |
| `space::stencil` | Shared lattice traversal and prepared coefficients | Crate-private module. Construction and direct traversal entry are restricted to `crate::space`; execution sees only the prepared operator. |
| `Formulation`, `Prepared`, `Domain`, `Profile` | Public composition and typed observation contracts | Sealed traits. Application factories and owners require only public bounds. |
| Applications / Workflow | Units, scientific choices, studies, scheduling, persistence and retention | Outside PiP. PiP uses the caller's Rayon pool. |

Rust visibility prevents execution from importing private formulation AST
modules. It also prevents downstream code from depending on compiler/backend
internals; compile-fail doctests exercise these boundaries. Visibility within a
crate cannot express a two-module friendship, so the narrow compiler/executor
protocol uses `pub(crate)` inside private root modules. The remaining contract is
documented here rather than claiming complete dependency isolation.

The scalar implementations share optimized primitive arithmetic with `math`'s
private CPU kernels. This implementation detail does not make scalar users
construct arrays or execution state. Separate Cargo packages/features are not
implemented yet. The [target architecture](TARGET-ARCHITECTURE.md#packages)
separates deferred execution, general mathematics and physics, with scalar-only
feature selection and compatibility reexports.

## Execution cost and numerical order

Preparation selects primitive types and validates conversions once. CPU loops
use static dispatch, primitive buffers and reusable output. Field observation
performs a checked domain lookup once per borrow, outside numerical loops.

Nested pointwise expressions are classified recursively. A nonlocal operation
executes as a bulk kernel; it has no per-element stencil fallback. When both
operands are nonlocal, preparation allocates scratch for one operand. Stepping
reuses that scratch and retains the expression's arithmetic order. Every
assignment reads the previous state; all assignments commit together.

Direct f64 lattice operations and prepared f32/f64 operations share one traversal
in `space`. Prepared geometry owns its validated, typed coefficients. Neither
the model nor the executor duplicates boundary or indexing rules.

## Compatibility limits

Existing concrete APIs and serialization formats remain available. The
experimental prepared API now exposes a `Prepared` trait and opaque prepared
values, replacing the earlier concrete `Prepared<R, P>` type. Model authors keep
the same prepare/advance/field calls and import the trait; factories and wrappers
can now use public bounds without naming internal expression types.

`Prepared` currently promises CPU execution and borrowed host tensors. Device
residency, asynchronous errors and synchronization need a future contract. The
[coverage table](NEXT-API.md) distinguishes implemented preparation support from
proposed particle, RNG, ordered-event and GPU support.

The [downstream code selection](DOWNSTREAM-REVIEW.md) shows why ordered DSES
events, OmniFluid's physical phases and fandong's exact threshold decisions must
remain explicit application semantics.
