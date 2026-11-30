# staged-compute

Deferred definitions and checked reusable execution, with an optional CubeCL CPU
backend. The package is under phased implementation and is not published.

Public APIs are selected crate-root exports. Mathematical precision rules and
physical models belong to consuming libraries. No numeric domain, Serde, Rayon or
GPU runtime is required by the default definition-only build.

See [the contract](docs/CONTRACT.md) and [qualification](docs/QUALIFICATION.md).
The separate [consumer fixture](../../tests/staged-consumer/src/fixture.rs) supplies
arithmetic and CubeCL kernels entirely through the public extension contracts.

Initialization binds policies, prepares the graph and fills independent state.
Advanced users can retain a prepared definition for multiple independent launches.
Observation performs necessary readback automatically. A buffer clone is not a
snapshot. There is no mutable dtype/backend setter and no Instance Clone.

CPU execution needs the `cpu` feature and an exclusive allocation of the entire
CPU set visible to the process. Caller/Workflow resource admission remains
external. Optional memory limits cover staged-owned buffers, not LLVM, CubeCL
caches, worker stacks or the complete process.

A definition can declare a retained transition with `with_transition`. Its
initialized StatefulInstance exposes `execute`, `observe` and completed-step
metadata. A failed transition poisons that instance; snapshots and independent
launches remain unaffected. Source and transition policies bind together before
initialization. Mathematical clocks and update laws remain with their owner.
