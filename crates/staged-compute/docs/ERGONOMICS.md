# Domain-first execution grammar

This test-branch refactor distinguishes ordinary mathematical/model APIs from the
compute extension contracts. Public `Context` is renamed to `ExecutionContext`;
there is no compatibility alias. It names the resource-bound execution role and
keeps backend selection inside our facade.

The core remains numerical-policy-free. Domain libraries own meaningful types,
representation defaults, scientific clocks, and observations. The separately
compiled arithmetic qualification fixture demonstrates the complete grammar:

```rust
use staged_compute::{ExecutionContext, Result};
use staged_consumer::{SeriesSimulation, SeriesTotal, SeriesValues};

fn example() -> Result<()> {
    let initial_conditions = vec![1.0, 2.0, 3.0];
    let series_simulation = SeriesSimulation::define(initial_conditions)?;
    let execution_context = ExecutionContext::cpu()?;
    let mut running_series_simulation = series_simulation.start(&execution_context)?;
    running_series_simulation.advance_to_iteration(5)?;
    let series_total = running_series_simulation.observe(SeriesTotal)?;
    let final_values = running_series_simulation.observe(SeriesValues)?;
    assert_eq!(series_total, 21.0);
    assert_eq!(final_values, vec![6.0, 7.0, 8.0]);
    Ok(())
}
```

The runnable source is `tests/staged-consumer/examples/series_simulation.rs`.
This is the established add-one arithmetic qualification model, not an invented
physical model or a claim that the future math/physics crates already exist.

`define` validates extent while retaining supplied initial values. `prepare`
selects the owner's f32 default and constructs a reusable executable without
filling backend storage. `start` materializes an independent run. The explicit
`start_with_precision` / `prepare_with_precision` routes choose f64 once; a live
run cannot change representation. Cloning a definition or prepared model never
aliases mutable live state. Backward iteration targets are rejected.

Typed `Observation<Value>` is the expert extension point. It evaluates a read-only
measurement inside checked resource ownership and returns an independent typed
host result. `Instance::observe_with` and `StatefulInstance::observe_with` expose
it without requiring a whole-state snapshot. Failed retained instances reject
these observations too. The domain facade calls it through `observe(SeriesTotal)`.
The total folds in logical order on the backend and reads only one scalar; the
values observation deliberately returns the complete series. No per-element type
lookup, numerical-loop abstraction, worker pool, or transfer API is added to the
ordinary program.

Workflow registers this same model through its backend-independent Simulation
facade. The application bridge retains CPU admission and maps configured stable
names to typed observations. Workflow owns run targets, recording cadence,
completion, failure, cancellation, and durable outputs. Its generic adapter
materializes only due observations. Core compute imports no Workflow types;
Workflow's runtime/client import no staged or CubeCL types.

Current integration examples use `simulation`, `run_until`, and `record` in study
configuration, with `initial_conditions` and optional `precision` in parameters.
The CPU resource contract remains whole-process exclusive admission. GPU execution,
checkpoint continuation, and the future math/physics crate migrations are outside
this ergonomic refactor.

## Acceptance and next work

Workflow is pinned to commit `55e2a6c1b621d7016baaf1b7a14c5d3f24c2754c` on its
integration test branch. Both downloaded package source trees were compared byte
for byte with the verified checkout (156 files). No local dependency override
remains.

The final pinned compute/consumer suite passes 49 checks, including six real
engine integration cases and five API/documentation checks. Workflow's committed
all-feature workspace passes 187 checks; two existing tests remain ignored.
Python readers/converters pass 49 tests, engine/campaign/capture/recovery passes
16, and local HTTPS storage/fault qualification passes four. The nested-prefix
scientific pipeline completes with six observations and verified processed
readback after workspace/interpreter removal. All nine Cargo feature selections,
lightweight dependency isolation, strict Clippy, formatting, strict Workflow
rustdoc, documentation validation, and package source listings pass.

All 19 immutable numerical baseline assets retain their recorded hashes. No old
baseline is regenerated. The previously qualified performance fixture sources are
identical after applying only the ExecutionContext rename and rustfmt; numerical
kernels, grain policy, and automatic lowering are unchanged. This ergonomic round
does not rerun the performance matrix or qualify the new reference total as a
production mathematical primitive. No GPU or stress/endurance qualification is
claimed.

The [evidence manifest](ergonomics-2026-11-30/manifest.json) records sources,
checks, pinned dependency verification, and verified source/log archives. Earlier
failed sandbox socket checks and corrected lint diagnostics remain in the log
archive. [Cleanup evidence](ergonomics-2026-11-30/cleanup.json) records disposable
artifacts removed only after archival verification.

The next architectural step is staged-math: give real scalar/tensor objects this
same deferred construction, one-time representation binding, initialization and
typed-observation grammar, using the already qualified CPU primitive selection.
Then migrate one real downstream model through the same public surface and compare
it with the retained baseline. Physics-specific clocks/laws and Workflow experiment
policy stay with their owners.

Cleanup removed 56 generated executable paths and 158 disposable directories,
reclaiming 13.07 GiB of logical artifact data. Source, frozen baselines, verified
evidence, reusable dependency caches and the qualified release benchmark remain.
