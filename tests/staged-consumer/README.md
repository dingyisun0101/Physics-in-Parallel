# Public consumer qualification

This unpublished package owns arithmetic fixtures, representation policy and a
small Workflow ExecutionUnit. staged-compute owns none of that scientific policy.

`cargo test -p staged-consumer` runs the direct CPU extension contract.
`cargo test -p staged-consumer --features workflow -- --test-threads=1` also builds
a real model-linked engine and checks sockets, admission, recording, cancellation
and failures. The optional Workflow dependency pins the coordinated test-branch
commit, so a PiP-only checkout can resolve the complete workspace.

The example unit retains backend values and observes after two arithmetic
transitions. Workflow sees coherent host snapshots at 0/2/4/5. This is a fixture's
chosen observation cadence; mathematical checkpoint/Serde support is qualified separately from this
compute-only fixture. The compute package does not depend on this consumer or on Workflow.

## Mathematical Workflow consumer

Enable `math-workflow` to register `staged-math-series`. The model describes exact
initial/increment decimal values and an entry axis, then initializes one retained
mathematical state after Workflow grants CPU resources. It uses only staged-math
for numerical definitions, updates and observations; the existing application
adapter transfers Workflow admission to compute. Workflow owns run targets,
recording, storage and terminal status. No authoritative host array is maintained.

The focused CPU integration exercises the real engine and verified artifact
readers in f32/f64, including unchanged authored inputs:

```sh
cargo +1.97.0 test --offline -p staged-consumer --features math-workflow \
  --test workflow mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror -- --exact
```

Run this command through the task's verified resource limiter. This synthetic
arithmetic model qualifies the adapter, not any physical law or full scientific
application migration. Mathematical checkpoint restoration is tested separately;
application checkpoint policy remains with its owner.
