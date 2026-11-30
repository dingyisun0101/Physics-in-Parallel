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
chosen observation cadence; general math-owned checkpoint/Serde support remains
future work. The compute package does not depend on this consumer or on Workflow.
