# Active task resource budget

The latest user instruction raises this continuing implementation's ceiling
from 20% to 30% of system resources. Earlier records retain their original limits.
Run heavy jobs sequentially through
`tests/staged-math-consumer/limited_run.py`.

The wrapper creates a transient user systemd scope, restricts CPU affinity to a
maximum of 30% of the visible logical CPUs, rounded down, and sets an aggregate
CPU quota. RAM is limited to the lesser of 8 GiB and 30% of physical memory. On
the current machine this permits nine of 32 logical CPUs (28.1%) and 8 GiB of
approximately 30.6 GiB RAM (26.1%). Cargo receives one build job. Benchmarks must
record their effective worker count; single-thread comparisons are additionally
pinned to one CPU. Keep one heavy scope active at a time.

Before launching a child, the wrapper reads its actual cgroup-v2 CPU and memory
limits and verifies affinity. Failure aborts execution; there is no uncapped
fallback. The record contains the command, effective limits, peak memory,
aggregate CPU accounting, resource-pressure events and exit status. The scope
is collected automatically after completion. These limits apply to this task's
processes, not to unrelated applications already running on the machine.

For example, from the PiP checkout:

```sh
python3 tests/staged-math-consumer/limited_run.py \
  --record /tmp/staged-math-limits.json -- \
  python3 tests/staged-math-consumer/qualify_algebra.py
```

Access to the user's systemd bus requires the tool's sandbox escalation. The
ordinary sandbox probe failed before starting any child; the scoped probe then
verified both hard limits successfully. This is an execution-environment access
requirement, not a request to run an uncapped job.

The current foundational checkpoint performs CPU correctness checks. The approved
later performance phase requires three CPU rounds and three mixed-mode rounds,
with resource and actual-placement evidence. CPU fallback or CUDA compilation
alone does not qualify GPU execution. An RTX 4090 with 24 GiB VRAM is available
outside the restricted sandbox; verify bounded GPU workloads before measurement.
Stress/endurance testing is outside this procedure. Existing real-device evidence
remains historical evidence for its exact recorded sources. Continue periodic
cleanup of disposable build artifacts while preserving source archives, logs,
release outputs and all frozen numerical references.
