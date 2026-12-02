# Active task resource budget

The user lowered this continuing implementation's ceiling from 30% to 20% of
system resources on 2026-12-01. Earlier records retain their original limits.
Run heavy jobs sequentially through
`tests/staged-math-consumer/limited_run.py`.

The wrapper creates a transient user systemd scope, restricts CPU affinity to a
fifth of the visible logical CPUs, and sets an aggregate CPU quota. RAM is
limited to the lesser of 6 GiB and 20% of physical memory. On the current machine
this permits six of 32 logical CPUs (18.75%) and 6 GiB of approximately 30.6 GiB
RAM (19.6%). Cargo receives one build job. The actual benchmark executable is
additionally pinned to one CPU. Keep one heavy scope active at a time.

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

This capped checkpoint performs CPU correctness and bounded CPU measurements.
GPU performance and stress/endurance runs are excluded. Existing real-device
evidence remains historical evidence for its exact recorded sources. Continue
periodic cleanup of disposable build artifacts while preserving source archives,
logs, release outputs and all frozen numerical references.
