# staged-compute contract

Status: approved phased scope; implementation in progress. No release or
performance qualification is claimed.

This engineering component supplies reusable computation descriptions, typed
inputs, one-time binding, independent initialized instances, checked execution
and explicit observation. It introduces no physical model. Numerical fixture
operations are test-owned; mathematical domains and precision rules remain with
their owning libraries.

The seven implementation owners are definition, input, prepare, execution,
resource, backend and error. Public contracts are deliberate facade reexports;
implementation modules remain private. Use thin module files beside same-named
directories and appropriate local documentation. Internal visibility is private
or narrowly scoped, with pub(crate) as the ceiling.

Construction and planning do not execute numerical operations. Initialization
materializes each shared dependency once per launch. Independent instances share
immutable plans, never mutable buffers. A successful execution establishes
checked completion of all authoritative outputs. Failure does not promise rollback;
failed state cannot masquerade as a completed transition. Observation produces
an independent host value and performs necessary transfers automatically.

CPU execution uses CubeCL 0.11.4 and its process-wide kernel pool. Resource
admission remains caller-owned. This crate neither schedules experiments nor
creates a second numerical worker pool. Current CubeCL cannot enforce task-private
thread counts; unsupported limits must fail explicitly. CUDA is outside this round.

Approved phases: (1) a real CPU vertical path, (2) composition and deferred inputs,
(3) retained execution, (4) resources and Workflow integration, (5) CPU acceptance.
Each phase receives basic checks followed by its external-consumer integration
test. Performance and stress testing require their separate approval gates.
