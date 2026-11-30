# Environment inspection

Owns partial process-visible hardware facts, stable device identities and discovery
diagnostics. It performs no resource admission, scientific initialization or kernel
launch. A detected device is distinct from an initialized execution context and a
verified scratch kernel. Private CUDA queries use the already locked driver library;
upstream types do not appear in these public reports.

See [GPU execution](../../../docs/GPU.md) for capabilities and qualification limits.
