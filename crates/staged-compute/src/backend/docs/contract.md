# Backend ownership

Private CPU/CUDA adapters reuse upstream allocation, compilation, staging and
stream machinery. Logical buffers retain context identity and admission through
all primary/secondary replicas. Mixed buffers track valid byte intervals and
optional host read caches; aliases share coherence. CPU-only contexts skip this
tracking. Clone aliases storage; independent launches/snapshots own their data.
The `cpu` feature does not link CUDA; `cuda` additionally enables it.

See [GPU execution](../../../docs/GPU.md) for accounting, failure and scope limits.
