# CubeCL CPU implementation

Private storage and CPU client integration. Reuses upstream allocation, compilation, stream and kernel machinery. Buffers validate context identity and account for allocation lifetimes. Buffer Clone aliases storage; only a new launch or an owning observation establishes independent state. CUDA is not implemented or linked by the CPU feature.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and phase scope.
Private implementation files carry construct-level documentation.
