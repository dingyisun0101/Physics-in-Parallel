# Checked scopes and live state

Owns independent live roots, resource-scoped kernel control and observation. Every newly allocated or authoritative buffer stays alive through buffer-aware synchronization, including failed initialization. Observations return independent host values. Numerical loops belong to CubeCL kernels. A context has one stable logical stream and a process-wide CPU arena mutex.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and phase scope.
Private implementation files carry construct-level documentation.
