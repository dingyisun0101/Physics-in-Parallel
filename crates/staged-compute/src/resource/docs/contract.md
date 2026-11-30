# Caller-owned resource authority

Describes exclusive CPU capacity and optional staged buffer-byte limits. It does not select experiments or allocate competing tasks. A caller-supplied ResourceLease retains admission ownership. CubeCL requires the entire visible CPU set; a smaller declared allocation is rejected. Worker count, reserved CPU capacity and upstream cache/stack memory are distinct quantities.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and phase scope.
Private implementation files carry construct-level documentation.
