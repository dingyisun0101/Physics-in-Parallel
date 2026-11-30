# Typed immutable descriptions

Owns reusable node identity, operation contracts and typed composition. Edges are immutable and refer to earlier definitions. Shared handles initialize once per launch; distinct operations are never structurally merged. Lowering receives only metadata. Graph representation and erased storage remain private.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and phase scope.
Private implementation files carry construct-level documentation.
