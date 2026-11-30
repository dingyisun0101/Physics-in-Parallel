# Input lifetime and materialization

Owns supplied input retention and deferred source callbacks. The caller captures immutable bytes or a verified source; file acquisition and numerical decoding policy belong outside compute. Materializers run only inside initialization, once per shared node per independent launch. Clone-based inputs must not share mutable backend state.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and phase scope.
Private implementation files carry construct-level documentation.
