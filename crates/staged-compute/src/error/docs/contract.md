# Failure attribution

Owns lifecycle phase, operation context and original error source. Failures are returned instead of replacement results. Context scopes drain pending work on operational error and panic. Failure reporting does not establish transactional rollback or authorize implicit retries.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and phase scope.
Private implementation files carry construct-level documentation.
