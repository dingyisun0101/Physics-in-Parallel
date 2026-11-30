# Local scoped-native extension

User-approved on the PiP test branch. Base: the exact crates.io `cubecl-cpu`
0.11.4 archive at upstream revision `d092bd99b1323d58c3c58c042da237b46bb17dfd`.
Archive SHA-256: `a5622ec8466f1b1373c5b0e2e420f30a9b49ad06b1919232daaefb748d77941a`.
Original MIT and Apache-2.0 licenses and package files are retained. The registry
cache is unmodified. Root Cargo applies this directory with `[patch.crates-io]`.

`native::scope` uses the existing dispatcher workers for borrowed precompiled
Rust jobs. No new pool or dependency is added. JIT tasks retain their engine,
keepalive, dependency counter and barrier behavior. Dispatcher queue accounting
increments before publication so a fast worker cannot decrement from zero.

The only lifetime erasure is private in `native/task.rs`. An invariant scoped
borrow grammar prevents escaping captures; completion tickets outlive closure
captures and the scope body. All tickets drain before returning or propagating
panics. A cleanup guard drains before the borrowed scope is destroyed; an
unexpected failure of that final drain aborts rather than releasing live borrows.
Dropping an unexecuted queue entry runs it synchronously. Nested scopes
run inline. Outer native callers serialize, and at most capacity minus one
workers execute native jobs while the caller participates. Compute additionally
serializes pool use against JIT work with its existing backend arena.

Native scopes are CPU-only. Domain types, numerical algorithms and grain policy
remain outside this dependency. The original experimental scheduler variants
are unchanged; the global pool still constructs the dispatcher.

Native handoff spins for at most the existing 200 microsecond idle interval;
JIT retains its yielding policy. Scope completion spins for at most 100
microseconds before using a condition variable. Neither wait is unbounded.

This is an unpublished test-branch dependency patch. Cargo root patches do not
propagate to unrelated consuming workspaces. External CPU consumers must apply
the same `[patch.crates-io]` entry at their workspace root, pointing to this
directory. Definition-only `staged-compute` requires no CPU dependency. A release
requires integrating the extension upstream or selecting an explicit maintained
source; this local patch is not represented as a published upstream API.
