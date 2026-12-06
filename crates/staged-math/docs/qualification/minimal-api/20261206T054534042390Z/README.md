# Minimal API correction qualification

Base: `bb429a36d63c76d389657e82e07510dd09207817` on `codex/scalar-preparation-test`.
Evidence directory names use UTC. This is an API/binding refactor, not a new
scientific model, numerical algorithm, GPU execution or performance campaign.

- [Complete CPU selection](cpu-aggregate.json): 464 tests, all 69 available
  consumer suites selected plus 44 library tests; affected suites rerun after
  correcting call sites. Five original native test files moved privately with
  unchanged assertions and only import-path changes.
- [Final static/docs/Workflow gate](final-checks/report.json): strict all-feature
  library, consumer and Workflow checks; 20 default scalar-only tests; 10
  independent feature builds; 91 doctests and 4 README examples; public API/effect
  inventories and boundaries; existing finite f32/f64 Workflow fixture.
- [Surface delta](surface-delta.json): 217 → 209 exports; 4,566 → 4,377
  signatures/associated items; no ResultWriter mathematical method family lost.
- Frozen assets verified before/after; no producer rerun or expected value changed.
  Manifest SHA-256: `b213aba570586bf50e3c7f7c05beb68aa67fcf062bbac33993f4af22c3fc5dc3`.
- Resource receipts enforce at most 9 CPU equivalents of 32 and 8 GiB RAM, with
  one heavy job at a time. A parallel doctest attempt was killed by systemd-oomd;
  serial doctests pass. Failed preflights are diagnostic records, not passing gates.
- Completed test executables and abandoned scratch files were removed; sources,
  frozen assets, shared dependencies and compressed evidence are retained.

The final module-layout follow-up is recorded separately in the adjacent receipt.
The manual representative review restarts at 1 / 24; previous comments are preserved
in API-REVIEW and the review continuation record.
