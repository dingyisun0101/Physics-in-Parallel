# Dependency refresh — 2026-11-28

All eleven direct Rust requirements start at the highest non-yanked stable
version observed in the official crates.io API on 2026-11-28. Legacy maintenance
branches were compared by semantic version, not publication date.
Cargo.lock records the complete resolution compatible with Rust 1.97.
No new third-party package, source fork, or dependency override is introduced.

| Dependency | Requirement | Registry evidence |
| --- | --- | --- |
| num-traits | 0.2.19 | [API](https://crates.io/api/v1/crates/num-traits) |
| num-complex | 0.4.6 | [API](https://crates.io/api/v1/crates/num-complex) |
| rand | 0.10.4 | [API](https://crates.io/api/v1/crates/rand) |
| rand_distr | 0.6.0 | [API](https://crates.io/api/v1/crates/rand_distr) |
| rand_chacha | 0.10.0 | [API](https://crates.io/api/v1/crates/rand_chacha) |
| rand_pcg | 0.10.3 | [API](https://crates.io/api/v1/crates/rand_pcg) |
| rayon | 1.12.0 | [API](https://crates.io/api/v1/crates/rayon) |
| ahash | 0.8.15 | [API](https://crates.io/api/v1/crates/ahash) |
| serde | 1.0.229 | [API](https://crates.io/api/v1/crates/serde) |
| erased-serde | 0.4.11 | [API](https://crates.io/api/v1/crates/erased-serde) |
| serde_json | 1.0.154 | [API](https://crates.io/api/v1/crates/serde_json) |

NumPy is an optional external consumer of the standalone Python helper, not a
declared runtime dependency of PiP. This refresh does not add Python packaging.
The optional helper was validated against NumPy 2.5.5 in an isolated environment.

Scientific Workflow uses PiP as a development fixture. Its exact registry pin
can advance to 4.2.0-alpha after upstream publication is verified. No unpublished
path override is used. Updating a dependency is distinct from publishing a crate.

Rand and PCG provenance strings advance to their resolved upstream versions.
The PiP indexed word mapping and old numeric domains remain unchanged.
Pairing mapping version 2 independently identifies the changed radial
discretization. See [migration notes](RELEASES.md) and [pairing contracts](PAIRING.md).
