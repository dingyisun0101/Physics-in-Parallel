# Stored numerical baselines

These are versioned expected results, not disposable build artifacts. Routine
tests build and execute only the current candidate. They do not check out, compile
or rerun an old PiP or downstream implementation.

```sh
# Verify all stored bytes and decoded payload hashes, without Cargo.
python3 tests/migration/frozen.py --verify-only

# Core plus all three current downstream repositories, f32/f64, 1/4 workers.
python3 tests/migration/frozen.py

# Core only; compare.py also uses stored results by default.
python3 tests/migration/compare.py

# One downstream repository only.
python3 tests/migration/frozen.py --skip-core --repos dses

# Hardware with a different affinity: choose accessible logical CPUs.
python3 tests/migration/frozen.py --cpus 0,1,2,3
```

The default release compiler is Rust 1.97.0, opt-level 3, fat LTO, one codegen
unit, no incremental compilation and no fast-math. The original qualification's
hardware/compiler/profile are preserved in `manifest.json` and the compressed
historical report. This runner compares results exactly within each precision,
preserving the native CPU migration's regression evidence. The target backend
contract now permits scientifically acceptable floating differences; see the
[target architecture](../../../docs/TARGET-ARCHITECTURE.md#completeness-and-evidence).
A bit mismatch remains useful diagnostic evidence and needs a separate scientific
comparison for backend acceptance. It is not a claim of identical results on
every compiler, CPU or future GPU. Stored assets and their hashes are unchanged.

## Retained results and provenance

| Payload | Meaning |
| --- | --- |
| `core.json.gz` | Eleven complete core records retained from the original `9108e4a` baseline run. Original one/four-worker results and both candidate results were equal before freezing. |
| `*-f64-trace.json.gz` | Full initialization and 256-update traces, exactly qualified against independently executed historical f64 applications. |
| `*-f32-trace.json.gz` | Separate native f32 regression outputs, qualified with replay, worker invariance and independent arithmetic references. Old applications had no native f32 path. |
| `*-f64-final.json.gz`, `*-f32-final.json.gz` | Full large-workload final states, previously qualified across repetitions and worker counts. |
| `core-comparison.json` | Original core-run source, probe, lock, compiler and equality provenance. |
| `downstream-qualification.json.gz` | Unmodified historical report, including old/new source IDs, all trajectory/final hashes, twelve timing samples per case and preparation/cast measurements. |
| `*.Cargo.lock` | Frozen dependency inputs, so ordinary tests do not require historical Git revisions. |

`manifest.json` pins compressed asset hashes, decoded result hashes, precise source
revisions and dependency fingerprints. Result payloads use sorted canonical JSON;
floating values are encoded as IEEE-754 binary64 bit strings after the historical
round-trip JSON decoding, including signed zero. Native f32 outputs retain their
separate oracle. Some probes already emit native bit patterns as exact integers.

There is one payload per precision rather than duplicate one/four-worker files:
both worker counts must match that same expected result. Trace coverage is 771
OmniFluid states, 1,029 DSES states and 771 fandong states per precision and worker
count. Large outputs cover 4,096 OmniFluid particles and 16,384 DSES/fandong sites
or nodes. Existing downstream fixture files remain in their owning repositories;
their hashes and provenance are also retained by the historical report.

The earlier cleanup removed downstream raw records but preserved their qualified
hashes. Those payloads were recovered from the already-qualified native revisions
and accepted only after matching the previously committed trace/final hashes.
Recovery did not rebuild or execute the old baseline implementations. The core
payload came directly from retained original output.

## Candidate checks

The core check uses current PiP source. Downstream checks copy current tracked
and nonignored source into disposable build trees, including uncommitted edits;
they do not silently test only HEAD. Instrumentation is injected only there.
Application lock inputs are frozen, and the resolved external dependency versions
and checksums must match qualification. New workspace/path package entries are
allowed during crate extraction; they do not replace the external dependency
contract or change expected numerical output. API adapters may evolve, but input cases,
seeds, operation order and mathematical methods must retain their meaning.

For each downstream precision and worker count, the runner compares the full
trace, repeats it, and compares large final states. A failure reports the first
differing path/index and retains diagnostic records. Successful runs retain
compact reports and remove disposable source, targets and reproduced large JSON.
Pass `--keep-builds` to retain them deliberately. Evidence lives under
`target/frozen-regression/`.

Large probes also produce three fresh candidate timing samples. Reports compare
them with saved twelve-sample distributions from the qualified native revision;
timing is informational, with no universal CI threshold. Comparing stored timings
requires attention to hardware, compiler, affinity and machine load. A suspected
regression needs controlled measurement. Historical timings do not need to be
rerun during routine correctness checks.

## Updating or recovering evidence

Normal checks have no baseline-update option. Expected output changes require a
separate reviewed qualification, scientific justification and versioned evidence.
They must never be regenerated automatically from a failing candidate.

`--recover-missing --skip-core` is a repair tool for missing downstream payloads.
It requires the already-qualified Git revisions and original probe templates,
accepts only the existing expected hashes, and cannot overwrite existing result
files. Core restoration uses Git's stored fixture. Changes to dependency versions
likewise require explicit requalification rather than accepting a different lock.

For a deliberate historical old/new experiment, the original runners remain:

```sh
python3 tests/migration/compare.py --rebuild-baseline
python3 tests/migration/downstream.py
```

Those commands are not part of the routine frozen regression path. Continue to
run normal repository tests and independent scientific invariants: stored traces
cover the declared cases, not every possible input or future API.
