#!/usr/bin/env python3
"""Capture fresh-process CPU cache controls without changing machine policy.

Uses the existing performance provenance helpers and refuses to replace evidence.
Each mode/precision/length starts a fresh process. Across repetitions the process
order rotates; within paired modes the Rust runner rotates measured batch order.
No source, affinity, governor, perf permissions, or algorithm is changed here.
"""

import argparse
import json
import subprocess
from pathlib import Path

import performance as evidence


MODES = ["native", "raw", "staged", "raw-staged", "native-pair", "host", "host-encoded", "automatic"]


def sources():
    """Extend the shared source manifest with this diagnostic orchestrator."""
    result = evidence.source_files()
    result[str(Path(__file__).relative_to(evidence.ROOT))] = evidence.sha(__file__)
    return result


def main():
    """Execute a finite explicit matrix, retaining outputs and original samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--binary", type=Path, default=evidence.ROOT / "target/staged-build/release/staged-performance")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--precisions", choices=["f32", "f64"], nargs="+", required=True)
    parser.add_argument("--operations", choices=["add", "sum", "stencil", "chain", "separate-chain"], nargs="+", default=["add"])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--auto", action="store_true", help="use the existing plan-local selector; units is its search limit")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--warmup-ms", type=int, default=100, help="minimum settling time per object, outside timing")
    parser.add_argument("--units", type=int, default=8)
    parser.add_argument("--lanes", type=int, default=8)
    args = parser.parse_args()
    if not args.run:
        parser.error("execution requires --run")
    for value in [*args.lengths, args.repeats, args.batch, args.samples, args.warmup, args.units, args.lanes]:
        if value <= 0:
            parser.error("numeric controls must be positive")
    if args.warmup_ms < 0:
        parser.error("warmup time must be nonnegative")
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "format": "staged.cpu-cache-provenance.v1",
        "git_head": evidence.command("git", "rev-parse", "HEAD"),
        "git_status": evidence.command("git", "status", "--short"),
        "sources_sha256": sources(),
        "binary_sha256": evidence.sha(binary),
        "rustc": evidence.command("rustc", "+1.97.0", "-vV"),
        "profile": {"opt_level": 3, "lto": "fat", "codegen_units": 1, "fast_math": False},
        "before": evidence.machine(),
        "historical_baseline_manifest_sha256": evidence.sha(evidence.ROOT / "tests/migration/baselines/manifest.json"),
        "perf_probe": evidence.command("perf", "stat", "-e", "cache-references,cache-misses", "--", "true"),
        "commands": [],
    }
    reports = []
    failed = False
    for repeat in range(args.repeats):
        cases = [(operation, precision, length, mode)
                 for operation in args.operations for precision in args.precisions
                 for length in args.lengths for mode in args.modes]
        # Deterministic rotation/reversal balances process order without hiding it.
        rotation = repeat * (len(cases) // args.repeats + 1) % len(cases)
        cases = cases[rotation:] + cases[:rotation]
        if repeat % 2:
            cases.reverse()
        for operation, precision, length, mode in cases:
            name = f"{repeat + 1:02}-{operation}-{precision}-{length}-{mode}"
            command = [str(binary), "--run", "--diagnostic", "--mode", mode,
                       "--operation", operation, "--precision", precision, "--length", str(length),
                       "--batch", str(args.batch), "--samples", str(args.samples),
                       "--warmup", str(args.warmup), "--units", str(args.units), "--lanes", str(args.lanes)]
            command.extend(["--warmup-ms", str(args.warmup_ms)])
            if args.auto:
                command.append("--auto")
            with (output / f"{name}.json").open("w") as stdout, (output / f"{name}.log").open("w") as stderr:
                result = subprocess.run(command, cwd=evidence.ROOT, stdout=stdout, stderr=stderr, check=False)
            provenance["commands"].append({"name": name, "command": command, "returncode": result.returncode})
            if result.returncode:
                failed = True
                break
            report = json.loads((output / f"{name}.json").read_text())
            assert report["staged_payload_after_drop"] == 0
            reports.append({"name": name, "report": report})
            times = ", ".join(f"{m['implementation']}[{m['instance']}]={m['execution']['median_ns']/1000:.2f}us"
                              for m in report["measurements"])
            print(f"{name}: {times}", flush=True)
        if failed:
            break
    provenance["after"] = evidence.machine()
    provenance["source_unchanged_during_run"] = sources() == provenance["sources_sha256"]
    assert provenance["source_unchanged_during_run"]
    provenance["completed_cases"] = len(reports)
    provenance["exact_checks"] = sum(r["report"]["exact_checks"] for r in reports)
    provenance["files_sha256"] = {p.name: evidence.sha(p) for p in sorted(output.iterdir())}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output / "reports.json").write_text(json.dumps(reports, indent=2) + "\n")
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
