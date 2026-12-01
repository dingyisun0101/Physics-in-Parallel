#!/usr/bin/env python3
"""Measure all declared native scalar cases against PiP and checked kernels."""
from pathlib import Path
from datetime import datetime, timezone
import tarfile
import gzip
import hashlib
import json
import os
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "crates/staged-math/docs/qualification/native-scalar"


def main():
    """Retain all cases and failures; never redefine the budget from observed data."""
    ledger = json.loads((EVIDENCE / "cases.json").read_text())
    run = EVIDENCE / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    sources = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", Path(__file__).resolve(),
               ROOT / "src/math/scalar.rs", EVIDENCE / "cases.json",
               ROOT / "tests/staged-math-consumer/examples/native_performance.rs",
               ROOT / "tests/staged-math-consumer/Cargo.toml"]
    for folder in [ROOT / "crates/staged-math/src", ROOT / "src/math/scalar"]:
        sources.extend(folder.rglob("*.rs"))
    fingerprints = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(set(sources))}
    base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
        for name in fingerprints:
            archive.add(ROOT / name, arcname=name)
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    environment.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    environment["LC_ALL"] = "C"
    build = ["cargo", "+1.97.0", "build", "--offline", "--release", "-j", "2",
             "-p", "staged-math-consumer", "--features", "performance",
             "--example", "native_performance"]
    result = subprocess.run(build, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    (run / "build.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
    if result.returncode:
        print(result.stdout)
        raise SystemExit(result.returncode)
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[0]
    binary = Path(environment["CARGO_TARGET_DIR"]) / "release/examples/native_performance"
    timing = ROOT / "target/staged-math-native-time.txt"
    command = ["taskset", "-c", str(cpu), "/usr/bin/time", "-v", "-o", str(timing), str(binary)]
    process = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    (run / "cases.jsonl.gz").write_bytes(gzip.compress(process.stdout.encode(), mtime=0))
    (run / "stderr.log.gz").write_bytes(gzip.compress(process.stderr.encode(), mtime=0))
    time_text = timing.read_text() if timing.exists() else ""
    (run / "time.log.gz").write_bytes(gzip.compress(time_text.encode(), mtime=0))
    cases = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
    expected = len(ledger["representations"]) * len(ledger["lengths"]) * len(ledger["destinations"])
    failures = [case for case in cases if not case["facade_budget_pass"]]
    for case in cases:
        case["paired_median_staged_to_checked"] = statistics.median(
            staged / checked for staged, checked in zip(case["samples"][2], case["samples"][1]))
    maximum_rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_text)
    stable = all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in fingerprints.items())
    report = {
        "format": "staged-math.native-scalar-performance.v1",
        "base_commit": base_commit, "source_unchanged_during_run": stable,
        "case_ledger": ledger,
        "command": command, "exit_code": process.returncode,
        "affinity": [cpu], "cases_expected": expected, "cases_recorded": len(cases),
        "facade_budget_failures": failures,
        "all_declared_cases_ran": process.returncode == 0 and len(cases) == expected,
        "all_facade_budgets_passed": not failures and len(cases) == expected,
        "maximum_runtime_rss_kib": int(maximum_rss.group(1)) if maximum_rss else None,
        "rustc": subprocess.check_output(["rustc", "+1.97.0", "-Vv"], text=True),
        "cpu": subprocess.check_output(["lscpu"], text=True),
        "source_sha256": fingerprints,
        "cases": cases,
        "scope": "Native scalar facade versus checked semantics; raw PiP policy costs reported independently. No tensor/GPU/downstream parity claim."
    }
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (EVIDENCE / "latest.json").write_text(json.dumps({"report": str((run / "report.json").relative_to(EVIDENCE))}, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["cases_expected", "cases_recorded", "all_declared_cases_ran", "all_facade_budgets_passed", "maximum_runtime_rss_kib"]}, indent=2))
    for name in ["f32", "f64", "i8", "i128"]:
        large = [case for case in cases if case["representation"] == name and case["length"] == 1048576 and case["destination"] == "existing_destination"]
        if large:
            case = large[0]
            print(f"{name}: staged/PiP={case['staged_to_pip']:.3f}, staged/checked={case['staged_to_checked']:.3f}")
    if process.returncode or len(cases) != expected or failures or not stable:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
