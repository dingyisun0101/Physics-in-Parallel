#!/usr/bin/env python3
"""Retain every predeclared automatic mixed CPU/GPU performance case and failure."""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "crates/staged-math/docs/qualification/mixed"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ledger = json.loads((EVIDENCE / "cases.json").read_text())
    run = EVIDENCE / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / "src/parallel.rs",
             ROOT / "tests/staged-math-consumer/Cargo.toml", Path(__file__).resolve(), EVIDENCE / "cases.json", ROOT / "crates/staged-math/Cargo.toml", ROOT / "crates/staged-compute/Cargo.toml"]
    for folder in [ROOT / "crates/staged-compute/src", ROOT / "crates/staged-math/src", ROOT / "src/math", ROOT / "tests/staged-math-consumer/examples"]:
        paths += list(folder.rglob("*.rs"))
    fingerprints = {str(path.relative_to(ROOT)): digest(path) for path in sorted(set(paths))}
    base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
        for name in fingerprints:
            archive.add(ROOT / name, arcname=name)
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    environment.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    environment["LC_ALL"] = "C"
    build = ["cargo", "+1.97.0", "build", "--offline", "--release", "-j", "2", "-p", "staged-math-consumer",
             "--features", "cuda,performance", "--example", "gpu_performance"]
    started = time.monotonic()
    result = subprocess.run(build, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (run / "build.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
    print(f"build: {'PASS' if result.returncode == 0 else 'FAIL'} ({time.monotonic()-started:.2f}s)", flush=True)
    if result.returncode:
        print(result.stdout)
        raise SystemExit(result.returncode)
    processor = min(os.sched_getaffinity(0))
    binary = Path(environment["CARGO_TARGET_DIR"]) / "release/examples/gpu_performance"
    timing = ROOT / "target/staged-math-mixed-time.txt"
    command = ["taskset", "-c", str(processor), "/usr/bin/time", "-v", "-o", str(timing), str(binary)]
    process = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for filename, content in [("cases.jsonl.gz", process.stdout), ("stderr.log.gz", process.stderr)]:
        (run / filename).write_bytes(gzip.compress(content.encode(), mtime=0))
    time_text = timing.read_text() if timing.exists() else ""
    (run / "time.log.gz").write_bytes(gzip.compress(time_text.encode(), mtime=0))
    cases = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
    expected = len(ledger["representations"]) * len(ledger["workloads"])
    failures = [{key: case[key] for key in ["representation", "length", "steps", "pip_budget_pass", "selection_budget_pass"]}
                for case in cases if not case["pip_budget_pass"] or not case["selection_budget_pass"]]
    maximum_rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_text)
    stable = all(digest(ROOT / name) == expected_digest for name, expected_digest in fingerprints.items())
    report = {"format": "staged-math.mixed-performance.v1", "case_ledger": ledger,
              "base_commit": base_commit, "command": command, "build_command": build, "exit_code": process.returncode,
              "affinity": [processor], "cases_expected": expected, "cases_recorded": len(cases),
              "all_declared_cases_ran": process.returncode == 0 and len(cases) == expected,
              "budget_failures": failures, "all_declared_budgets_passed": not failures and len(cases) == expected,
              "source_unchanged_during_run": stable,
              "maximum_runtime_rss_kib": int(maximum_rss.group(1)) if maximum_rss else None,
              "rustc": subprocess.check_output(["rustc", "+1.97.0", "-Vv"], text=True),
              "cpu": subprocess.check_output(["lscpu"], text=True),
              "gpu_inventory": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"], text=True),
              "compiler_environment": {key: environment[key] for key in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_PROFILE_RELEASE_OPT_LEVEL", "CARGO_PROFILE_RELEASE_LTO", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] if key in environment},
              "source_sha256": fingerprints,
              "cases": cases, "scope": ledger["scope"]}
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (EVIDENCE / "latest.json").write_text(json.dumps({"report": str((run / "report.json").relative_to(EVIDENCE))}, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["cases_recorded", "all_declared_budgets_passed", "source_unchanged_during_run", "maximum_runtime_rss_kib", "budget_failures"]}, indent=2), flush=True)
    if process.returncode or len(cases) != expected or failures or not stable:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
