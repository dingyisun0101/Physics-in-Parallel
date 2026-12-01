#!/usr/bin/env python3
"""Retain a bounded single-core comparison with native CPU reference crates."""
from datetime import datetime, timezone
from itertools import product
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
EVIDENCE = ROOT / "crates/staged-math/docs/qualification/native-crates"


def digest(path):
    """Preserve source identity independently of the pending Git commit."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Build once, validate and measure all declared cases, retaining failures."""
    ledger = json.loads((EVIDENCE / "cases.json").read_text())
    run = EVIDENCE / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / "src/parallel.rs",
             ROOT / "tests/staged-math-consumer/Cargo.toml", Path(__file__).resolve(),
             EVIDENCE / "cases.json", ROOT / "crates/staged-math/Cargo.toml",
             ROOT / "crates/staged-compute/Cargo.toml"]
    for folder in [ROOT / "crates/staged-compute/src", ROOT / "crates/staged-math/src",
                   ROOT / "src/math", ROOT / "tests/staged-math-consumer/examples"]:
        paths += list(folder.rglob("*.rs"))
    fingerprints = {str(path.relative_to(ROOT)): digest(path) for path in sorted(set(paths))}
    with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
        for name in fingerprints:
            archive.add(ROOT / name, arcname=name)
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    environment.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    environment.update({"LC_ALL": "C", "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    cargo = ["cargo", "+1.97.0"]
    build = cargo + ["build", "--offline", "--locked", "--release", "-j", "2", "-p",
                     "staged-math-consumer", "--features", "native-crates", "--example",
                     "native_crates_performance"]
    started = time.monotonic()
    built = subprocess.run(build, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    (run / "build.log.gz").write_bytes(gzip.compress(built.stdout.encode(), mtime=0))
    print(f"build: {'PASS' if built.returncode == 0 else 'FAIL'} ({time.monotonic()-started:.2f}s)", flush=True)
    if built.returncode:
        (run / "build-failure.json").write_text(json.dumps({"command": build, "exit_code": built.returncode}, indent=2) + "\n")
        print(built.stdout)
        raise SystemExit(built.returncode)
    processor = min(os.sched_getaffinity(0))
    binary = Path(environment["CARGO_TARGET_DIR"]) / "release/examples/native_crates_performance"
    timing = run / "runtime-time.txt"
    command = ["taskset", "-c", str(processor), "/usr/bin/time", "-v", "-o", str(timing), str(binary)]
    process = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    for filename, content in [("cases.jsonl.gz", process.stdout), ("stderr.log.gz", process.stderr)]:
        (run / filename).write_bytes(gzip.compress(content.encode(), mtime=0))
    time_text = timing.read_text() if timing.exists() else ""
    (run / "time.log.gz").write_bytes(gzip.compress(time_text.encode(), mtime=0))
    timing.unlink(missing_ok=True)
    cases = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
    expected = {(profile, representation, length, steps)
                for profile, representation in product(ledger["profiles"], ledger["representations"])
                for length, steps in ledger["workloads"]}
    identities = [(case["profile"], case["representation"], case["length"], case["steps"]) for case in cases]
    complete = len(identities) == len(set(identities)) and set(identities) == expected
    for case in cases:
        names = ledger["profiles"][case["profile"]]
        case["median_ns_by_variant"] = dict(zip(names, case["warm_ns"], strict=True))
        if case["profile"] == "allocating_launch":
            times = case["median_ns_by_variant"]
            case["staged_relative_cost"] = {name: times["staged_cpu"] / value
                                             for name, value in times.items() if name != "staged_cpu"}
    maximum_rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_text)
    metadata = json.loads(subprocess.check_output(cargo + ["metadata", "--offline", "--locked",
                          "--features", "staged-math-consumer/native-crates", "--format-version", "1"],
                          cwd=ROOT, env=environment, text=True))
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    dependencies = {package["name"]: {"version": package["version"],
                    "features": nodes[package["id"]]["features"], "source": package["source"]}
                    for package in metadata["packages"] if package["name"] in ledger["dependency_versions"]}
    for name, version in ledger["dependency_versions"].items():
        assert dependencies[name]["version"] == version
        assert "rayon" not in dependencies[name]["features"]
        assert "blas" not in dependencies[name]["features"]
    stable = all(digest(ROOT / name) == expected_digest for name, expected_digest in fingerprints.items())
    report = {"format": "staged-math.native-crates-performance.v1", "case_ledger": ledger,
              "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "command": command, "build_command": build, "exit_code": process.returncode,
              "affinity": [processor], "cases_expected": len(expected), "cases_recorded": len(cases),
              "all_declared_cases_ran": complete and process.returncode == 0,
              "all_exact_checks_passed": complete and process.returncode == 0 and all(case["correctness"] == "exact" for case in cases),
              "source_unchanged_during_run": stable,
              "reference_dependencies": dependencies,
              "maximum_runtime_rss_kib": int(maximum_rss.group(1)) if maximum_rss else None,
              "rustc": subprocess.check_output(["rustc", "+1.97.0", "-Vv"], text=True),
              "cpu": subprocess.check_output(["lscpu"], text=True),
              "dynamic_libraries": subprocess.check_output(["ldd", str(binary)], text=True),
              "compiler_environment": {key: environment[key] for key in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_PROFILE_RELEASE_OPT_LEVEL", "CARGO_PROFILE_RELEASE_LTO", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] if key in environment},
              "thread_environment": {key: environment[key] for key in ["RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
              "source_sha256": fingerprints, "cases": cases, "scope": ledger["scope"]}
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (EVIDENCE / "latest.json").write_text(json.dumps({"report": str((run / "report.json").relative_to(EVIDENCE))}, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["cases_recorded", "all_exact_checks_passed", "source_unchanged_during_run", "maximum_runtime_rss_kib", "reference_dependencies"]}, indent=2), flush=True)
    if not report["all_declared_cases_ran"] or not report["all_exact_checks_passed"] or not stable:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
