#!/usr/bin/env python3
"""Bounded single-core comparison; invoke through limited_run.py, not uncapped."""
from pathlib import Path
import datetime
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    """Fingerprint sources and existing numerical assets without rewriting them."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Retain all source, samples and failures; report measurements without a parity claim."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evidence = ROOT / "crates/staged-math/docs/qualification/inner-products" / stamp
    evidence.mkdir(parents=True)
    ledger_path = ROOT / "tests/staged-math-consumer/inner_product_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    for folder in ["src", "crates/staged-compute", "crates/staged-math", "tests/staged-math-consumer"]:
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                     and "qualification" not in path.parts and "__pycache__" not in path.parts)
    paths = sorted(set(paths))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    with tarfile.open(evidence / "sources.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    baseline = ROOT / "tests/migration/baselines/manifest.json"
    baseline_before = digest(baseline)
    environment = os.environ.copy()
    environment.update(CARGO_HOME=str(ROOT / "target/staged-cargo-home"),
                       CARGO_TARGET_DIR=str(ROOT / "target/staged-build"))
    command = ["cargo", "+1.97.0", "build", "--release", "--offline", "-p", "staged-math-consumer",
               "--features", "native-crates,serde", "--example", "inner_product_performance", "-j", "2"]
    report = {"format": "staged-math.inner-product-measurement.v1", "ledger": ledger,
              "source_sha256": hashes, "build_command": command,
              "baseline_manifest_before": baseline_before, "all_passed": False}
    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, current in [("frozen-before", ["python3", "tests/migration/frozen.py", "--verify-only"]),
                          ("build", command)]:
        result = subprocess.run(current, cwd=ROOT, env=environment, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (evidence / f"{name}.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
        report[name + "_exit_code"] = result.returncode
        (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print(result.stdout, flush=True)
            print(evidence / "report.json", flush=True)
            raise SystemExit(1)
        print(name + ": PASS", flush=True)
    cpu = min(os.sched_getaffinity(0))
    executable = ROOT / "target/staged-build/release/examples/inner_product_performance"
    measured = subprocess.run(["taskset", "-c", str(cpu), str(executable), str(ledger_path)],
                              cwd=ROOT, env=environment, text=True, capture_output=True)
    (evidence / "samples.json.gz").write_bytes(gzip.compress(measured.stdout.encode(), mtime=0))
    (evidence / "measurement.log.gz").write_bytes(gzip.compress(measured.stderr.encode(), mtime=0))
    report["measurement_exit_code"] = measured.returncode
    if measured.returncode == 0:
        raw = json.loads(measured.stdout)
        expected = {(representation, entries) for representation in ledger["representations"]
                    for entries in ledger["entries"]}
        assert {(p["representation"], p["entries"]) for p in raw["profiles"]} == expected
        summaries = []
        for profile in raw["profiles"]:
            assert profile["validated"]
            values = {}
            for variant in ledger["variants"]:
                samples = [sample["measurement"]["ns_per_operation"] for sample in profile["samples"]
                           if sample["variant"] == variant]
                assert len(samples) == ledger["trials"]
                values[variant] = {"median_ns": statistics.median(samples),
                                   "minimum_ns": min(samples), "maximum_ns": max(samples)}
            summaries.append({"representation": profile["representation"], "entries": profile["entries"],
                              "variants": values,
                              "staged_new_over_pip": values["staged_new"]["median_ns"] / values["pip"]["median_ns"],
                              "staged_new_over_checked": values["staged_new"]["median_ns"] / values["vec_checked"]["median_ns"],
                              "staged_new_over_nalgebra": values["staged_new"]["median_ns"] / values["nalgebra"]["median_ns"]})
        report.update(summaries=summaries, affinity=raw["affinity"], memory_status=raw["memory_status"],
                      profile_count=len(raw["profiles"]), sample_count=sum(len(p["samples"]) for p in raw["profiles"]))
    report["source_unchanged_during_run"] = all(digest(ROOT / path) == sha for path, sha in hashes.items())
    report["baseline_manifest_after"] = digest(baseline)
    result = subprocess.run(["python3", "tests/migration/frozen.py", "--verify-only"], cwd=ROOT,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (evidence / "frozen-after.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
    report["frozen_after_exit_code"] = result.returncode
    report["all_passed"] = (measured.returncode == result.returncode == 0
                            and report["source_unchanged_during_run"]
                            and report["baseline_manifest_after"] == baseline_before)
    report["scope"] = "bounded warm contiguous real CPU pairings; successful measurement is not universal performance parity"
    (evidence / "rustc.txt").write_text(subprocess.check_output(["rustc", "+1.97.0", "-Vv"], text=True))
    (evidence / "cpu.txt").write_text(next(line for line in Path("/proc/cpuinfo").read_text().splitlines()
                                         if line.startswith("model name")) + "\n")
    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(evidence / "report.json", flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)
    (evidence.parent / "latest.json").write_text(json.dumps({"report": str((evidence / "report.json").relative_to(evidence.parent)),
                                                           "scope": report["scope"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
