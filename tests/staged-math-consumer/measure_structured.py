#!/usr/bin/env python3
"""Run bounded single-core structured comparisons through limited_run.py."""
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
    """Retain immutable source and baseline provenance without executing historical producers."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Archive every paired sample and failed budget; never adjust the predeclared gate."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evidence = ROOT / "crates/staged-math/docs/qualification/structured" / stamp
    evidence.mkdir(parents=True)
    ledger_path = ROOT / "tests/staged-math-consumer/structured_ledger.json"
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
    environment = os.environ.copy()
    environment.update(CARGO_HOME=str(ROOT / "target/staged-cargo-home"),
                       CARGO_TARGET_DIR=str(ROOT / "target/staged-build"))
    report = {"format": "staged-math.structured-measurement.v1", "ledger": ledger,
              "source_sha256": hashes, "baseline_before": digest(baseline), "all_passed": False}
    print(evidence, flush=True)

    def run(name, command):
        """Persist diagnostics before handling success/failure of a measured command."""
        result = subprocess.run(command, cwd=ROOT, env=environment, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (evidence / (name + ".log.gz")).write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
        report[name] = {"command": command, "exit_code": result.returncode}
        (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print(result.stdout, flush=True)
            raise SystemExit(result.returncode)
        print(name + ": PASS", flush=True)
        return result.stdout

    run("frozen-before", ["python3", "tests/migration/frozen.py", "--verify-only"])
    run("build", ["cargo", "+1.97.0", "build", "--release", "--offline", "-p",
                  "staged-math-consumer", "--features", "native-crates,serde,algorithms",
                  "--example", "structured_performance", "-j", "2"])
    cpu = min(os.sched_getaffinity(0))
    result = run("measurement", ["taskset", "-c", str(cpu),
                 str(ROOT / "target/staged-build/release/examples/structured_performance"), str(ledger_path)])
    raw = json.loads(result)
    expected = {(representation, entries, operation) for representation in ledger["representations"]
                for entries in ledger["entries"] for operation in ledger["operations"]}
    assert {(p["representation"], p["entries"], p["operation"]) for p in raw["profiles"]} == expected
    summaries = []
    for profile in raw["profiles"]:
        assert profile["validated"]
        variants = {}
        for variant in profile["variants"]:
            samples = [s["measurement"]["ns_per_operation"] for s in profile["samples"] if s["variant"] == variant]
            assert len(samples) == ledger["trials"]
            variants[variant] = {"median_ns": statistics.median(samples),
                                 "minimum_ns": min(samples), "maximum_ns": max(samples)}
        comparisons = {}
        for reference in set(variants) - {"staged"}:
            limit = ledger["budget"]["relative"] * variants[reference]["median_ns"] + ledger["budget"]["absolute_ns"]
            comparisons[reference] = {"ratio": variants["staged"]["median_ns"] / variants[reference]["median_ns"],
                                      "limit_ns": limit, "passed": variants["staged"]["median_ns"] <= limit}
        summaries.append({"representation": profile["representation"], "entries": profile["entries"],
                          "operation": profile["operation"], "variants": variants, "comparisons": comparisons})
    run("frozen-after", ["python3", "tests/migration/frozen.py", "--verify-only"])
    report.update(summaries=summaries, profile_count=len(raw["profiles"]),
                  sample_count=sum(len(p["samples"]) for p in raw["profiles"]),
                  affinity=raw["affinity"], memory_status=raw["memory_status"],
                  source_unchanged_during_run=all(digest(ROOT / path) == sha for path, sha in hashes.items()),
                  baseline_after=digest(baseline))
    report["measurement_valid"] = report["source_unchanged_during_run"] and report["baseline_before"] == report["baseline_after"]
    report["all_passed"] = report["measurement_valid"] and all(c["passed"] for p in summaries for c in p["comparisons"].values())
    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(evidence / "report.json", flush=True)
    print("BUDGET PASS" if report["all_passed"] else "BUDGET FAIL (retained)", flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
