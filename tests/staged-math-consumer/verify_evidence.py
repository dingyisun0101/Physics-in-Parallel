#!/usr/bin/env python3
"""Audit retained performance evidence without rerunning historical measurements."""
from itertools import product
from pathlib import Path
import gzip
import hashlib
import json
import math
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "crates/staged-math/docs/qualification"


def canonical(name):
    """Match Rust's actual type names to the predeclared complex case labels."""
    return {"num_complex::Complex<f32>": "complex-f32",
            "num_complex::Complex<f64>": "complex-f64"}.get(name, name)


def verify(family, third_key, third_ledger_key, budget_flag):
    """Check every declared case identity, raw sample set and archived source hash."""
    base = EVIDENCE / family
    pointer = json.loads((base / "latest.json").read_text())["report"]
    report_path = base / pointer
    report = json.loads(report_path.read_text())
    assert report[budget_flag], report_path
    assert report["source_unchanged_during_run"], report_path
    ledger = report["case_ledger"]
    if "workloads" in ledger:
        expected = {(representation, length, steps) for representation in ledger["representations"]
                    for length, steps in ledger["workloads"]}
    else:
        expected = set(product(ledger["representations"], ledger["lengths"], ledger[third_ledger_key]))
    identities = [(canonical(case["representation"]), case["length"], case[third_key])
                  for case in report["cases"]]
    assert len(identities) == len(set(identities)), "duplicate measured cases"
    assert set(identities) == expected, (expected - set(identities), set(identities) - expected)
    for case in report["cases"]:
        assert len(case["samples"]) == len(ledger["variants"])
        assert all(math.isfinite(value) and value > 0 for samples in case["samples"] for value in samples)
        assert all(len(samples) == ledger["samples_per_variant"] for samples in case["samples"])
        if family in {"container-cpu", "objects-cpu", "mixed"}:
            warm = [statistics.median(samples) for samples in case["samples"]]
            assert warm == case["warm_ns"]
            budget = ledger["comparison_budget"]
            assert case["pip_budget_pass"] == all(value <= warm[0] * budget["pip_maximum_relative_cost"] + budget["pip_absolute_allowance_ns_per_launch"] for value in warm[1:])
            compared = {"container-cpu": "wrapper", "objects-cpu": "collection", "mixed": "selection"}[family]
            assert case[f"{compared}_budget_pass"] == all(value <= warm[1] * budget[f"{compared}_maximum_relative_cost"] + budget[f"{compared}_absolute_allowance_ns_per_launch"] for value in warm[2:])
        if family == "mixed":
            on_gpu = case["length"] == 8388608
            assert case["target"] == ("Gpu" if on_gpu else "Cpu")
            payload = case["length"] * {"f32": 4, "f64": 8}[case["representation"]]
            assert case["gpu_resident_bytes"] == (payload if on_gpu else 0)
            assert case["cpu_resident_bytes"] == (0 if on_gpu else payload)
    with tarfile.open(report_path.parent / "source.tar.gz") as archive:
        ledger_name = str((base / "cases.json").relative_to(ROOT))
        assert json.load(archive.extractfile(ledger_name)) == ledger
        for name, digest in report["source_sha256"].items():
            source = archive.extractfile(name)
            assert source is not None, name
            assert hashlib.sha256(source.read()).hexdigest() == digest, name
    print(f"{family}: {len(identities)} exact case identities, samples and source archive verified")


def verify_gpu():
    """GPU evidence requires actual hardware runs; skipped tests cannot substitute."""
    base = EVIDENCE / "gpu-foundation"
    path = base / json.loads((base / "latest.json").read_text())["report"]
    report = json.loads(path.read_text())
    assert report["all_commands_passed"] and report["source_unchanged_during_run"]
    assert report["hardware"].strip()
    results = {result["name"]: result for result in report["results"]}
    for name in ["compute-device", "compute-consumer", "math-device", "math-public-mixed"]:
        result = results[name]
        assert result["passed"] > 0 and result["failed"] == 0 and result["ignored"] == 0, name
    with tarfile.open(path.parent / "source.tar.gz") as archive:
        for name, digest in report["source_sha256"].items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest, name
    print("GPU foundation: real-device checks, zero hardware-test skips and source archive verified")


def verify_native_crates():
    """Keep different allocation contracts separate and recompute native ratios."""
    base = EVIDENCE / "native-crates"
    path = base / json.loads((base / "latest.json").read_text())["report"]
    report = json.loads(path.read_text())
    assert report["all_declared_cases_ran"] and report["all_exact_checks_passed"]
    assert report["source_unchanged_during_run"] and report["exit_code"] == 0
    ledger = report["case_ledger"]
    expected = {(profile, representation, length, steps)
                for profile, representation in product(ledger["profiles"], ledger["representations"])
                for length, steps in ledger["workloads"]}
    identities = [(case["profile"], case["representation"], case["length"], case["steps"])
                  for case in report["cases"]]
    assert len(identities) == len(set(identities)) and set(identities) == expected
    raw = [json.loads(line) for line in gzip.decompress((path.parent / "cases.jsonl.gz").read_bytes()).decode().splitlines()]
    assert len(raw) == len(report["cases"])
    for case, original in zip(report["cases"], raw, strict=True):
        assert all(case[key] == value for key, value in original.items())
        variants = ledger["profiles"][case["profile"]]
        assert case["correctness"] == "exact" and case["repetitions"] > 0
        assert len(case["samples"]) == len(variants)
        assert all(len(values) == ledger["samples_per_variant"] for values in case["samples"])
        assert all(math.isfinite(value) and value > 0 for values in case["samples"] for value in values)
        warm = [statistics.median(values) for values in case["samples"]]
        assert warm == case["warm_ns"]
        times = dict(zip(variants, warm, strict=True))
        assert times == case["median_ns_by_variant"]
        if case["profile"] == "allocating_launch":
            assert case["staged_relative_cost"] == {
                name: times["staged_cpu"] / value for name, value in times.items() if name != "staged_cpu"}
    assert report["affinity"] and len(report["affinity"]) == ledger["threads"] == 1
    for name, version in ledger["dependency_versions"].items():
        dependency = report["reference_dependencies"][name]
        assert dependency["version"] == version
        assert not {"blas", "rayon"} & set(dependency["features"])
    with tarfile.open(path.parent / "source.tar.gz") as archive:
        assert json.load(archive.extractfile(str((base / "cases.json").relative_to(ROOT)))) == ledger
        for name, digest in report["source_sha256"].items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest, name
    print(f"native crates: {len(identities)} exact cases, allocation profiles, raw samples and sources verified")


if __name__ == "__main__":
    verify("native-scalar", "destination", "destinations", "all_facade_budgets_passed")
    verify("dense-cpu", "steps", "steps", "all_declared_budgets_passed")
    verify("container-cpu", "steps", "steps", "all_declared_budgets_passed")
    verify("objects-cpu", "steps", "steps", "all_declared_budgets_passed")
    verify("mixed", "steps", "steps", "all_declared_budgets_passed")
    verify_native_crates()
    verify_gpu()
