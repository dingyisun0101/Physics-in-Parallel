#!/usr/bin/env python3
"""Audit retained performance evidence without rerunning historical measurements."""
from itertools import product
from pathlib import Path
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
    expected = set(product(ledger["representations"], ledger["lengths"], ledger[third_ledger_key]))
    identities = [(canonical(case["representation"]), case["length"], case[third_key])
                  for case in report["cases"]]
    assert len(identities) == len(set(identities)), "duplicate measured cases"
    assert set(identities) == expected, (expected - set(identities), set(identities) - expected)
    for case in report["cases"]:
        assert len(case["samples"]) == len(ledger["variants"])
        assert all(math.isfinite(value) and value > 0 for samples in case["samples"] for value in samples)
        assert all(len(samples) == ledger["samples_per_variant"] for samples in case["samples"])
        if family in {"container-cpu", "objects-cpu"}:
            warm = [statistics.median(samples) for samples in case["samples"]]
            assert warm == case["warm_ns"]
            budget = ledger["comparison_budget"]
            assert case["pip_budget_pass"] == all(value <= warm[0] * budget["pip_maximum_relative_cost"] + budget["pip_absolute_allowance_ns_per_launch"] for value in warm[1:])
            compared = "wrapper" if family == "container-cpu" else "collection"
            assert case[f"{compared}_budget_pass"] == all(value <= warm[1] * budget[f"{compared}_maximum_relative_cost"] + budget[f"{compared}_absolute_allowance_ns_per_launch"] for value in warm[2:])
    with tarfile.open(report_path.parent / "source.tar.gz") as archive:
        ledger_name = str((base / "cases.json").relative_to(ROOT))
        assert json.load(archive.extractfile(ledger_name)) == ledger
        for name, digest in report["source_sha256"].items():
            source = archive.extractfile(name)
            assert source is not None, name
            assert hashlib.sha256(source.read()).hexdigest() == digest, name
    print(f"{family}: {len(identities)} exact case identities, samples and source archive verified")


if __name__ == "__main__":
    verify("native-scalar", "destination", "destinations", "all_facade_budgets_passed")
    verify("dense-cpu", "steps", "steps", "all_declared_budgets_passed")
    verify("container-cpu", "steps", "steps", "all_declared_budgets_passed")
    verify("objects-cpu", "steps", "steps", "all_declared_budgets_passed")
