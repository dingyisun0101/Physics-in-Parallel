#!/usr/bin/env python3
"""Compare retained fresh-process controls without executing numerical work.

Each dataset is evaluated separately: pilot and final source identities are never
pooled. All process medians, including failed targets, remain in the output.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def sha(path):
    """Identify the exact retained input bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(directory, candidate, relative_allowance, absolute_allowance):
    """Verify saved evidence and compare medians of independent process medians."""
    provenance_path = directory / "provenance.json"
    reports_path = directory / "reports.json"
    provenance = json.loads(provenance_path.read_text())
    reports = json.loads(reports_path.read_text())
    assert provenance["source_unchanged_during_run"], directory
    assert provenance["completed_cases"] == len(reports), directory
    assert all(command["returncode"] == 0 for command in provenance["commands"])
    for name, expected in provenance["files_sha256"].items():
        assert sha(directory / name) == expected, (directory, name)
    grouped = {}
    exact_checks = 0
    for item in reports:
        report = item["report"]
        original = json.loads((directory / f"{item['name']}.json").read_text())
        assert original == report, item["name"]
        assert report["staged_payload_after_drop"] == 0, item["name"]
        assert len(report["measurements"]) == 1, "use isolated controls"
        assert report["exact_checks"] == 2, item["name"]
        exact_checks += report["exact_checks"]
        options = report["options"]
        key = (options["operation"], options["precision"], options["length"], options["mode"])
        grouped.setdefault(key, []).append(report)
    assert exact_checks == provenance["exact_checks"]
    comparisons = []
    for (operation, precision, length, mode), values in sorted(grouped.items()):
        if mode != candidate:
            continue
        baseline = grouped[(operation, precision, length, "native")]
        assert len(values) == len(baseline), "unbalanced repetitions"

        def times(items):
            return [item["measurements"][0]["execution"]["median_ns"] for item in items]

        actual = times(values)
        reference = times(baseline)
        observed = statistics.median(actual)
        expected = statistics.median(reference)
        limit = max(expected * (1 + relative_allowance), expected + absolute_allowance)
        comparisons.append({
            "operation": operation,
            "precision": precision,
            "length": length,
            "repetitions": len(values),
            "candidate_process_medians_ns": actual,
            "native_process_medians_ns": reference,
            "candidate_median_ns": observed,
            "native_median_ns": expected,
            "ratio": observed / expected,
            "limit_ns": limit,
            "passes_steady_target": observed <= limit,
            "candidate_initialization_ns": [v["initialization_ns"] for v in values],
            "native_initialization_ns": [v["initialization_ns"] for v in baseline],
            "candidate_first_dispatch_ns": [v["first_dispatch_ns"][0] for v in values],
            "native_first_dispatch_ns": [v["first_dispatch_ns"][0] for v in baseline],
        })
    assert comparisons, "no candidate controls found"
    assert len(grouped) == len(comparisons) * 2, "unexpected unmatched modes"
    return {
        "dataset": directory.name,
        "provenance_sha256": sha(provenance_path),
        "reports_sha256": sha(reports_path),
        "binary_sha256": provenance["binary_sha256"],
        "source_sha256": provenance["sources_sha256"],
        "affinity": provenance["before"]["affinity"],
        "successful_processes": len(reports),
        "exact_checks": exact_checks,
        "failed_steady_targets": sum(not c["passes_steady_target"] for c in comparisons),
        "comparisons": comparisons,
    }


def main():
    """Write a new analysis artifact, refusing to replace previous evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--candidate", choices=["automatic", "staged", "host"], default="automatic")
    parser.add_argument("--relative-allowance", type=float, default=0.10)
    parser.add_argument("--absolute-allowance-ns", type=float, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.relative_allowance >= 0 and args.absolute_allowance_ns >= 0
    report = {
        "format": "staged.cpu-parity-analysis.v1",
        "analysis_source_sha256": sha(Path(__file__)),
        "candidate": args.candidate,
        "relative_allowance": args.relative_allowance,
        "absolute_allowance_ns": args.absolute_allowance_ns,
        "aggregation": "median of all retained independent process median batch means",
        "cold_costs_included_in_steady_target": False,
        "datasets": [analyze(path, args.candidate, args.relative_allowance,
                             args.absolute_allowance_ns) for path in args.directories],
    }
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    for dataset in report["datasets"]:
        print(f"{dataset['dataset']}: {len(dataset['comparisons'])} comparisons; "
              f"{dataset['failed_steady_targets']} failed targets; "
              f"{dataset['exact_checks']} exact checks")


if __name__ == "__main__":
    main()
