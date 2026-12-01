#!/usr/bin/env python3
"""Reclaim debug sections from this task's successfully qualified test binaries."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Keep sources, baselines, dependencies, executable code and symbols intact."""
    filesystem_free_before = shutil.disk_usage(ROOT).free
    evidence = ROOT / "crates/staged-math/docs/qualification/foundation/report.json"
    report = json.loads(evidence.read_text())
    assert report["all_commands_passed"], "retain failed builds for diagnosis"
    for name, expected in report["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    environment.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    executables = set()
    variants = [(features, False) for features in ["", "deferred", "scalar-cpu", "tensor", "cpu"]]
    gpu_evidence = evidence.parents[1] / "gpu-foundation"
    if (gpu_evidence / "latest.json").exists():
        gpu_report = json.loads((gpu_evidence / json.loads((gpu_evidence / "latest.json").read_text())["report"]).read_text())
        assert gpu_report["all_commands_passed"] and gpu_report["source_unchanged_during_run"]
        for name, expected in gpu_report["source_sha256"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
        variants += [("cuda", False), ("cuda", True)]
    for features, release in variants:
        command = ["cargo", "+1.97.0", "test", "--offline", "--no-run", "--message-format=json",
                   "-p", "staged-math-consumer", "-j", "2"]
        if not release:
            command += ["-p", "staged-math"]
        if features:
            command += ["--features", f"staged-math-consumer/{features}"]
        if release:
            command += ["--release", "--test", "gpu"]
        output = subprocess.check_output(command, cwd=ROOT, env=environment, text=True)
        for line in output.splitlines():
            entry = json.loads(line)
            if entry.get("reason") == "compiler-artifact" and entry.get("executable"):
                package = entry["package_id"]
                if "/crates/staged-math#" in package or "/tests/staged-math-consumer#" in package:
                    executables.add(Path(entry["executable"]).resolve())
    strip = shutil.which("strip")
    records = []
    if strip:
        for path in sorted(executables):
            assert path.is_relative_to(ROOT / "target/staged-build"), path
            before = path.stat()
            subprocess.run([strip, "--strip-debug", str(path)], check=True)
            subprocess.run([str(path), "--list"], stdout=subprocess.DEVNULL, check=True)
            after = path.stat()
            records.append({"path": str(path.relative_to(ROOT)),
                            "logical_bytes_before": before.st_size,
                            "logical_bytes_after": after.st_size,
                            "allocated_bytes_before": before.st_blocks * 512,
                            "allocated_bytes_after": after.st_blocks * 512,
                            "test_discovery_after_strip": "pass"})
    result = {"operation": "strip debug sections from successful task test binaries",
              "allocation_metric": "sum of per-file stat.st_blocks differences; shared extents/hard links and other filesystem activity can differ from net filesystem free space",
              "filesystem_free_bytes_before": filesystem_free_before,
              "filesystem_free_bytes_after": shutil.disk_usage(ROOT).free,
              "files": records,
              "logical_bytes_reclaimed": sum(item["logical_bytes_before"] - item["logical_bytes_after"] for item in records),
              "allocated_bytes_reclaimed": sum(item["allocated_bytes_before"] - item["allocated_bytes_after"] for item in records)}
    result["net_filesystem_free_bytes_change"] = result["filesystem_free_bytes_after"] - filesystem_free_before
    (evidence.parent / "cleanup.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
