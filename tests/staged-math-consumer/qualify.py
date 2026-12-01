#!/usr/bin/env python3
"""Run the bounded public API, native scalar and first dense CPU qualification."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "crates/staged-math/docs/qualification/foundation"


def digest(path):
    """Fingerprint source or retained expected results without rewriting them."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Record real command outcomes, preserving failures rather than inventing passes."""
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    environment.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    cargo = ["cargo", "+1.97.0"]
    packages = ["-p", "staged-math", "-p", "staged-math-consumer"]
    commands = [
        ("format", cargo + ["fmt"] + packages + ["--check"]),
        ("boundaries", ["python3", "tests/staged-math-consumer/check_boundaries.py"]),
        ("scalar-only", cargo + ["test"] + packages + ["--offline", "--no-default-features", "-j", "2"]),
        ("scalar-definitions", cargo + ["test"] + packages + ["--offline", "--features", "staged-math-consumer/deferred", "-j", "2"]),
        ("scalar-cpu", cargo + ["test"] + packages + ["--offline", "--features", "staged-math-consumer/scalar-cpu", "-j", "2"]),
        ("scalar-cpu-clippy", cargo + ["clippy"] + packages + ["--offline", "--features", "staged-math-consumer/scalar-cpu", "--all-targets", "--", "-D", "warnings"]),
        ("definitions", cargo + ["test"] + packages + ["--offline", "--features", "staged-math-consumer/tensor", "-j", "2"]),
        ("cpu-consumer", cargo + ["test"] + packages + ["--offline", "--features", "staged-math-consumer/cpu", "-j", "2"]),
        ("clippy", cargo + ["clippy"] + packages + ["--offline", "--features", "staged-math-consumer/cpu,staged-math-consumer/performance", "--all-targets", "--", "-D", "warnings"]),
        ("native-crates-clippy", cargo + ["clippy", "--offline", "--locked", "-p", "staged-math-consumer", "--features", "native-crates", "--example", "native_crates_performance", "--", "-D", "warnings"]),
        ("retained-performance-evidence", ["python3", "tests/staged-math-consumer/verify_evidence.py"]),
        ("frozen-assets", ["python3", "tests/migration/frozen.py", "--verify-only"]),
    ]
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    before = digest(ROOT / "tests/migration/baselines/manifest.json")
    results = []
    for name, command in commands:
        started = time.monotonic()
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        log = result.stdout.encode()
        (EVIDENCE / f"{name}.log.gz").write_bytes(gzip.compress(log, mtime=0))
        counts = [tuple(map(int, match)) for match in re.findall(
            r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", result.stdout)]
        entry = {"name": name, "command": command, "exit_code": result.returncode,
                 "seconds": round(time.monotonic() - started, 4),
                 "passed": sum(count[0] for count in counts),
                 "failed": sum(count[1] for count in counts),
                 "ignored": sum(count[2] for count in counts),
                 "log_sha256": hashlib.sha256(log).hexdigest()}
        results.append(entry)
        print(f"{name}: {'PASS' if result.returncode == 0 else 'FAIL'} ({entry['seconds']:.2f}s)", flush=True)
        if result.returncode:
            print(result.stdout, flush=True)
            break
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    for folder in [ROOT / "crates/staged-math", ROOT / "tests/staged-math-consumer"]:
        paths += [path for path in folder.rglob("*") if path.is_file() and
                  "qualification" not in path.parts and "__pycache__" not in path.parts]
    after = digest(ROOT / "tests/migration/baselines/manifest.json")
    report = {"format": "staged-math.foundation.v1", "results": results,
              "all_commands_passed": len(results) == len(commands) and all(result["exit_code"] == 0 for result in results),
              "baseline_manifest_before": before, "baseline_manifest_after": after,
              "baseline_manifest_unchanged": before == after,
              "rustc": subprocess.check_output(["rustc", "+1.97.0", "-Vv"], text=True),
              "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sorted(set(paths))},
              "scope": "native scalar and typed dense CPU foundation; not GPU, full math, performance or downstream qualification"}
    (EVIDENCE / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["all_commands_passed"] or not report["baseline_manifest_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
