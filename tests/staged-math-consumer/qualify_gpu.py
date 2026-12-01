#!/usr/bin/env python3
"""Retain real-device math, compute coherence and public mixed-mode evidence."""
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
EVIDENCE = ROOT / "crates/staged-math/docs/qualification/gpu-foundation"


def main():
    run = EVIDENCE / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    environment.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", Path(__file__).resolve()]
    for folder in ["crates/staged-compute", "crates/staged-math", "tests/staged-math-consumer", "tests/staged-consumer"]:
        paths += list((ROOT / folder / "src").rglob("*.rs"))
        paths += list((ROOT / folder / "tests").rglob("*.rs"))
        paths += [ROOT / folder / "Cargo.toml"]
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(set(paths))}
    with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
        for name in hashes:
            archive.add(ROOT / name, arcname=name)
    cargo = ["cargo", "+1.97.0"]
    commands = [
        ("format", cargo + ["fmt", "-p", "staged-compute", "-p", "staged-math", "-p", "staged-math-consumer", "--check"]),
        ("compute-device", cargo + ["test", "--offline", "-p", "staged-compute", "--features", "cuda", "--lib", "--", "--include-ignored", "--test-threads=1"]),
        ("compute-consumer", cargo + ["test", "--offline", "-p", "staged-consumer", "--features", "cuda", "--test", "gpu", "--", "--test-threads=1"]),
        ("scalar-cuda-build", cargo + ["clippy", "--offline", "-p", "staged-math", "--features", "cuda", "--all-targets", "--", "-D", "warnings"]),
        ("math-device", cargo + ["test", "--offline", "-p", "staged-math", "--features", "cuda,tensor", "--lib", "--", "--include-ignored", "--test-threads=1"]),
        ("cpu-consumer-with-cuda", cargo + ["test", "--offline", "-p", "staged-math", "-p", "staged-math-consumer", "--features", "staged-math-consumer/cuda", "-j", "2"]),
        ("math-public-mixed", cargo + ["test", "--offline", "--release", "-j", "2", "-p", "staged-math-consumer", "--features", "cuda", "--test", "gpu", "--", "--include-ignored", "--test-threads=1"]),
        ("cuda-clippy", cargo + ["clippy", "--offline", "-p", "staged-compute", "-p", "staged-math", "-p", "staged-math-consumer", "--features", "staged-math-consumer/cuda,staged-math-consumer/performance", "--all-targets", "--", "-D", "warnings"]),
        ("frozen-assets", ["python3", "tests/migration/frozen.py", "--verify-only"]),
    ]
    results = []
    for name, command in commands:
        started = time.monotonic()
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (run / f"{name}.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
        counts = [tuple(map(int, match)) for match in re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", result.stdout)]
        results.append({"name": name, "command": command, "exit_code": result.returncode, "seconds": time.monotonic()-started,
                        "passed": sum(count[0] for count in counts), "failed": sum(count[1] for count in counts), "ignored": sum(count[2] for count in counts)})
        print(f"{name}: {'PASS' if result.returncode == 0 else 'FAIL'} ({results[-1]['seconds']:.2f}s)", flush=True)
        if result.returncode:
            print(result.stdout, flush=True)
            break
    stable = all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())
    hardware = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    report = {"format": "staged-math.gpu-foundation.v1", "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_sha256": hashes, "source_unchanged_during_run": stable, "results": results,
              "all_commands_passed": hardware.returncode == 0 and len(results) == len(commands) and all(result["exit_code"] == 0 for result in results),
              "hardware": hardware.stdout, "hardware_inventory_exit_code": hardware.returncode,
              "scope": "Real CUDA f32/f64 initialization/addition/ordered summation, memory/failure/coherence and automatic public mixed placement. Kernel tests use disclosed synthetic placement; public tests use the actual conservative model. Not performance, broad algebra or downstream qualification."}
    (run / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    (EVIDENCE / "latest.json").write_text(json.dumps({"report": str((run / "report.json").relative_to(EVIDENCE))}, indent=2)+"\n")
    if not stable or not report["all_commands_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
