#!/usr/bin/env python3
"""Explicit real-device ownership/coherence checkpoint; no absent-device skips."""
from pathlib import Path
import datetime
import gzip
import hashlib
import json
import os
import re
import subprocess
import tarfile

from qualify_algebra import ROOT, digest, text_digest


def main():
    """Retain hardware, source and actual f32/f64 device results independently."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evidence = ROOT / "crates/staged-math/docs/qualification/algebra-gpu" / stamp
    evidence.mkdir(parents=True)
    environment = os.environ.copy()
    environment.update(CARGO_HOME=str(ROOT / "target/staged-cargo-home"),
                       CARGO_TARGET_DIR=str(ROOT / "target/staged-build"))
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    for folder in ["crates/staged-compute", "crates/staged-math", "tests/staged-math-consumer"]:
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                     and "qualification" not in path.parts and "__pycache__" not in path.parts
                     and not path.name.endswith(".gz"))
    paths = sorted(set(paths))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    with tarfile.open(evidence / "sources.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    hardware = subprocess.run(["nvidia-smi"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (evidence / "hardware.txt").write_text(hardware.stdout)
    command = ["cargo", "+1.97.0", "test", "--offline", "-p", "staged-math-consumer",
               "--features", "cuda,sparse", "--test", "gpu", "--", "--ignored"]
    result = subprocess.run(command, cwd=ROOT, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (evidence / "gpu.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
    counts = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", result.stdout)
    report = {"format": "staged-math.algebra-gpu-checkpoint.v1", "command": command,
              "exit_code": result.returncode, "hardware_exit_code": hardware.returncode,
              "passed": sum(int(count[0]) for count in counts),
              "failed": sum(int(count[1]) for count in counts),
              "ignored": sum(int(count[2]) for count in counts),
              "source_sha256": hashes,
              "source_unchanged_during_run": all(digest(ROOT / name) == sha for name, sha in hashes.items()),
              "scope": "actual f32/f64 mixed GPU addition beside independent CPU-only primitives and sparse indexed owners, selected writes/observations, rejected-write preservation, independent copies, CPU arithmetic, coherent GPU writeback and selected self-describing encoded restoration; no GPU multiplication kernel claim"}
    report["all_passed"] = result.returncode == hardware.returncode == report["failed"] == report["ignored"] == 0 and report["passed"] == 2 and report["source_unchanged_during_run"]
    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(result.stdout, flush=True)
    print(evidence / "report.json", flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)
    artifacts = subprocess.check_output(command[:command.index("--")] + ["--no-run", "--message-format=json"], cwd=ROOT, env=environment, text=True)
    cleanup = []
    for line in artifacts.splitlines():
        artifact = json.loads(line)
        if artifact.get("reason") != "compiler-artifact" or not artifact.get("executable"):
            continue
        executable = Path(artifact["executable"]).resolve()
        assert executable.is_relative_to(ROOT / "target/staged-build")
        before = executable.stat().st_size
        code = text_digest(executable)
        subprocess.run(["strip", "--strip-debug", str(executable)], check=True)
        assert text_digest(executable) == code
        subprocess.run([str(executable), "--list"], check=True, stdout=subprocess.DEVNULL)
        cleanup.append({"path": str(executable.relative_to(ROOT)), "bytes_before": before,
                        "bytes_after": executable.stat().st_size, "text_sha256": code})
    (evidence / "cleanup.json").write_text(json.dumps({"files": cleanup}, indent=2) + "\n")
    (evidence.parent / "latest.json").write_text(json.dumps({"report": str((evidence / "report.json").relative_to(evidence.parent)), "scope": report["scope"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
