#!/usr/bin/env python3
"""Compare current PiP with stored exact results by default.

--rebuild-baseline retains the historical independently built old/new audit.
Routine regression checks never build or execute historical source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

BASELINE = "9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e"


def command(args: list[str], *, cwd: Path, env: dict[str, str]) -> str:
    return subprocess.check_output(args, cwd=cwd, env=env, text=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", default="1.97.0")
    parser.add_argument("--keep-builds", action="store_true", help="retain regenerable probe targets")
    parser.add_argument("--rebuild-baseline", action="store_true", help="explicit historical old/new audit instead of stored results")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if not args.rebuild_baseline:
        from frozen import check_core
        check_core(root, args.toolchain, args.keep_builds)
        return
    output = root / "target" / "migration"
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # Isolate Cargo's generated artifacts while retaining the locked source inputs.
    baseline = output / "baseline-source"
    baseline.mkdir(exist_ok=True)
    archive = output / "baseline.tar"
    subprocess.run(["git", "archive", "--format=tar", f"--output={archive}", BASELINE], cwd=root, check=True)
    with tarfile.open(archive) as source:
        source.extractall(baseline, filter="data")
    archive.unlink()
    records = {}
    for label, dependency in [("baseline", baseline), ("candidate", root)]:
        project = output / f"probe-{label}"
        (project / "src").mkdir(parents=True, exist_ok=True)
        manifest = (
            '[package]\nname = "pip-migration-probe"\nversion = "0.0.0"\nedition = "2024"\n'
            '[workspace]\n[dependencies]\n'
            f'physics_in_parallel = {{ path = {json.dumps(str(dependency))} }}\n'
            'serde_json = "=1.0.154"\nrayon = "=1.12.0"\n'
            '[profile.release]\nopt-level = 3\nlto = "fat"\ncodegen-units = 1\n'
        )
        (project / "Cargo.toml").write_text(manifest)
        (project / "src" / "main.rs").write_bytes((root / "tests" / "migration" / "probe.rs").read_bytes())
        # Bootstrap the small probe entry from the frozen dependency lock, then
        # require the resulting lock for the actual build. Both runners resolve
        # the same dependency graph; candidate development cannot update it.
        (project / "Cargo.lock").write_bytes((baseline / "Cargo.lock").read_bytes())
        command(["cargo", f"+{args.toolchain}", "metadata", "--offline", "--format-version", "1"], cwd=project, env=env)
        command(["cargo", f"+{args.toolchain}", "build", "--release", "--offline", "--locked"], cwd=project, env=env)
        binary = project / "target" / "release" / "pip-migration-probe"
        records[label] = {}
        for workers in [1, 4]:
            text = command([str(binary), str(workers)], cwd=project, env=env)
            (output / f"{label}-{workers}.json").write_text(text)
            records[label][workers] = json.loads(text)
    for workers in [1, 4]:
        old, new = records["baseline"][workers], records["candidate"][workers]
        mismatches = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
        if mismatches:
            raise SystemExit(f"FAIL workers={workers}: differing records {mismatches}")
        print(f"BASELINE PASS workers={workers} records={len(old)} exact=true")
    summary = {
        "baseline": BASELINE,
        "candidate": command(["git", "rev-parse", "HEAD"], cwd=root, env=env).strip(),
        "candidate_dirty": bool(command(["git", "status", "--porcelain"], cwd=root, env=env)),
        "probe_sha256": hashlib.sha256((root / "tests" / "migration" / "probe.rs").read_bytes()).hexdigest(),
        "lock_sha256": hashlib.sha256((output / "probe-baseline" / "Cargo.lock").read_bytes()).hexdigest(),
        "toolchain": command(["rustc", f"+{args.toolchain}", "--version", "--verbose"], cwd=root, env=env),
        "workers": [1, 4], "records": len(records["baseline"][1]), "exact": True,
    }
    if (output / "probe-baseline" / "Cargo.lock").read_bytes() != (output / "probe-candidate" / "Cargo.lock").read_bytes():
        raise SystemExit("FAIL: baseline and candidate probe dependency locks differ")
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not args.keep_builds:
        for label in ["baseline", "candidate"]:
            shutil.rmtree(output / f"probe-{label}" / "target")


if __name__ == "__main__":
    main()
