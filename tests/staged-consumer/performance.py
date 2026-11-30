#!/usr/bin/env python3
"""Run the explicitly requested release binary and retain reproducible evidence.

This script does not build, regenerate numerical baselines, set runtime-global tuning,
change process affinity, or discard timing samples. It refuses to overwrite an
existing report directory. Build with the command documented in PERFORMANCE.md.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    """Capture a read-only provenance command, retaining any unavailable reason."""
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def read(path):
    """Read optional Linux machine metadata without inventing missing values."""
    try:
        return Path(path).read_text()
    except OSError as error:
        return f"unavailable: {error}"


def sha(path):
    """Return the content identity of a real file, independent of its timestamp."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files():
    """Hash executable Rust sources and all relevant resolved build contracts."""
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", Path(__file__)]
    for prefix in ["src", "crates/staged-compute", "tests/staged-consumer", "vendor/cubecl-cpu"]:
        base = ROOT / prefix
        paths.extend(base.rglob("*.rs"))
        paths.extend(base.rglob("Cargo.toml"))
    for name in ["PATCH.md", "LICENSE-MIT", "LICENSE-APACHE", ".cargo_vcs_info.json"]:
        path = ROOT / "vendor/cubecl-cpu" / name
        if path.exists():
            paths.append(path)
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(paths))}


def machine():
    """Record resources without changing governors, affinity or other processes."""
    cgroup = read("/proc/self/cgroup")
    group_path = cgroup.strip().split(":", 2)[-1]
    quota = {}
    for base in [Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/unified")]:
        leaf = base / group_path.lstrip("/")
        for parent in [leaf, *leaf.parents]:
            if not parent.is_relative_to(base):
                break
            candidate = parent / "cpu.max"
            if candidate.exists():
                quota[str(candidate)] = read(candidate)
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "lscpu": command("lscpu"),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cgroup": cgroup,
        "cpu_quotas": quota,
        "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "loadavg": read("/proc/loadavg"),
        "memory": read("/proc/meminfo"),
    }


def main():
    """Execute one bounded run and save raw output and machine/source envelope."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="explicitly execute performance measurements")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/staged-build/release/staged-performance")
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory; never overwritten")
    parser.add_argument("--units", type=int, help="optional CubeCL launch unit limit within the unchanged CPU grant")
    args = parser.parse_args()
    if not args.run:
        parser.error("execution requires --run")
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    backend_arguments = [] if args.units is None else ["--units", str(args.units)]
    provenance = {
        "format": "staged.cpu-performance-provenance.v2",
        "git_head": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--short"),
        "sources_sha256": source_files(),
        "binary_sha256": sha(binary),
        "commands": [[str(binary), "--run", *backend_arguments], [str(binary), "--run", "--native-only"]],
        "build_command": "CARGO_HOME=$PWD/target/staged-cargo-home CARGO_TARGET_DIR=$PWD/target/staged-build cargo +1.97.0 build --offline --release -p staged-consumer --features performance --bin staged-performance -j 2",
        "profile": {"opt_level": 3, "lto": "fat", "codegen_units": 1, "fast_math": False},
        "rustc": command("rustc", "+1.97.0", "-vV"),
        "baseline_manifest_sha256": sha(ROOT / "tests/migration/baselines/manifest.json"),
        "relevant_environment": {key: value for key, value in os.environ.items()
                                 if key.startswith(("CUBECL_", "RUSTFLAGS", "RAYON_"))},
        "before": machine(),
    }
    codes = []
    for mode, arguments in [("backend", backend_arguments), ("native", ["--native-only"])]:
        with (output / f"{mode}.json").open("w") as stdout, (output / f"{mode}.log").open("w") as stderr:
            result = subprocess.run([str(binary), "--run", *arguments], cwd=ROOT,
                                    stdout=stdout, stderr=stderr, check=False)
        codes.append(result.returncode)
        if result.returncode:
            break
    provenance["returncodes"] = codes
    provenance["after"] = machine()
    for path in sorted(output.iterdir()):
        provenance[path.name + "_sha256"] = sha(path)
    if codes == [0, 0]:
        report = json.loads((output / "backend.json").read_text())
        native = json.loads((output / "native.json").read_text())
        assert report["cpu_capacity"] == native["cpu_capacity"]
        assert [case["name"] for case in report["cases"]] == [case["name"] for case in native["cases"]]
        provenance["cases"] = len(report["cases"])
        provenance["exact_checks"] = sum(case["exact_checks"] for case in report["cases"] + native["cases"])
        provenance["source_unchanged_during_run"] = source_files() == provenance["sources_sha256"]
        assert provenance["source_unchanged_during_run"]
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"CPU qualification exits={codes}; evidence: {output}")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
