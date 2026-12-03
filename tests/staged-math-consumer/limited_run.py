#!/usr/bin/env python3
"""Run one sequential qualification job under a verified CPU/RAM fraction."""
from pathlib import Path
import argparse
import datetime
import json
import os
import subprocess
import sys


def memory_bytes():
    """Read physical RAM without counting reclaimable cache as additional capacity."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot determine physical memory; refusing uncapped execution")


def cgroup_directory():
    """Locate this process's actual cgroup-v2 scope for enforcement verification."""
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            path = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
            if (path / "cpu.max").is_file():
                return path
    raise RuntimeError("Cannot verify the task scope; refusing uncapped execution")


def inside(record, command):
    """Verify kernel limits before starting the child; retain peak use after it exits."""
    data = json.loads(record.read_text())
    scope = cgroup_directory()
    quota, period = (scope / "cpu.max").read_text().split()
    maximum = (scope / "memory.max").read_text().strip()
    if quota == "max" or maximum == "max":
        raise RuntimeError("Resource caps were not applied; refusing uncapped execution")
    fraction = data["resource_fraction"]
    if int(quota) / int(period) > fraction * data["visible_cpu_count"]:
        raise RuntimeError("CPU cap exceeds the requested ceiling")
    if int(maximum) > fraction * data["physical_memory_bytes"]:
        raise RuntimeError("Memory cap exceeds the requested ceiling")
    if set(os.sched_getaffinity(0)) != set(data["allowed_cpus"]):
        raise RuntimeError("CPU affinity differs from the requested task scope")
    data["verified"] = {"cpu.max": [int(quota), int(period)],
                        "memory.max": int(maximum), "cgroup": str(scope)}
    record.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Verified limits: {int(quota) / int(period):g} CPU equivalents; "
          f"{int(maximum) / 2**30:.2f} GiB RAM", flush=True)
    environment = os.environ.copy()
    environment["CARGO_BUILD_JOBS"] = "1"
    result = subprocess.run(command, env=environment)
    data["exit_code"] = result.returncode
    data["usage"] = {name: (scope / name).read_text().strip()
                     for name in ["cpu.stat", "memory.peak", "memory.events"]}
    record.write_text(json.dumps(data, indent=2) + "\n")
    return result.returncode


def main():
    """Create only a transient scope; never fall back to an uncapped command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.30,
                        help="Maximum fraction of CPU/RAM (default: authorized 30%%)")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 < args.fraction <= 0.30:
        parser.error("The requested fraction must be positive and at most the authorized 30%")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    assert command, "Supply a command after --"
    record = args.record.resolve()
    if args.inside:
        raise SystemExit(inside(record, command))
    visible = sorted(os.sched_getaffinity(0))
    allowed = visible[:max(1, int(len(visible) * args.fraction))]
    cpu_equivalents = min(len(allowed), args.fraction * len(visible))
    memory = min(8 * 2**30, int(args.fraction * memory_bytes()))
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({
        "policy": "one active task job; verified physical CPU/RAM ceiling; record actual mixed placement",
        "resource_fraction": args.fraction,
        "command": command, "visible_cpu_count": len(visible),
        "physical_memory_bytes": memory_bytes(), "allowed_cpus": allowed,
        "cpu_equivalents": cpu_equivalents, "memory_limit_bytes": memory,
    }, indent=2) + "\n")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    scoped = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
              "--unit=codex-staged-math-" + stamp,
              "-p", f"CPUQuota={cpu_equivalents * 100:g}%",
              "-p", f"MemoryMax={memory}", "-p", f"MemoryHigh={memory * 7 // 8}",
              "--", "taskset", "-c", ",".join(map(str, allowed)),
              sys.executable, str(Path(__file__).resolve()),
              "--inside", "--record", str(record), "--", *command]
    raise SystemExit(subprocess.run(scoped).returncode)


if __name__ == "__main__":
    main()
