#!/usr/bin/env python3
"""Bounded CPU algebra checkpoint; serial linking keeps disposable artifacts small."""
from pathlib import Path
import datetime
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    """Hash retained source without modifying any numerical reference."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_digest(path):
    """Read the executable code section directly, without rewriting the ELF file."""
    sections = subprocess.check_output(["readelf", "-SW", str(path)], text=True)
    match = re.search(r"\[\s*\d+\]\s+\.text\s+\S+\s+\S+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)", sections)
    assert match, path
    with path.open("rb") as binary:
        binary.seek(int(match[1], 16))
        return hashlib.sha256(binary.read(int(match[2], 16))).hexdigest()


def allocated_sections(path):
    """Fingerprint every loaded code/data section and address before artifact cleanup."""
    lines = subprocess.check_output(["readelf", "-SW", str(path)], text=True)
    records = []
    with path.open("rb") as binary:
        for line in lines.splitlines():
            match = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S+\s+(\S+)", line)
            if not match or "A" not in match[6]:
                continue
            name, kind, address, offset, length, flags = match.groups()
            binary.seek(int(offset, 16))
            data = binary.read(int(length, 16)) if kind != "NOBITS" else b""
            records.append({"section": name, "address": address, "size": length,
                            "sha256": hashlib.sha256(data).hexdigest()})
    return records


def strip_test_metadata(executable):
    """Keep all allocated sections and test discovery unchanged while removing disposable symbols."""
    assert executable.resolve().is_relative_to(ROOT / "target/staged-build/debug"), executable
    before = executable.stat().st_size
    sections = allocated_sections(executable)
    listing = subprocess.check_output([str(executable), "--list"])
    code = text_digest(executable)
    subprocess.run(["strip", "--strip-unneeded", str(executable)], check=True)
    assert allocated_sections(executable) == sections, executable
    assert subprocess.check_output([str(executable), "--list"]) == listing, executable
    return {"path": str(executable.relative_to(ROOT)), "bytes_before": before,
            "bytes_after": executable.stat().st_size, "text_sha256": code,
            "allocated_sections": sections,
            "test_listing_sha256": hashlib.sha256(listing).hexdigest()}


def prune_test_incremental(suite):
    """Remove completed test-only incremental objects, keeping serial qualification bounded."""
    assert re.fullmatch(r"[a-z_]+", suite), suite
    directory = ROOT / "target/staged-build/debug/incremental"
    removed = []
    for path in directory.glob(suite + "-*"):
        assert path.is_dir() and path.resolve().is_relative_to(directory.resolve()), path
        size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        shutil.rmtree(path)
        removed.append({"path": str(path.relative_to(ROOT)), "bytes_removed": size})
    return removed


def main():
    """Run each external consumer suite before stripping only its debug sections."""
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evidence = ROOT / "crates/staged-math/docs/qualification/algebra" / timestamp
    evidence.mkdir(parents=True)
    environment = os.environ.copy()
    environment.update(CARGO_HOME=str(ROOT / "target/staged-cargo-home"),
                       CARGO_TARGET_DIR=str(ROOT / "target/staged-build"))
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    paths.extend(ROOT / path for path in [
        "docs/STAGED-MATH-PIP-API-MAP.md", "docs/STAGED-MATH-RESOURCE-BUDGET.md",
        "tests/migration/audit_math_surface.py",
        "src/math/tensor/universal.rs", "src/math/tensor/universal_matrix.rs",
        "src/math/tensor/universal_vector_list.rs", "src/math/tensor/rank_2/matrix/generic.rs",
        "src/math/tensor/rank_2/matrix/structured.rs", "src/math/tensor/rank_n/dense_rand.rs",
        "src/advanced.rs",
        "tests/staged-consumer/Cargo.toml", "tests/staged-consumer/src/workflow.rs",
        "tests/staged-consumer/src/workflow/math.rs", "tests/staged-consumer/src/workflow/unit.rs",
        "tests/staged-consumer/tests/workflow.rs", "tests/staged-consumer/src/bin/staged-workflow.rs",
    ])
    for folder in ["crates/staged-compute", "crates/staged-math", "vendor/cubecl-cpu", "tests/staged-math-consumer"]:
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                     and "qualification" not in path.parts and "__pycache__" not in path.parts
                     and not path.name.endswith(".gz"))
    paths = sorted(set(paths))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    with tarfile.open(evidence / "sources.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    cargo = ["cargo", "+1.97.0"]
    cpu_features = "algorithms,structures,formulations,transforms,random-streams,serde,sparse,performance"
    math_features = "algorithms,structures,formulations,transforms,random-streams,cpu,serde,sparse"
    suites = sorted((ROOT / "tests/staged-math-consumer/tests").glob("*.rs"))
    commands = [
        ("frozen-before", ["python3", "tests/migration/frozen.py", "--verify-only"], None),
        ("format", cargo + ["fmt", "-p", "staged-compute", "-p", "staged-math", "-p", "staged-math-consumer", "--check"], None),
        ("clippy", cargo + ["clippy", "--offline", "-p", "staged-math-consumer", "--features", cpu_features, "--all-targets", "--", "-D", "warnings"], None),
        ("inner-product-benchmark-clippy", cargo + ["clippy", "--offline", "-p", "staged-math-consumer", "--features", "native-crates,serde", "--example", "inner_product_performance", "--", "-D", "warnings"], None),
        ("packed-benchmark-clippy", cargo + ["clippy", "--offline", "-p", "staged-math-consumer", "--features", "performance,serde", "--example", "packed_performance", "--", "-D", "warnings"], None),
        ("compact-reduction-benchmark-clippy", cargo + ["clippy", "--offline", "-p", "staged-math-consumer", "--features", "native-crates,serde,algorithms", "--example", "compact_reduction_performance", "--", "-D", "warnings"], None),
        ("structured-benchmark-clippy", cargo + ["clippy", "--offline", "-p", "staged-math-consumer", "--features", "native-crates,serde,algorithms", "--example", "structured_performance", "--", "-D", "warnings"], None),
        ("tensor-definitions-independent", cargo + ["clippy", "--offline", "-p", "staged-math", "--no-default-features", "--features", "tensor", "--", "-D", "warnings"], None),
        ("algorithm-definitions-independent", cargo + ["clippy", "--offline", "-p", "staged-math", "--no-default-features", "--features", "algorithms", "--", "-D", "warnings"], None),
        ("sparse-definitions-independent", cargo + ["clippy", "--offline", "-p", "staged-math", "--no-default-features", "--features", "sparse", "--", "-D", "warnings"], None),
        ("deferred-independent", cargo + ["clippy", "--offline", "-p", "staged-math", "--no-default-features", "--features", "deferred", "--", "-D", "warnings"], None),
        ("boundaries", ["python3", "tests/staged-math-consumer/check_boundaries.py"], None),
        ("legacy-api-map", ["python3", "tests/migration/audit_math_surface.py"], None),
        ("public-docs", cargo + ["doc", "--offline", "-p", "staged-math", "--all-features", "--no-deps", "-j", "1"], None),
        ("public-api-documentation", ["python3", "tests/staged-math-consumer/audit_public_api.py"], None),
        ("library-proofs", cargo + ["test", "--offline", "-p", "staged-math", "--features", math_features, "--lib", "-j", "1"], "staged_math"),
        ("frozen", ["python3", "tests/migration/frozen.py", "--verify-only"], None),
    ]
    for feature in ["structures", "formulations", "transforms", "random-streams", "structures,serde"]:
        commands.append((feature.replace(",", "-") + "-definitions-independent", cargo + ["clippy", "--offline", "-p", "staged-math", "--no-default-features", "--features", feature, "--", "-D", "warnings"], None))
    commands.append(("cuda-compile", cargo + ["clippy", "--offline", "-p", "staged-math", "--all-features", "--", "-D", "warnings"], None))
    commands.append(("scientific-benchmark-clippy", cargo + ["clippy", "--offline", "-p", "staged-math-consumer", "--features", cpu_features, "--example", "scientific_tool_performance", "--", "-D", "warnings"], None))
    for path in suites:
        command = cargo + ["test", "--offline", "-p", "staged-math-consumer", "--features", cpu_features, "--test", path.stem, "-j", "1"]
        commands.append((path.stem, command, path.stem))
    commands.append(("compact-reductions-without-sparse", cargo + ["test", "--offline", "-p", "staged-math-consumer", "--no-default-features", "--features", "cpu", "--test", "compact_reductions", "-j", "1"], "compact_reductions"))
    commands.append(("packed-without-sparse", cargo + ["test", "--offline", "-p", "staged-math-consumer", "--no-default-features", "--features", "cpu", "--test", "packed", "-j", "1"], "packed"))
    commands.append(("scalar-only-cpu", cargo + ["test", "--offline", "-p", "staged-math-consumer", "--no-default-features", "--features", "scalar-cpu", "--test", "scalar_deferred", "-j", "1"], "scalar_deferred"))
    commands.append(("scalar-only-sources", cargo + ["test", "--offline", "-p", "staged-math-consumer", "--no-default-features", "--features", "scalar-cpu", "--test", "scalar_sources", "-j", "1"], "scalar_sources"))
    commands.append(("serde-definitions-independent", cargo + ["clippy", "--offline", "-p", "staged-math", "--no-default-features", "--features", "serde", "--", "-D", "warnings"], None))
    commands.append(("documentation", cargo + ["test", "--offline", "-p", "staged-math", "--features", math_features, "--doc", "-j", "1"], None))
    commands.append(("scalar-documentation", cargo + ["test", "--offline", "-p", "staged-math", "--no-default-features", "--doc", "-j", "1"], None))
    commands.append(("math-workflow-clippy", cargo + ["clippy", "--offline", "-p", "staged-consumer", "--features", "math-workflow", "--all-targets", "--", "-D", "warnings"], None))
    commands.append(("math-workflow", cargo + ["test", "--offline", "-p", "staged-consumer", "--features", "math-workflow", "--test", "workflow", "mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror", "-j", "1", "--", "--exact"], "workflow"))
    for suite in ["categorical", "coordinates", "formulations", "fourier", "random_streams", "scientific_tools", "spatial"]:
        commands.append((suite + "-cpu-with-cuda", cargo + ["test", "--offline", "-p", "staged-math-consumer", "--features", cpu_features + ",cuda", "--test", suite, "-j", "1"], suite))
    commands.append(("frozen-after", ["python3", "tests/migration/frozen.py", "--verify-only"], None))
    results, cleanup, incremental_cleanup = [], [], []
    free_before = shutil.disk_usage(ROOT).free
    baseline_before = digest(ROOT / "tests/migration/baselines/manifest.json")
    for name, command, suite in commands:
        start = time.monotonic()
        result = subprocess.run(command, env=environment, cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (evidence / f"{name}.log.gz").write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
        counts = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", result.stdout)
        entry = {"name": name, "command": command, "exit_code": result.returncode,
                 "seconds": time.monotonic() - start,
                 "passed": sum(int(count[0]) for count in counts),
                 "failed": sum(int(count[1]) for count in counts),
                 "ignored": sum(int(count[2]) for count in counts)}
        results.append(entry)
        print(f"{name}: {'PASS' if result.returncode == 0 else 'FAIL'} ({entry['passed']} tests)", flush=True)
        report = {"format": "staged-math.dense-algebra-checkpoint.v1", "commands": results,
                  "all_passed": len(results) == len(commands) and all(item["exit_code"] == 0 for item in results),
                  "source_sha256": hashes,
                  "source_unchanged_during_run": all(digest(ROOT / path) == sha for path, sha in hashes.items()),
                  "baseline_manifest_before": baseline_before,
                  "baseline_manifest_after": digest(ROOT / "tests/migration/baselines/manifest.json"),
                  "scope": "finite declared scalar/tensor/matrix/linear-algebra, structures, random/sampling, Fourier and field API on CPU; independent layers, executable documentation, ownership/restoration and Workflow; CUDA compilation and CPU execution with CUDA enabled; performance/downstream comparisons separate; no GPU device execution or universal mathematical coverage"}
        (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print(result.stdout, flush=True)
            break
        if suite:
            artifact_command = command[:command.index("--")] if "--" in command else command
            artifacts = subprocess.check_output(artifact_command + ["--no-run", "--message-format=json"], cwd=ROOT, env=environment, text=True)
            for line in artifacts.splitlines():
                artifact = json.loads(line)
                if artifact.get("reason") != "compiler-artifact" or not artifact.get("executable") or not artifact.get("profile", {}).get("test"):
                    continue
                executable = Path(artifact["executable"]).resolve()
                assert executable.is_relative_to(ROOT / "target/staged-build"), executable
                cleanup.append(strip_test_metadata(executable))
            incremental_cleanup.extend(prune_test_incremental(suite))
    (evidence / "cleanup.json").write_text(json.dumps({"files": cleanup, "incremental_cleanup": incremental_cleanup,
        "net_filesystem_free_change": shutil.disk_usage(ROOT).free - free_before,
        "bytes_stripped": sum(item["bytes_before"] - item["bytes_after"] for item in cleanup),
        "preserved": "sources, references, samples, reports, dependency archives and executable code"}, indent=2) + "\n")
    (evidence / "rustc.txt").write_text(subprocess.check_output(["rustc", "+1.97.0", "-Vv"], text=True))
    if report["all_passed"] and report["source_unchanged_during_run"]:
        (evidence.parent / "latest.json").write_text(json.dumps({"report":str((evidence / "report.json").relative_to(evidence.parent)),"scope":report["scope"]},indent=2)+"\n")
    print(evidence / "report.json", flush=True)
    if not report["all_passed"] or not report["source_unchanged_during_run"] or report["baseline_manifest_before"] != report["baseline_manifest_after"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
