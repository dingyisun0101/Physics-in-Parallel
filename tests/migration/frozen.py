#!/usr/bin/env python3
"""Compare current candidates to stored results; never rebuild the old baseline.

--recover-missing reconstructs missing downstream payloads from already-qualified
revisions and accepts them only if their previously recorded hashes match. It
cannot change an expected hash or overwrite an existing payload.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import downstream as audit

ROOT = Path(__file__).resolve().parents[2]
BASELINES = Path(__file__).with_name("baselines")
MANIFEST = BASELINES / "manifest.json"


def read_json(path):
    return json.loads(path.read_text())


def load_manifest():
    manifest = read_json(MANIFEST)
    if manifest["format"] != "pip.frozen-regressions.v1":
        raise RuntimeError("Unsupported baseline manifest")
    return manifest


def first_difference(expected, actual, path="$"):
    if type(expected) is not type(actual):
        return f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}"
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            return f"{path}: missing={sorted(expected.keys()-actual.keys())}, extra={sorted(actual.keys()-expected.keys())}"
        for key in expected:
            difference = first_difference(expected[key], actual[key], f"{path}.{key}")
            if difference:
                return difference
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: expected length {len(expected)}, got {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            difference = first_difference(left, right, f"{path}[{index}]")
            if difference:
                return difference
    elif expected != actual:
        return f"{path}: expected {expected!r}, got {actual!r}"
    return None


def payload(spec):
    data = gzip.decompress((BASELINES / spec["file"]).read_bytes())
    if audit.digest(data) != spec["sha256"]:
        raise RuntimeError(f"Baseline payload changed: {spec['file']}")
    return data


def check_result(value, spec, label):
    actual = audit.canonical(value)
    if audit.digest(actual) != spec["sha256"]:
        difference = first_difference(json.loads(payload(spec)), audit.exact(value))
        raise RuntimeError(f"Exact comparison failed: {label}: {difference}")


def verify_assets(manifest, allow_missing=False):
    specs = [manifest["core"]["result"]]
    for app in manifest["downstream"].values():
        specs.extend(spec for real in app["results"].values() for spec in real.values())
    recoverable = {spec["file"] for app in manifest["downstream"].values()
                   for real in app["results"].values() for spec in real.values()}
    for name, expected in manifest["assets"].items():
        path = BASELINES / name
        if allow_missing and name in recoverable and not path.exists():
            continue
        if audit.digest(path.read_bytes()) != expected["sha256"]:
            raise RuntimeError(f"Baseline asset changed: {name}")
    for spec in specs:
        if allow_missing and not (BASELINES / spec["file"]).exists():
            continue
        payload(spec)


def recover_payload(value, spec, manifest):
    data = audit.canonical(value)
    if audit.digest(data) != spec["sha256"]:
        raise RuntimeError(f"Recovery does not match qualified hash: {spec['file']}")
    destination = BASELINES / spec["file"]
    if destination.exists():
        payload(spec)
        return
    compressed = gzip.compress(data, compresslevel=9, mtime=0)
    # Exclusive creation prevents replacing an existing oracle, even accidentally.
    with destination.open("xb") as output:
        output.write(compressed)
    manifest["assets"][spec["file"]] = {
        "sha256": audit.digest(compressed), "bytes": len(compressed),
        "uncompressed_bytes": len(data),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


def build_environment():
    return dict(os.environ, CARGO_PROFILE_RELEASE_OPT_LEVEL="3",
                CARGO_PROFILE_RELEASE_LTO="fat", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="1",
                CARGO_INCREMENTAL="0")


def source_identity(repo):
    return {"revision": audit.revision(repo),
            "dirty": bool(audit.run(["git", "status", "--porcelain"], repo))}


def copy_working_tree(repo, destination):
    """Include current tracked and nonignored source, without targets or .git."""
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=repo)
    fingerprint = hashlib.sha256()
    for raw in sorted(set(paths.split(b"\0")) - {b""}):
        relative = Path(os.fsdecode(raw))
        source = repo / relative
        if not source.exists() and not source.is_symlink():
            continue  # Deleted tracked files remain deleted in the snapshot.
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            link = os.readlink(source)
            target.symlink_to(link)
            data = os.fsencode(link)
        else:
            shutil.copy2(source, target)
            data = source.read_bytes()
        fingerprint.update(raw + b"\0" + hashlib.sha256(data).digest())
    return fingerprint.hexdigest()


def check_core(root, toolchain="1.97.0", keep_builds=False):
    manifest = load_manifest()
    verify_assets(manifest)
    reference = manifest["core"]
    work = root / "target/frozen-regression/core"
    project = work / "probe"
    (project / "src").mkdir(parents=True, exist_ok=True)
    (project / "Cargo.toml").write_text(
        '[package]\nname="pip-migration-probe"\nversion="0.0.0"\nedition="2024"\n'
        '[workspace]\n[dependencies]\n'
        f'physics_in_parallel={{path={json.dumps(str(root))}}}\n'
        'serde_json="=1.0.154"\nrayon="=1.12.0"\n'
        '[profile.release]\nopt-level=3\nlto="fat"\ncodegen-units=1\n')
    probe = root / "tests/migration/probe.rs"
    (project / "src/main.rs").write_bytes(probe.read_bytes())
    (project / "Cargo.lock").write_bytes((BASELINES / reference["lock"]).read_bytes())
    env = build_environment()
    cargo = ["cargo", f"+{toolchain}"]
    log_path = work / "build.log"
    with log_path.open("w") as log:
        for command in [cargo + ["metadata", "--offline", "--format-version", "1"],
                        cargo + ["build", "--release", "--offline", "--locked"]]:
            subprocess.run(command, cwd=project, env=env, stdout=log, stderr=log, check=True)
    if audit.dependencies(project / "Cargo.lock") != audit.dependencies(BASELINES / reference["lock"]):
        raise RuntimeError("Core external dependency versions/checksums differ from qualified baseline")
    checks = []
    for workers in manifest["workers"]:
        output = audit.run([str(project / "target/release/pip-migration-probe"), str(workers)], project, env)
        (work / f"candidate-{workers}.json").write_text(output)
        result = json.loads(output)
        check_result(result, reference["result"], f"core/{workers} workers")
        checks.append({"workers": workers, "records": len(result), "exact": True})
        print(f"FROZEN PASS core workers={workers} records={len(result)}", flush=True)
    report = {"source": source_identity(root), "toolchain": audit.run(["rustc", f"+{toolchain}", "-Vv"], root),
              "probe_sha256": audit.digest(probe.read_bytes()), "checks": checks,
              "resolved_lock_sha256": audit.digest((project / "Cargo.lock").read_bytes()),
              "external_dependencies_sha256": audit.digest(json.dumps(audit.dependencies(project / "Cargo.lock")).encode()),
              "baseline_manifest_sha256": audit.digest(MANIFEST.read_bytes()), "old_source_built": False}
    (work / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    if not keep_builds:
        shutil.rmtree(project)
    return report


def check_downstream(app, args, manifest):
    reference = manifest["downstream"][app]
    name, _, relpath = audit.REPOS[app]
    repo = ROOT.parent / name
    evidence = ROOT / "target/frozen-regression"
    work = evidence / f"build-{app}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    library, project = work / "Physics-in-Parallel", work / name
    template_path = Path(__file__).with_name(f"downstream-{app}.rs")
    template = template_path.read_text()
    source = {"pip": source_identity(ROOT), "application": source_identity(repo)}
    if args.recover_missing:
        if audit.digest(template.encode()) != reference["template_sha256"]:
            raise RuntimeError("Recovery requires the originally qualified probe")
        audit.archive(ROOT, reference["pip_source"], library)
        audit.archive(repo, reference["source"], project)
        source = {"pip": {"revision": reference["pip_source"], "dirty": False},
                  "application": {"revision": reference["source"], "dirty": False}}
    else:
        source["pip"]["tree_sha256"] = copy_working_tree(ROOT, library)
        source["application"]["tree_sha256"] = copy_working_tree(repo, project)
    (project / "Cargo.lock").write_bytes((BASELINES / reference["lock"]).read_bytes())
    audit.inject(project, app, relpath, template, "new")
    env = build_environment()
    cargo = ["cargo", f"+{args.toolchain}", "--config",
             'patch.crates-io.physics_in_parallel.path="../Physics-in-Parallel"']
    selection = ["--lib"] if app == "omni" else (["--test", "ensemble"] if app == "dses"
                                                    else ["-p", "fandong-core", "--test", "core"])
    print(f"BUILD candidate {app} (old source is not built)", flush=True)
    with (evidence / f"{app}-build.log").open("w") as log:
        proc = subprocess.run(cargo + ["test", "--release", "--offline", "--no-run", "--message-format=json"]
                              + selection, cwd=project, env=env, text=True, stdout=subprocess.PIPE, stderr=log)
    if proc.returncode:
        raise RuntimeError(f"Build failed: {evidence / (app + '-build.log')}")
    deps_hash = audit.digest(json.dumps(audit.dependencies(project / "Cargo.lock")).encode())
    if deps_hash != reference["dependencies_sha256"]:
        raise RuntimeError(f"External dependency versions/checksums changed: {app}")
    executables = [item["executable"] for line in proc.stdout.splitlines()
                   if (item := json.loads(line)).get("reason") == "compiler-artifact"
                   and item.get("executable") and item["profile"]["test"]]
    if len(executables) != 1:
        raise RuntimeError(f"Expected one probe executable, got {executables}")

    def execute(real, workers, mode, index):
        output = evidence / f"{app}-{real}-{workers}-{mode}-{index}.json"
        output.unlink(missing_ok=True)
        test = f"qualification_{real}::downstream_qualification"
        if app == "omni":
            test = "physics::tests::" + test
        runtime = dict(env, RAYON_NUM_THREADS=str(workers), AUDIT_MODE=mode, AUDIT_OUTPUT=str(output))
        command = [executables[0], test, "--exact", "--ignored", "--nocapture"]
        if args.cpus:
            command = ["taskset", "-c", args.cpus] + command
        with (evidence / f"{app}-run.log").open("a") as log:
            subprocess.run(command, cwd=project, env=runtime, stdout=log, stderr=log, check=True)
        return read_json(output)

    def compare_or_recover(value, spec, label):
        if args.recover_missing:
            recover_payload(value, spec, manifest)
        else:
            check_result(value, spec, label)

    checks, timings = [], []
    historical = json.loads(gzip.decompress((BASELINES / "downstream-qualification.json.gz").read_bytes()))
    for workers in manifest["workers"]:
        for real in ["f64", "f32"]:
            specs = reference["results"][real]
            trace = execute(real, workers, "trace", 0)
            compare_or_recover(trace, specs["trace"], f"{app}/{real}/{workers}/trace")
            # Expected traces also check replay and worker invariance across invocations.
            replay = execute(real, workers, "trace", 1)
            compare_or_recover(replay, specs["trace"], f"{app}/{real}/{workers}/replay")
            large = execute(real, workers, "time", 0)
            finals = [{"case": item["case"], "final": item["final"]} for item in large]
            compare_or_recover(finals, specs["final"], f"{app}/{real}/{workers}/large final")
            for case in large:
                old = next(row for row in historical[app]["timings"]
                           if row["case"] == case["case"] and row["workers"] == workers)
                label = "new" if real == "f64" else "f32"
                steps = audit.summary([sample["step_ns"] for sample in case["samples"]])
                timings.append({"case": case["case"], "precision": real, "workers": workers,
                                "setup_ns": audit.summary([s["setup_ns"] for s in case["samples"]]),
                                "step_ns": steps, "historical_step_ns": old[label]["step_ns"],
                                "historical_ratio": steps["median"] / old[label]["step_ns"]["median"]})
            count = sum(len(case["states"]) for case in trace)
            checks.append({"precision": real, "workers": workers, "records": count,
                           "replay": True, "large_final": True, "exact": True})
            print(f"FROZEN PASS {app} {real} workers={workers} states={count} replay=true large=true", flush=True)
    report = {"source": source, "checks": checks, "timings": timings,
              "template_sha256": audit.digest(template.encode()), "dependencies_sha256": deps_hash,
              "old_source_built": False, "recovering_qualified_payloads": args.recover_missing,
              "toolchain": audit.run(["rustc", f"+{args.toolchain}", "-Vv"], ROOT),
              "cpu": audit.run(["lscpu"], ROOT), "affinity": args.cpus,
              "release": historical["release"], "baseline_manifest_sha256": audit.digest(MANIFEST.read_bytes()),
              "timing_policy": "historical comparison only; no timing pass/fail threshold"}
    (evidence / f"{app}-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    if not args.keep_builds:
        shutil.rmtree(work)
        for path in evidence.glob(f"{app}-f*-*-*.json"):
            path.unlink()
        print(f"CLEAN {app}: temporary sources, targets and reproduced raw records removed", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", nargs="+", choices=audit.REPOS, default=list(audit.REPOS))
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--skip-core", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="verify stored payloads without Cargo")
    parser.add_argument("--recover-missing", action="store_true", help="recover missing payloads from qualified revisions; cannot update hashes")
    parser.add_argument("--toolchain", default="1.97.0")
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--keep-builds", action="store_true")
    args = parser.parse_args()
    if args.core_only and args.skip_core:
        parser.error("--core-only and --skip-core are mutually exclusive")
    if args.verify_only and args.recover_missing:
        parser.error("verification cannot recover or write baselines")
    manifest = load_manifest()
    verify_assets(manifest, allow_missing=args.recover_missing)
    if args.verify_only:
        print(f"FROZEN ASSETS PASS: {len(manifest['assets'])} assets; no builds or numerical execution")
        return
    if not args.skip_core:
        check_core(ROOT, args.toolchain, args.keep_builds)
    if not args.core_only:
        for app in args.repos:
            check_downstream(app, args, manifest)
    print(f"Evidence: {ROOT / 'target/frozen-regression'}", flush=True)


if __name__ == "__main__":
    main()
