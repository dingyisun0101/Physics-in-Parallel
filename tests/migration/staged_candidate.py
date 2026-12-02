#!/usr/bin/env python3
"""Qualify current staged-math downstream candidates against immutable frozen payloads.

This runner has no old-source build or recovery path. Added mathematical backend
dependencies are recorded; existing external versions and checksums cannot change.
"""
from pathlib import Path
import argparse
import datetime
import gzip
import json
import os
import shutil
import subprocess
import tarfile
import re

import downstream as audit
import frozen

ROOT = Path(__file__).resolve().parents[2]


def archive_source(source, destination):
    """Retain exact candidate source and inputs while excluding prior generated evidence."""
    with tarfile.open(destination, "w:gz") as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file() and "qualification" not in path.relative_to(source).parts and "__pycache__" not in path.parts:
                archive.add(path, arcname=str(path.relative_to(source)))


def verify_snapshot(source, archive_path):
    """A resumed job may reuse resolved locks, but cannot silently change archived source."""
    with tarfile.open(archive_path, "r:gz") as archive:
        for item in archive:
            if item.isfile() and item.name != "Cargo.lock":
                assert (source / item.name).read_bytes() == archive.extractfile(item).read(), item.name


def dependency_change(original, candidate, app):
    """Allow only declared mathematical additions and the approved RealFFT replacement."""
    old, new = set(audit.dependencies(original)), set(audit.dependencies(candidate))
    removed = old - new
    # The authorized test branch has always compared the current local PiP source.
    # Its exact alpha version is unchanged; the captured tree replaces the registry source.
    allowed_removals = {"physics_in_parallel"} | ({"realfft"} if app == "dses" else set())
    assert all(item[0] in allowed_removals for item in removed), (app, "changed baseline dependency", removed)
    assert all(item[1] == "4.2.0-alpha" for item in removed if item[0] == "physics_in_parallel")
    additions = new - old
    allowed_additions = {"approx", "bytemuck", "glam", "matrixmultiply", "nalgebra", "num-bigint", "num-integer",
                         "num-rational", "paste", "primal-check", "rawpointer", "rustfft", "safe_arch",
                         "simba", "strength_reduce", "transpose", "typenum", "wide"}
    assert all(item[0] in allowed_additions for item in additions), (app, "undeclared addition", additions)
    return {"added": sorted(additions), "removed": sorted(removed), "existing_versions_preserved": True,
            "pip_override": "authorized current-source test-branch override; exact alpha version retained; tree archived"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", nargs="+", choices=audit.REPOS, default=list(audit.REPOS))
    parser.add_argument("--cpus", default="0,1,2,3")
    parser.add_argument("--keep-builds", action="store_true")
    parser.add_argument("--resume", help="resume an immutable failed current-candidate snapshot")
    args = parser.parse_args()
    manifest = frozen.load_manifest()
    frozen.verify_assets(manifest)
    stamp = args.resume or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    assert re.fullmatch(r"\d{8}T\d{12}Z", stamp), stamp
    evidence = ROOT / "crates/staged-math/docs/qualification/downstream" / stamp
    work = ROOT / "target/staged-math-downstream" / stamp
    work.mkdir(parents=True, exist_ok=bool(args.resume))
    evidence.mkdir(parents=True, exist_ok=bool(args.resume))
    # Predeclare comparisons before building or measuring any candidate.
    policy = {"correctness": "exact frozen IEEE/categorical trajectories, replay and large final state",
              "timing": "same frozen cases and three complete controller trials; historical ratios are diagnostic because host load and resource caps differ",
              "performance_gate": "roughly comparable representative workload cost; report every material regression for review",
              "workers": manifest["workers"], "precisions": ["f32", "f64"],
              "old_source_built": False, "baseline_manifest_sha256": audit.digest(frozen.MANIFEST.read_bytes())}
    if args.resume:
        assert frozen.read_json(evidence / "policy.json") == policy
        verify_snapshot(work / "Physics-in-Parallel", evidence / "pip-sources.tar.gz")
        source = {"pip": {"captured_archive_sha256": audit.digest((evidence / "pip-sources.tar.gz").read_bytes())}, "applications": {}}
    else:
        (evidence / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
        source = {"pip": frozen.source_identity(ROOT), "applications": {}}
        source["pip"]["tree_sha256"] = frozen.copy_working_tree(ROOT, work / "Physics-in-Parallel")
        archive_source(work / "Physics-in-Parallel", evidence / "pip-sources.tar.gz")
    env = frozen.build_environment()
    env.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    env.setdefault("CARGO_TARGET_DIR", str(ROOT / "target/staged-build"))
    historical = json.loads(gzip.decompress((frozen.BASELINES / "downstream-qualification.json.gz").read_bytes()))
    report = {"policy": policy, "source": source, "applications": {}, "all_passed": False}
    for app in args.repos:
        name, _, relpath = audit.REPOS[app]
        repo = ROOT.parent / name
        project = work / name
        reference = manifest["downstream"][app]
        template = Path(__file__).with_name(f"downstream-{app}.rs").read_text()
        assert audit.digest(template.encode()) == reference["template_sha256"], "probe changed mathematical meaning"
        if project.exists():
            assert args.resume
            verify_snapshot(project, evidence / f"{app}-sources.tar.gz")
            source["applications"][app] = {"captured_archive_sha256": audit.digest((evidence / f"{app}-sources.tar.gz").read_bytes())}
        else:
            identity = frozen.source_identity(repo)
            identity["tree_sha256"] = frozen.copy_working_tree(repo, project)
            source["applications"][app] = identity
            (project / "Cargo.lock").write_bytes((frozen.BASELINES / reference["lock"]).read_bytes())
            if app != "fandong":
                # Restore the application's ordinary workspace isolation in this disposable tree.
                with (project / "Cargo.toml").open("a") as isolated:
                    isolated.write("\n[workspace]\n")
            audit.inject(project, app, relpath, template, "new")
            archive_source(project, evidence / f"{app}-sources.tar.gz")
        selection = ["--lib"] if app == "omni" else ["--test", "ensemble"] if app == "dses" else ["-p", "fandong-core", "--test", "core"]
        command = ["cargo", "+1.97.0", "--config", 'patch.crates-io.physics_in_parallel.path="../Physics-in-Parallel"',
                   "test", "--release", "--offline", "--no-run", "--message-format=json", "-j1"] + selection
        print(f"BUILD current staged candidate {app}", flush=True)
        with (evidence / f"{app}-build.log").open("w") as log:
            build = subprocess.run(command, cwd=project, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
        (evidence / f"{app}-build-artifacts.jsonl.gz").write_bytes(gzip.compress(build.stdout.encode(), mtime=0))
        assert build.returncode == 0, f"{app}: build failed; see {evidence}"
        changes = dependency_change(frozen.BASELINES / reference["lock"], project / "Cargo.lock", app)
        (evidence / f"{app}-Cargo.lock").write_bytes((project / "Cargo.lock").read_bytes())
        binaries = [item["executable"] for line in build.stdout.splitlines()
                    if (item := json.loads(line)).get("reason") == "compiler-artifact"
                    and item.get("executable") and item["profile"]["test"]]
        assert len(binaries) == 1, binaries
        entry = {"dependency_changes": changes, "checks": [], "timings": [],
                 "template_sha256": audit.digest(template.encode())}
        report["applications"][app] = entry
        for workers in manifest["workers"]:
            for precision in ["f32", "f64"]:
                for mode, trial in [("trace", 0), ("trace", 1), ("time", 0)]:
                    output = work / f"{app}-{precision}-{workers}-{mode}-{trial}.json"
                    runtime = dict(env, RAYON_NUM_THREADS=str(workers), AUDIT_MODE=mode, AUDIT_OUTPUT=str(output))
                    test = f"qualification_{precision}::downstream_qualification"
                    if app == "omni":
                        test = "physics::tests::" + test
                    run = [binaries[0], test, "--exact", "--ignored", "--nocapture"]
                    if args.cpus:
                        run = ["taskset", "-c", args.cpus] + run
                    resources = evidence / f"{app}-{precision}-{workers}-{mode}-{trial}-resources.json"
                    run = ["/usr/bin/time", "-f", '{"peak_rss_kib":%M,"user_seconds":%U,"system_seconds":%S,"elapsed_seconds":%e}', "-o", str(resources)] + run
                    with (evidence / f"{app}-run.log").open("a") as log:
                        subprocess.run(run, cwd=project, env=runtime, stdout=log, stderr=log, check=True)
                    value = frozen.read_json(output)
                    expected = value if mode == "trace" else [{"case": case["case"], "final": case["final"]} for case in value]
                    frozen.check_result(expected, reference["results"][precision]["trace" if mode == "trace" else "final"], f"{app}/{precision}/{workers}/{mode}/{trial}")
                    data = output.read_bytes()
                    (evidence / (output.name + ".gz")).write_bytes(gzip.compress(data, mtime=0))
                    entry["checks"].append({"precision": precision, "workers": workers, "mode": mode, "trial": trial,
                                            "exact": True, "payload_sha256": audit.digest(audit.canonical(expected))})
                    if mode == "time":
                        for case in value:
                            old = next(row for row in historical[app]["timings"] if row["case"] == case["case"] and row["workers"] == workers)
                            label = "new" if precision == "f64" else "f32"
                            samples = audit.summary([sample["step_ns"] for sample in case["samples"]])
                            entry["timings"].append({"case": case["case"], "precision": precision, "workers": workers,
                                                     "step_ns": samples, "setup_ns": audit.summary([sample["setup_ns"] for sample in case["samples"]]),
                                                     "historical_step_ns": old[label]["step_ns"],
                                                     "historical_ratio": samples["median"] / old[label]["step_ns"]["median"]})
                    print(f"FROZEN PASS {app} {precision} workers={workers} {mode}/{trial}", flush=True)
                    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        entry["all_exact"] = True
    frozen.verify_assets(manifest)
    report["all_passed"] = True
    report["toolchain"] = audit.run(["rustc", "+1.97.0", "-Vv"], ROOT)
    report["affinity"] = args.cpus
    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not args.keep_builds:
        shutil.rmtree(work)
    print(evidence, flush=True)


if __name__ == "__main__":
    main()
