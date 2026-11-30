#!/usr/bin/env python3
"""Exact trajectory and equal-precision release timing audit of pinned consumers.

Only instrumentation is inserted into disposable Git archives. Scientific source
is not copied between revisions. Old apps have no native f32 implementation:
their f64 path is the compatibility baseline; candidate f32 gets replay/thread
checks and the independent references in its normal tests (plus Fandong here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import tarfile
import tomllib

PIP_OLD = "4be4e63"
REPOS = {
    "omni": ("OmniFluid", "0902c42a1f6f4eab9c9dae98ae31a7fbcd6958cb", "src/physics.rs"),
    "dses": ("DSES-simulator", "b6bd30c4316f26ff9b2fb70f6d65453a9deb62e6", "tests/ensemble.rs"),
    "fandong": ("fandong", "85349e135657f35ee12219547571fbb180fddb5d", "core/tests/core.rs"),
}


def run(args, cwd, env=None):
    return subprocess.check_output(args, cwd=cwd, env=env, text=True)


def revision(root, rev="HEAD"):
    return run(["git", "rev-parse", rev], root).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(repo, rev, destination):
    destination.mkdir(parents=True)
    path = destination.with_suffix(".tar")
    subprocess.run(["git", "archive", f"--output={path}", rev], cwd=repo, check=True)
    with tarfile.open(path) as source:
        source.extractall(destination, filter="data")
    path.unlink()


def exact(value):
    # Compare IEEE bits, including signed zero; plain Python float equality would
    # lose that distinction. Serde float_roundtrip preserves every finite input.
    if isinstance(value, float):
        return {"ieee754_binary64": struct.pack(">d", value).hex()}
    if isinstance(value, list):
        return [exact(x) for x in value]
    if isinstance(value, dict):
        return {k: exact(v) for k, v in value.items()}
    return value


def canonical(value):
    return json.dumps(exact(value), sort_keys=True, separators=(",", ":")).encode()


def compare(a, b, label):
    if canonical(a) != canonical(b):
        raise RuntimeError(f"Exact comparison failed: {label}; raw records retained")


def dependencies(lock):
    packages = tomllib.loads(lock.read_text())["package"]
    return sorted((p["name"], p["version"], p["source"], p.get("checksum"))
                  for p in packages if "source" in p)


def inject(root, app, relpath, template, label):
    source = root / relpath
    addition = "\n"
    for real in (["f64"] if label == "old" else ["f64", "f32"]):
        replacements = {"@REAL@": real}
        if app == "omni":
            replacements.update({
                "@RUNTIME@": "PhysicsRuntime" if label == "old" else f"PhysicsRuntime<{real}>",
                "@BUILD@": "build_runtime" if label == "old" else f"build_runtime_as::<{real}>",
                "@SET_PRECISION@": "" if label == "old" else
                    f"init.numerics = physics_in_parallel::math::NumericalRequirements::new({15 if real == 'f64' else 6}).unwrap();",
            })
        elif app == "dses":
            arguments = "state, interaction, replacement, config.termination"
            constructor = f"Ecosystem::new({arguments}).unwrap()" if label == "old" else (
                f"Ecosystem::new_with_requirements({arguments}, "
                f"physics_in_parallel::math::NumericalRequirements::new({15 if real == 'f64' else 6}).unwrap()).unwrap()")
            replacements.update({"@CONSTRUCTOR@": constructor,
                "@NUMERICS@": '' if label == "old" else f',"numerics":{{"decimal_digits":{12 if real == "f64" else 6}}}'})
        else:
            replacements["@SYSTEM@"] = "System" if label == "old" else f"System<{real}>"
        code = template
        for key, value in replacements.items():
            code = code.replace(key, value)
        if "@" in code:
            raise RuntimeError("Unreplaced probe placeholder")
        addition += code
    content = source.read_text()
    if app == "omni":
        marker = "    #[test]\n    fn pip_upgrade_matches_frozen_snapshot()"
        assert content.count(marker) == 1
        content = content.replace(marker, addition + marker)
    else:
        content += addition
    source.write_text(content)
    if app == "fandong":
        manifest = root / "core/Cargo.toml"
        manifest.write_text(manifest.read_text() + '\n[dev-dependencies]\nserde_json = "=1.0.154"\n')


def summary(samples):
    return {"median": statistics.median(samples), "min": min(samples), "max": max(samples), "samples": samples}


def verify_records(evidence, report, apps, rounds):
    """Recheck retained records without building or repeating timing work."""
    for app in apps:
        records = {}
        def read(label, real, workers, mode, index):
            return json.loads((evidence / f"{app}-{label}-{real}-{workers}-{mode}-{index}.json").read_text())
        for workers in [1,4]:
            for real in ["f64","f32"]:
                value = read("new",real,workers,"trace",0)
                expected = next(x["sha256"] for x in report[app]["checks"]
                    if x["workers"]==workers and x["precision"]==real)
                assert digest(canonical(value)) == expected, f"changed trace: {app}/{real}/{workers}"
                if real=="f64": compare(value,read("old",real,workers,"trace",0),f"{app} f64 baseline")
                else: compare(value,read("new",real,workers,"trace",1),f"{app} f32 replay")
                key = (real,"trace")
                if key in records: compare(records[key],value,f"{app} {real} trace threads")
                records[key] = value
                for index in range(rounds):
                    data = read("new",real,workers,"time",index)
                    final = [{"case":x["case"],"final":x["final"]} for x in data]
                    if real=="f64":
                        old = read("old",real,workers,"time",index)
                        compare(final,[{"case":x["case"],"final":x["final"]} for x in old],f"{app} timed f64 baseline")
                    key = (real,"final")
                    if key in records: compare(records[key],final,f"{app} {real} large replay/threads")
                    records[key] = final
        report[app]["retained_records_verified"] = {
            "rounds":rounds,"exact":True,"verifier_sha256":digest(Path(__file__).read_bytes()),
            "hashes":{f"{real}/{kind}":digest(canonical(value)) for (real,kind),value in records.items()}}
        print(f"RETAINED EXACT PASS {app}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", nargs="+", choices=REPOS, default=list(REPOS))
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--toolchain", default="1.97.0")
    parser.add_argument("--keep-builds", action="store_true")
    parser.add_argument("--reuse-builds", action="store_true", help="reuse only Cargo target caches from a previous interrupted audit")
    parser.add_argument("--verify-records-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("use at least two timing rounds")
    pip = Path(__file__).resolve().parents[2]
    workspace = pip.parent
    evidence = pip / "target/downstream-audit"
    evidence.mkdir(parents=True, exist_ok=True)
    report_path = evidence / "qualification.json"
    frozen_path = Path(__file__).with_name("downstream-qualification.json")
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {}
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    if args.verify_records_only:
        verify_records(evidence,report,args.repos,args.rounds)
        report_path.write_text(json.dumps(report,indent=2)+"\n")
        return
    for app in REPOS:
        if app in report:
            report[app].setdefault("pip_source",report["pip"].copy())
    report.update({"toolchain": run(["rustc", f"+{args.toolchain}", "-Vv"], pip),
        "cpu": run(["lscpu"], pip), "affinity": args.cpus, "workers": [1, 4],
        "release": {"opt_level":3,"lto":"fat","codegen_units":1,"fast_math":False},
        "contract":"f32 default; exact IEEE comparison within precision; legacy f64 compared to old f64",
        "pip": {"old":revision(pip, PIP_OLD),"new":revision(pip)},
        "runner_sha256":digest(Path(__file__).read_bytes())})
    for app in args.repos:
        name, baseline, relpath = REPOS[app]
        repo = workspace / name
        revisions = {"old":revision(repo, baseline),"new":revision(repo)}
        work = evidence / f"build-{app}"
        caches = {}
        if args.reuse_builds:
            for label in ["old","new"]:
                target = work / label / name / "target"
                if target.exists():
                    cache = evidence / f"cache-{app}-{label}"
                    if cache.exists(): shutil.rmtree(cache)
                    target.rename(cache)
                    caches[label] = cache
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        template = (Path(__file__).parent / f"downstream-{app}.rs").read_text()
        result = {"source":revisions,"pip_source":report["pip"].copy(),
            "template_sha256":digest(template.encode()),"checks":[],"timings":[]}
        binaries, locks = {}, {}
        build_env = dict(os.environ, CARGO_PROFILE_RELEASE_OPT_LEVEL="3", CARGO_PROFILE_RELEASE_LTO="fat",
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS="1", CARGO_INCREMENTAL="0")
        for label in ["old", "new"]:
            side = work / label
            library = side / "Physics-in-Parallel"
            project = side / name
            archive(pip, report["pip"][label], library)
            archive(repo, revisions[label], project)
            if label in caches: caches[label].rename(project / "target")
            # Lock identical transitive versions. Only root/path package entries
            # and their direct edges can change during offline metadata bootstrap.
            (project / "Cargo.lock").write_bytes(subprocess.check_output(["git","show",f'{revisions["new"]}:Cargo.lock'],cwd=repo))
            inject(project, app, relpath, template, label)
            cargo = ["cargo",f"+{args.toolchain}","--config",'patch.crates-io.physics_in_parallel.path="../Physics-in-Parallel"']
            print(f"BUILD {app} {label} {revisions[label]}", flush=True)
            selection = ["--lib"] if app == "omni" else (["--test","ensemble"] if app == "dses" else ["-p","fandong-core","--test","core"])
            with (evidence / f"{app}-{label}-build.log").open("w") as log:
                proc = subprocess.run(cargo+["test","--release","--offline","--no-run","--message-format=json"]+selection,
                    cwd=project,env=build_env,text=True,stdout=subprocess.PIPE,stderr=log)
            if proc.returncode:
                raise RuntimeError(f"Build failed; see {app}-{label}-build.log")
            locks[label] = dependencies(project / "Cargo.lock")
            executables = [item["executable"] for line in proc.stdout.splitlines()
                if (item:=json.loads(line)).get("reason")=="compiler-artifact" and item.get("executable") and item["profile"]["test"]]
            assert len(executables)==1, executables
            binaries[label] = (executables[0],project)
        if locks["old"] != locks["new"]:
            raise RuntimeError("External dependency versions/checksums differ")
        result["dependencies_sha256"] = digest(json.dumps(locks["old"]).encode())

        def execute(label, real, workers, mode, suffix):
            binary, project = binaries[label]
            output = evidence / f"{app}-{label}-{real}-{workers}-{mode}-{suffix}.json"
            test = f"qualification_{real}::downstream_qualification"
            if app == "omni": test = f"physics::tests::{test}"
            env = dict(build_env, RAYON_NUM_THREADS=str(workers), AUDIT_MODE=mode, AUDIT_OUTPUT=str(output))
            with (evidence / f"{app}-run.log").open("a") as log:
                subprocess.run(["taskset","-c",args.cpus,binary,test,"--exact","--ignored","--nocapture"],
                    cwd=project,env=env,stdout=log,stderr=log,check=True)
            return json.loads(output.read_text())

        traces = {}
        for workers in [1,4]:
            old = execute("old","f64",workers,"trace",0)
            new = execute("new","f64",workers,"trace",0)
            compare(old,new,f"{app} old/new f64 {workers} workers")
            single = execute("new","f32",workers,"trace",0)
            compare(single,execute("new","f32",workers,"trace",1),f"{app} f32 replay")
            traces[workers] = {"f64":new,"f32":single}
            for real, value in traces[workers].items():
                state_hash = digest(canonical(value))
                expected = [check["sha256"] for check in frozen.get(app,{}).get("checks",[])
                    if check["precision"]==real and check["workers"]==workers]
                if expected and expected != [state_hash]:
                    raise RuntimeError(f"Frozen {app}/{real}/{workers} trajectory changed")
                result["checks"].append({"precision":real,"workers":workers,"cases":len(value),
                    "records":sum(len(x["states"]) for x in value),"exact":True,
                    "reference":"old source" if real=="f64" else "replay; independent native references separately",
                    "sha256":state_hash})
            print(f"EXACT PASS {app} workers={workers}",flush=True)
        for real in ["f64","f32"]:
            compare(traces[1][real],traces[4][real],f"{app} {real} thread invariance")
        timed_finals = {}
        for workers in [1,4]:
            measurements = {}
            for round_index in range(args.rounds):
                # Reverse the old/new order every round, after all builds finish.
                order = ["old","new"] if round_index%2==0 else ["new","old"]
                outputs = {}
                for label in order:
                    outputs[label] = execute(label,"f64",workers,"time",round_index)
                for a,b in zip(outputs["old"],outputs["new"],strict=True):
                    compare(a["final"],b["final"],f"{app} timed final {a['case']}")
                    key = ("f64",a["case"])
                    if key in timed_finals:
                        compare(timed_finals[key],b["final"],f"{app} large f64 replay/thread invariance")
                    timed_finals[key] = b["final"]
                for label in ["old","new"]:
                    for case in outputs[label]:
                        bucket = measurements.setdefault((case["case"],label),{"setup_ns":[],"step_ns":[]})
                        for sample in case["samples"]:
                            for key in bucket: bucket[key].append(sample[key])
            # f32 is new functionality; timings are reported without an old-f32 ratio.
            for round_index in range(args.rounds):
                for case in execute("new","f32",workers,"time",round_index):
                    key = ("f32",case["case"])
                    if key in timed_finals:
                        compare(timed_finals[key],case["final"],f"{app} large f32 replay/thread invariance")
                    timed_finals[key] = case["final"]
                    bucket = measurements.setdefault((case["case"],"f32"),{"setup_ns":[],"step_ns":[]})
                    for sample in case["samples"]:
                        for key in bucket: bucket[key].append(sample[key])
            for case in sorted({k[0] for k in measurements}):
                row = {"case":case,"workers":workers}
                for label in ["old","new","f32"]:
                    row[label] = {key:summary(values) for key,values in measurements[case,label].items()}
                row["f64_step_ratio"] = row["new"]["step_ns"]["median"]/row["old"]["step_ns"]["median"]
                result["timings"].append(row)
                print(f"TIME {app} {workers}t {case} old={row['old']['step_ns']['median']:.0f} new={row['new']['step_ns']['median']:.0f} ns ratio={row['f64_step_ratio']:.3f} f32={row['f32']['step_ns']['median']:.0f}",flush=True)
        result["timed_final_sha256"] = {f"{real}/{case}":digest(canonical(value))
            for (real,case),value in timed_finals.items()}
        report[app] = result
        report_path.write_text(json.dumps(report,indent=2)+"\n")
        if not args.keep_builds:
            shutil.rmtree(work)
            print(f"CLEAN {app}: disposable source and build trees removed",flush=True)
    print(f"Evidence: {report_path}",flush=True)


if __name__=="__main__":
    main()
