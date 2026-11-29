#!/usr/bin/env python3
"""Compare frozen and migrated downstream sources in disposable checkouts.

Requires the three local Git repositories and cached locked dependencies. No
production manifests are patched. Temporary source and build trees are removed.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile

BASELINE = "2ca8abf"
CONSUMERS = {
    "OmniFluid": ("d9f0ebee0a42fcef140ac64fe0f4eff1b9a52b84", "src/physics.rs", "tests/fixtures/pip-upgrade.json"),
    "DSES-simulator": ("c43f87cda5aae3f00cfbffdf450ffcf794ca3e38", "tests/ensemble.rs", "tests/fixtures/pip-upgrade.json"),
    "fandong": ("81148f48dbaf4bbe5d2150b182db5e3779b3ed80", "core/tests/core.rs", "core/tests/fixtures/pip-upgrade.txt"),
}

def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo)

def extract(repo, revision, target):
    target.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git(repo, "archive", revision))) as archive:
        archive.extractall(target, filter="data")

def path_lock(path):
    # Keep the complete dependency graph. Only PiP's registry locator changes
    # when the command-line development patch selects a frozen/local source.
    blocks = path.read_text().split("[[package]]")
    for i, block in enumerate(blocks):
        if '\nname = "physics_in_parallel"\n' in block:
            blocks[i] = re.sub(r'^(source|checksum) = .*\n', '', block, flags=re.M)
    path.write_text("[[package]]".join(blocks))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, help="optional reusable build cache; caller owns cleanup")
    args = parser.parse_args()
    pip = Path(__file__).resolve().parents[2]
    output = pip / "target/migration"
    output.mkdir(parents=True, exist_ok=True)
    repos = {name: pip.parent / name for name in CONSUMERS}
    revisions = {"PiP": git(pip, "rev-parse", "HEAD").decode().strip()}
    for name, repo in {"PiP": pip, **repos}.items():
        if git(repo, "status", "--porcelain"):
            raise SystemExit(f"Commit the reviewable source first: {name} is dirty")
        revisions[name] = git(repo, "rev-parse", "HEAD").decode().strip()
    env = dict(os.environ, CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0", CARGO_PROFILE_TEST_DEBUG="0")
    env.pop("PIP_CAPTURE_BASELINE", None)
    result = {"baseline_pip": git(pip, "rev-parse", BASELINE).decode().strip(), "candidates": revisions, "consumers": {}}
    with tempfile.TemporaryDirectory(prefix="pip-primitives-compare-") as temporary:
        root = Path(temporary)
        env["CARGO_TARGET_DIR"] = str(args.target_dir.resolve() if args.target_dir else root / "build")
        extract(pip, BASELINE, root / "old-pip")
        extract(pip, revisions["PiP"], root / "new-pip")
        for name, (revision, probe_path, fixture_path) in CONSUMERS.items():
            old, new = root / name / "old", root / name / "new"
            extract(repos[name], revision, old)
            extract(repos[name], revisions[name], new)
            text = (new / probe_path).read_text()
            marker = "    #[test]\n    fn pip_upgrade_matches_frozen_snapshot" if name == "OmniFluid" else "#[test]\nfn pip_upgrade_matches_frozen_snapshot"
            probe = text[text.index(marker):text.rfind("\n}")] if name == "OmniFluid" else text[text.index(marker):]
            source = (old / probe_path).read_text()
            if name == "OmniFluid":
                position = source.rfind("\n}")
                source = source[:position] + "\n" + probe + source[position:]
                manifest = old / "Cargo.toml"
                manifest.write_text(manifest.read_text().replace("=4.1.0-alpha", "=4.2.0-alpha"))
            else:
                source += "\n" + probe
            (old / probe_path).write_text(source)
            (old / fixture_path).parent.mkdir(parents=True, exist_ok=True)
            (old / fixture_path).write_bytes((new / fixture_path).read_bytes())
            lock = (new / "Cargo.lock").read_bytes()
            record = {"baseline": revision, "candidate": revisions[name], "fixture_sha256": hashlib.sha256((new / fixture_path).read_bytes()).hexdigest(), "runs": {}}
            sets = {}
            for label, source, dependency in [("baseline", old, root / "old-pip"), ("candidate", new, root / "new-pip")]:
                (source / "Cargo.lock").write_bytes(lock)
                path_lock(source / "Cargo.lock")
                record["lock_sha256"] = hashlib.sha256((source / "Cargo.lock").read_bytes()).hexdigest()
                for workers in [1, 4]:
                    env["RAYON_NUM_THREADS"] = str(workers)
                    command = ["cargo", "+1.97.0", "test", "--offline", "--locked", "--workspace", "--lib", "--tests", "--config", f'patch.crates-io.physics_in_parallel.path="{dependency}"']
                    log = output / f"primitives-final-{name}-{label}-{workers}.log"
                    with log.open("w") as stream:
                        status = subprocess.run(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
                    if status:
                        raise SystemExit(f"FAIL {name}/{label}/{workers}: {log}\n{log.read_text()[-4000:]}")
                    contents = log.read_text()
                    names = set(re.findall(r"test (\S+) \.\.\. ok", contents))
                    sets[label, workers] = names
                    record["runs"][f"{label}/{workers}"] = {"passed": len(names), "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
                    print(f"PASS {name}/{label}/{workers}: {len(names)} checks", flush=True)
            if not all(names == sets["baseline", 1] for names in sets.values()):
                raise SystemExit(f"FAIL {name}: successful test sets differ")
            record["same_successful_test_set"] = True
            result["consumers"][name] = record
    (output / "primitives-comparison.json").write_text(json.dumps(result, indent=2) + "\n")

if __name__ == "__main__":
    main()
