#!/usr/bin/env python3
"""Check the compiled dependency surface and actual mathematical-layer imports."""
from pathlib import Path
import json
import os
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates/staged-math"
RANK = {"domain": 0, "scalar": 1, "object": 1, "preparation": 1,
        "initialization": 1, "input": 1, "serialization": 1, "execution": 1, "tensor": 2, "structure": 3,
        "algorithm": 4, "formulation": 5,
        # Application composition only: implementation layers must not import it.
        "prelude": 6}


def dependency_names(features):
    """Inspect Cargo's selected feature graph, not a handwritten dependency list."""
    environment = os.environ.copy()
    environment.setdefault("CARGO_HOME", str(ROOT / "target/staged-cargo-home"))
    command = ["cargo", "+1.97.0", "tree", "--offline", "-p", "staged-math",
               "--no-default-features", "--prefix", "none", "--format", "{p}"]
    if features:
        command += ["--features", features]
    output = subprocess.check_output(command, cwd=ROOT, env=environment, text=True)
    return sorted(set(line.split()[0] for line in output.splitlines()
                      if line and not line.startswith("[")))


def source_boundaries():
    """Reject upward layer references and hidden application/backend dependencies."""
    checked = []
    for path in (CRATE / "src").rglob("*.rs"):
        relative = path.relative_to(CRATE / "src")
        layer = relative.parts[0].removesuffix(".rs")
        if layer not in RANK:
            continue
        content = path.read_text()
        content = re.sub(r"//[^\n]*", "", content)
        imports = re.findall(r"\buse\s+([^;]+);", content, re.S)
        references = set(re.findall(r"\bcrate::(\w+)", content))
        assert not references & {name for name in RANK if RANK[name] > RANK[layer]}, (relative, references)

        for imported in imports:
            if "crate::" in imported or "super::" in imported:
                words = set(re.findall(r"\b\w+\b", imported))
                forbidden = {name for name in RANK if RANK[name] > RANK[layer]}
                assert not words & forbidden, (relative, imported)
            assert not re.search(r"\b(physics_in_parallel|scientific_workflow|rayon)\b", imported), (relative, imported)
        checked.append(str(relative))
    for layer in RANK:
        root = CRATE / "src" / f"{layer}.rs"
        if root.exists():
            content = re.sub(r"//[^\n]*", "", root.read_text())
            assert not re.search(r"\b(impl|struct|enum|fn)\b", content), root
    return sorted(checked)


def main():
    """Produce compact reproducible evidence suitable for a phase report."""
    manifest = tomllib.loads((CRATE / "Cargo.toml").read_text())
    assert manifest["features"]["default"] == []
    scalar = dependency_names("")
    forbidden = {"staged-compute", "cubecl", "cubecl-cpu", "rayon", "serde", "serde_json", "ndarray", "nalgebra"}
    assert not forbidden & set(scalar), scalar
    tensor = dependency_names("tensor")
    assert "staged-compute" in tensor
    assert not (forbidden - {"staged-compute"}) & set(tensor), tensor
    sparse = dependency_names("sparse")
    assert set(sparse)==set(tensor), sparse
    deferred = dependency_names("deferred")
    assert "staged-compute" in deferred
    assert not (forbidden - {"staged-compute"}) & set(deferred), deferred
    algorithms = dependency_names("algorithms")
    assert "nalgebra" in algorithms and "staged-compute" in algorithms
    assert not {"cubecl", "cubecl-cpu", "rayon", "serde"} & set(algorithms), algorithms
    structures = dependency_names("structures")
    assert "ahash" in structures and "staged-compute" in structures
    assert not {"cubecl", "cubecl-cpu", "rayon", "nalgebra", "serde", "rustfft", "rand"} & set(structures), structures
    formulations = dependency_names("formulations")
    assert set(formulations) == set(structures), formulations
    transforms = dependency_names("transforms")
    assert "rustfft" in transforms and "realfft" not in transforms
    assert not {"cubecl", "cubecl-cpu", "rayon", "serde"} & set(transforms), transforms
    streams = dependency_names("random-streams")
    assert {"rand", "rand_distr", "rand_pcg", "rand_chacha"} <= set(streams)
    assert not {"cubecl", "cubecl-cpu", "rayon", "serde"} & set(streams), streams
    encoded = dependency_names("serde")
    assert {"serde", "serde_json", "staged-compute"} <= set(encoded)
    assert not {"cubecl", "cubecl-cpu", "rayon", "nalgebra"} & set(encoded), encoded
    print(json.dumps({"encoded_source_dependencies": encoded, "algorithm_definition_dependencies": algorithms, "scalar_dependencies": scalar,
                      "deferred_scalar_dependencies": deferred,
                      "tensor_definition_dependencies": tensor, "sparse_definition_dependencies": sparse,
                      "structure_definition_dependencies": structures,
                      "field_definition_dependencies": formulations,
                      "transform_definition_dependencies": transforms,
                      "stateful_stream_dependencies": streams,
                      "checked_layer_files": source_boundaries(),
                      "status": "pass"}, indent=2))


if __name__ == "__main__":
    main()
