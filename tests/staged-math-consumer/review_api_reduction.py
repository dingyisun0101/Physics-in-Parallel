#!/usr/bin/env python3
"""Measure the API ergonomics follow-up without executing numerical producers.

Read the reviewed all-feature rustdoc catalog, compare it with the qualified
pre-review commit, and identify remaining composition candidates. Candidate
counts are existing method slots, not claimed net API reductions.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CATALOG = "tests/staged-math-consumer/public_api_catalog.json"
STANDARD = {"clone", "clone_from", "eq", "ne", "fmt", "hash", "hash_slice",
            "default", "from", "into", "try_from", "try_into", "serialize",
            "deserialize", "from_str"}


def metrics(catalog):
    """Keep export, method-slot, signature and mathematical-operation counts separate."""
    slots = {(page, method.removeprefix("method."))
             for page, item in catalog["items"].items()
             for method in item["methods"]
             if method.startswith("method.") and method[7:] not in STANDARD}
    operation_page = "trait.MathematicalOperations.html" if "trait.MathematicalOperations.html" in catalog["items"] else "struct.ResultWriter.html"
    operations = sorted(method.split(".",1)[1] for method in catalog["items"][operation_page]["methods"]
                        if method.startswith(("method.","tymethod.")) and method.split(".",1)[1] not in {"initializers_for", "with_dense_workspace"})
    return {"exports": len(catalog["items"]),
            "own_signatures": sum(len(signatures) for item in catalog["items"].values()
                                  for signatures in item["methods"].values()),
            "method_slots_excluding_standard_traits": len(slots),
            "method_slots_excluding_model_blanket": sum(method != "initializers_for" for _, method in slots),
            "distinct_method_names_excluding_model_blanket": len({method for _, method in slots if method != "initializers_for"}),
            "mathematical_operations": operations}


def candidates(catalog):
    """Locate actual members; do not count a removed alias or invent a replacement."""
    groups = {
        "lifecycle_source_overloads": {"initialize_from", "prepare_from"},
        "parallel_construction_routes": {"from_initializer", "on_axis", "on_axes", "on_lattice", "on_nodes"},
        "restore_by_role_and_precision": {
            "scalar_definition", "tensor_definition", "vector_definition", "matrix_definition",
            "converted_scalar_definition", "converted_tensor_definition", "converted_vector_definition", "converted_matrix_definition",
            "exactly_converted_scalar_definition", "exactly_converted_tensor_definition",
            "exactly_converted_vector_definition", "exactly_converted_matrix_definition"},
        "object_conversion_shortcuts": {"try_clone_as", "try_clone_exact_as", "try_into_representation",
                                         "try_clone_with_storage", "try_into_storage"},
        "specialized_view_constructors": {"element_view", "permuted_view", "renamed_view", "reindexed_view"},
        "source_conversion_pairs": {"convert_as", "convert_exact_as", "with_conversion_to", "with_exact_conversion_to",
                                     "with_conversion_for", "with_exact_conversion_for"},
    }
    result = {}
    for group, names in groups.items():
        members = sorted(page + "#" + method for page, item in catalog["items"].items()
                         for method in item["methods"] if method.startswith("method.") and method[7:] in names)
        result[group] = {"existing_method_slots": len(members), "members": members,
                         "status": "review candidate; not implemented or a net-saving claim"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="114c9b4f75ea3d41e06ec9731b93b0a1796d293c")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old_bytes = subprocess.check_output(["git", "show", args.baseline + ":" + CATALOG], cwd=ROOT)
    current_bytes = (ROOT / CATALOG).read_bytes()
    before, after = json.loads(old_bytes), json.loads(current_bytes)
    old_metrics, new_metrics = metrics(before), metrics(after)
    source = "crates/staged-math/src/algorithm/random/identity.rs"
    old_random = subprocess.check_output(["git", "show", args.baseline + ":" + source], cwd=ROOT, text=True)
    new_random = (ROOT / source).read_text()
    def normalize_visibility(text):
        """Ignore the approved diagnostic adapter, never RNG mapping or draws."""
        text = re.sub(r"\n/// Application calculations.*?impl From<RngError> for crate::Error \{.*?\n\}\n",
                      "", text, flags=re.S)
        return re.sub(r"\bpub fn\b", "fn", text)
    assert normalize_visibility(old_random) == normalize_visibility(new_random), "RNG numerical source changed"
    approved_geometry = {"composition", "basis_transformation", "adjoint", "metric_pairing", "squared_norm", "norm", "squared_distance", "distance", "angle"}
    old_operations={"bilinear_pairing" if name=="bilinear_inner_product" else name
                    for name in old_metrics["mathematical_operations"]}
    assert set(new_metrics["mathematical_operations"]) == old_operations | approved_geometry, "Operation surface differs from the preserved baseline plus approved geometry/terminology"
    compute = (ROOT / "crates/staged-compute/src/lib.rs").read_text()
    compute_exports = []
    for match in re.finditer(r"^pub use\s+([^;]+);", compute, re.MULTILINE):
        body = match.group(1)
        if "{" in body:
            compute_exports.extend(value.strip() for value in body.split("{", 1)[1].rsplit("}", 1)[0].split(",") if value.strip())
        else:
            compute_exports.append(body.rsplit("::", 1)[-1].strip())
    compute_exports.extend(re.findall(r"^pub const\s+(\w+)", compute, re.MULTILINE))
    runtime = hashlib.sha256()
    for directory in ["crates/staged-compute/src", "crates/staged-math/src"]:
        for path in sorted((ROOT / directory).rglob("*.rs")):
            runtime.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    report = {"baseline_revision": args.baseline,
              "baseline_catalog_sha256": hashlib.sha256(old_bytes).hexdigest(),
              "current_catalog_sha256": hashlib.sha256(current_bytes).hexdigest(),
              "runtime_sources_sha256": runtime.hexdigest(),
              "before": old_metrics, "after": new_metrics,
              "removed_exports": sorted(before["items"].keys() - after["items"].keys()),
              "added_exports": sorted(after["items"].keys() - before["items"].keys()),
              "rng_numerical_source_unchanged": True,
              "approved_new_geometry_operations": sorted(approved_geometry),
              "compute_root_exports": compute_exports,
              "remaining_candidates": candidates(after),
              "scope": "API source/catalog audit; no performance or device qualification"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"before_exports": old_metrics["exports"], "after_exports": new_metrics["exports"],
                      "before_signatures": old_metrics["own_signatures"], "after_signatures": new_metrics["own_signatures"],
                      "mathematical_operations": len(new_metrics["mathematical_operations"]),
                      "compute_root_exports": len(compute_exports)}, sort_keys=True))


if __name__ == "__main__":
    main()
