#!/usr/bin/env python3
"""Check the finite legacy math API map without executing or changing baselines."""
from pathlib import Path
import argparse
import hashlib
import re

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs/STAGED-MATH-PIP-API-MAP.md"

# Each legacy declaration receives a row. A mapping identifies mathematical
# meaning, not completion of every representation/layout/destination variant.
MAPPINGS = {}


def group(names, status, replacement, evidence, note=""):
    """Assign reviewed meanings; an unknown method fails instead of disappearing."""
    for name in names.split():
        assert name not in MAPPINGS, name
        MAPPINGS[name] = (status, replacement, evidence, note)


group("shape", "mapped", "axes(); each Axis::len()", "containers.rs", "Builder shape is metadata available before initialization.")
group("empty finish", "semantic", "from_initializer(...); prepare(...); initialize()", "initializers.rs", "No partially filled mathematical owner escapes; stage host input or supply a complete initializer recipe.")
group("from_values from_vec try_from_vec", "mapped", "input::native_values with from_initializer", "cpu.rs", "Native source representation is a hard requirement.")
group("from_entries from_triplets", "mapped", "input::native_entries with from_initializer", "sparse.rs", "Coordinates are mathematical labels; duplicates error, rather than implicitly overwrite or accumulate.")
group("zeros", "mapped", "initialization::zeros", "initializers.rs")
group("filled", "mapped", "initialization::constant", "initializers.rs")
group("from_fn", "mapped", "initialization::generated_native", "host_functions.rs", "The callback receives mathematical labels at launch; native result type is explicit.")
group("identity", "mapped", "initialization::identity_matrix", "initializers.rs")
group("set_backend", "semantic", "with_storage before launch; try_clone_with_storage / try_into_storage afterwards", "sparse.rs", "Ready owners never rebind their storage or dtype.")
group("rank", "semantic", "axes().len()", "containers.rs", "Tensor order is distinct from algebraic matrix rank.")
group("size", "mapped", "checked product of Axis::len()", "definitions.rs", "No implicit materialization or dtype selection is needed to inspect axes.")
group("rows columns cols dim num_vectors", "mapped", "row_axis / column_axis / component_axis; len()", "containers.rs", "A vector batch is a Tensor or Matrix with explicit batch/component axes.")
group("get", "mapped", "element_view; observe_element; native_value_at", "reindex_access.rs", "Indices are declared labels; one-based defaults do not wrap out-of-range coordinates.")
group("set", "mapped", "write_native_element; selected assignment after initialization", "ready_writes.rs", "Builder writes become a complete input or generated recipe, without allocating a partial owner.")
group("values", "semantic", "observe()?.native_values::<R>()", "sparse.rs", "Observation is independent host data; a dense slice explicitly materializes sparse values.")
group("sum", "mapped", "summation", "reductions.rs", "Logical-order accumulation; checked intermediate overflow.")
group("fill", "mapped", "constant_assignment", "filling_and_metrics.rs", "The receiver and scalar must agree in representation.")
group("map map_in_place", "mapped", "entrywise_mapping with explicit destination", "host_functions.rs", "Host callbacks have a declared native ABI and checked finite output.")
group("add add_into", "mapped", "tensor_addition with NewObject or supplied destination", "destinations.rs")
group("subtract subtract_into sub", "mapped", "tensor_subtraction with explicit destination", "algebra.rs")
group("multiply multiply_into elem_mul", "mapped", "hadamard_product with explicit destination", "algebra.rs")
group("divide divide_into elem_div", "semantic", "entrywise_division in a Field domain", "arithmetic_contract.rs", "Integers require an explicit quotient meaning or explicit field embedding; zero divisors error.")
group("scale scalar_mul", "mapped", "scalar_multiplication", "algebra.rs")
group("conjugate", "mapped", "conjugation", "native_unary.rs")
group("abs", "semantic", "absolute_value; Complex uses an explicit Real codomain", "domain_embedding.rs", "Magnitude is Real, rather than a Complex value with a zero imaginary component.")
group("norm_squared", "semantic", "entrywise squared_magnitude", "squared_magnitude.rs", "This old name describes entrywise squares, not a reduced norm; Complex results are Real.")
group("sqrt", "semantic", "square_root", "native_unary.rs", "Principal branch, explicit admissible codomain; negative Real input errors unless explicitly embedded in Complex.")
group("transpose hermitian_transpose", "mapped", "Matrix::transpose / hermitian_transpose; general Tensor axis_permutation and conjugation", "ranked_destinations.rs")
group("dot hermitian_dot", "mapped", "Tensor / Vector bilinear_inner_product and hermitian_inner_product", "tensor_inner_products.rs", "Fused logical-order pairing returns Scalar directly; ordered index sets must agree by argument position.")
group("norm_squared_real norm", "semantic", "squared_euclidean_norm / euclidean_norm; Matrix uses Frobenius names", "filling_and_metrics.rs", "The scalar result is Real. Integer-to-Real is an explicit codomain change.")
group("cross wedge", "mapped", "Vector::cross_product / exterior_product", "ranked_destinations.rs", "Three ordered components for cross product; explicit free-axis names for exterior product.")
group("matmul matmul_into", "mapped", "matrix_multiplication or explicit named-axis contraction", "ranked_destinations.rs", "A supplied destination keeps its own storage; every output is checked before publication.")
group("try_cast cast try_clone_as try_cast_to cast_to", "semantic", "try_into_representation / try_clone_as; exact_conversion when required", "conversions.rs", "Consumption and numerical exactness are distinct choices; a failed consuming conversion recovers the source.")
group("trace", "semantic", "trace", "ranked_destinations.rs", "The new trace requires matching square index sets; old rectangular diagonal summation is expressible explicitly.")
group("max_abs_real", "semantic", "maximum_absolute_magnitude with Real result", "filling_and_metrics.rs", "The maximum of an empty set errors; the old method returned zero.")
group("mul_vector_into", "mapped", "matrix_vector_multiplication with a supplied Vector destination", "ranked_destinations.rs")
group("mul_vectors_into", "partial", "Tensor contraction over the component axis, with explicit free-axis permutation", "algebra.rs", "Batched contraction exists; the complete batch-layout/destination/performance qualification remains pending.")
group("vector vector_into axis axis_into", "mapped", "fixed-index Selection and selected observation", "strided_views.rs", "Selections preserve the remaining mathematical index sets; public observations own their values.")
group("set_vector set_axis", "mapped", "selected view write_native_values or retained assignment", "ready_writes.rs", "All selected values are validated before publication; no escaping mutable native slice.")
group("scale_vectors", "mapped", "axis_scalar_multiplication", "filling_and_metrics.rs", "Scales have exactly the remaining ordered index sets, without a broadcast temporary.")
group("norms norms_real", "semantic", "axis_euclidean_norms with Real codomain", "algebra.rs", "Complex magnitudes return Real; integer metrics need explicit Real domain selection.")
group("normalize", "semantic", "axis_euclidean_normalization", "algebra.rs", "A zero vector reports a domain error; it is not silently left unchanged.")
group("to_polar", "partial", "axis_euclidean_norms and axis_euclidean_normalization", "algebra.rs", "Old polar meant magnitude plus unit direction in any dimension, not spherical angles. Nonzero vectors compose; explicit treatment of zero directions is still required.")

FACADES = ["universal.rs", "universal_matrix.rs", "universal_vector_list.rs"]
GENERIC = "rank_2/matrix/generic.rs"
RANDOM = "rank_n/dense_rand.rs"
STRUCTURED = "rank_2/matrix/structured.rs"


def source(relative):
    """Record the exact reviewed source, not a mutable branch label."""
    path = ROOT / "src/math/tensor" / relative
    return path, path.read_text().splitlines()


def declarations(relative):
    """Inventory explicit method declarations with stable source coordinates."""
    _, lines = source(relative)
    for number, line in enumerate(lines, 1):
        match = re.search(r"\bpub fn (\w+)", line)
        if match:
            yield number, match[1]


def render():
    """Produce a reviewable map; mapped never means all support gates passed."""
    lines = ["# Legacy PiP mathematical API map", "",
             "This finite source audit complements the [coverage ledger](../crates/staged-math/docs/COVERAGE.md).",
             "It maps mathematical meaning; it does **not** certify all domains, storage formats,",
             "layouts, destinations, backends or performance. The [completion requirements](STAGED-MATH-COMPLETION.md)",
             "remain binding. Evidence filenames refer to `tests/staged-math-consumer/tests`.", "",
             "`mapped` identifies an implemented equivalent; `semantic` records an intentional",
             "contract change; `partial` requires more coverage/composition work; `pending`",
             "is a required missing implementation. Old operator aliases, indexing wrappers",
             "and unchecked mutation are replaced by the approved named, checked grammar.", "",
             "Each declaration gets its own row, including builder methods with the same name.",
             "The checks below inspect source only and never regenerate frozen numerical references.", ""]
    counts = {}
    for relative in FACADES + [GENERIC, RANDOM]:
        path, _ = source(relative)
        lines += [f"## `{relative}`", "", f"Source SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`.", ""]
        if relative == GENERIC:
            lines += ["These declarations include methods inherited by the publicly exported structured",
                      "matrix aliases and concrete-backend-only methods retained here for reference.",
                      "Structured representation invariants, canonical-entry filling and preservation",
                      "are partially implemented for diagonal/triangular storage; symmetric/antisymmetric storage",
                      "and the complete inherited operation/initializer/performance qualification remain pending.", ""]
        lines += ["| Legacy declaration | Disposition | New meaning | Evidence and remaining difference |",
                  "| --- | --- | --- | --- |"]
        for number, name in declarations(relative):
            if relative == RANDOM:
                status, replacement, evidence, note = ("pending", "Explicit random initializer and retained stream state", "", "Preserve method, seed, indexing, sweep and draw order; no implicit entropy or repeated stream restart.")
            elif relative == GENERIC:
                status, replacement, evidence, note = ("pending", "Structured Matrix equivalent", "", "Canonical support and structure-preserving writes/operations need implementation; dense-only helpers are reference behavior.")
            else:
                assert name in MAPPINGS, (relative, number, name)
                status, replacement, evidence, note = MAPPINGS[name]
            counts[status] = counts.get(status, 0) + 1
            evidence = (f"`{evidence}`. " if evidence else "") + note
            lines.append(f"| [`{name}`:{number}](../src/math/tensor/{relative}#L{number}) | {status} | {replacement} | {evidence} |")
        lines.append("")
    path, text = source(STRUCTURED)
    lines += ["## Public structured aliases", "", f"Source SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`.", "",
              "| Legacy type | Disposition | Required behavior |", "| --- | --- | --- |"]
    for number, line in enumerate(text, 1):
        match = re.match(r"pub type (\w+)", line)
        if match:
            implemented = match[1] not in ["SymmetricMatrix", "AntiSymmetricMatrix"]
            status = "partial" if implemented else "pending"
            counts[status] = counts.get(status, 0) + 1
            note = ("Storage::Diagonal / UpperTriangular / StrictUpperTriangular / LowerTriangular / StrictLowerTriangular on the common Matrix API; packed.rs covers all 17 representations, compact allocation, checked writes, views, copies and ordinary products. Canonical-entry initialization, specialized algebra, direct persistence and complete performance qualification remain pending."
                    if implemented else "Reflected canonical entries require additional alias, initialization and checked-write invariants; not implemented.")
            lines.append(f"| [`{match[1]}`:{number}](../src/math/tensor/{STRUCTURED}#L{number}) | {status} | {note} |")
    random_path, random_text = source(RANDOM)
    trait_start = next(i for i, line in enumerate(random_text) if line.startswith("pub trait TensorRandElement"))
    trait_end = next(i for i in range(trait_start + 1, len(random_text)) if random_text[i] == "}")
    lines += ["", "## Public random-fill capability", "",
              "| Legacy declaration | Disposition | Required behavior |", "| --- | --- | --- |"]
    for index in range(trait_start, trait_end):
        match = re.match(r"    fn (\w+)", random_text[index])
        if match:
            counts["pending"] += 1
            lines.append(f"| [`TensorRandElement::{match[1]}`:{index+1}](../src/math/tensor/{RANDOM}#L{index+1}) | pending | Explicit native and indexed random filling with preserved stream coordinates and validated distributions. |")
    advanced_path = ROOT / "src/advanced.rs"
    advanced_text = advanced_path.read_text().splitlines()
    trait_start = next(i for i, line in enumerate(advanced_text) if line.startswith("pub trait RawStorage"))
    trait_end = next(i for i in range(trait_start + 1, len(advanced_text)) if advanced_text[i] == "}")
    lines += ["", "## Advanced raw storage", "",
              f"Source SHA-256: `{hashlib.sha256(advanced_path.read_bytes()).hexdigest()}`.", "",
              "`advanced::RawStorage` exposes flat ordinal reads/writes, optional dense slices,",
              "collected entries and visitor traversal. The new API has checked mathematical",
              "point access, coherent selected observation and host mapping, but no public",
              "mutable native slice. This is a deliberate ownership boundary. Observations",
              "provide typed collected entries and a checked visitor in mathematical",
              "coordinates, including sparse/reversed/permuted forms without dense expansion.", "",
              "| Legacy declaration | Disposition | New meaning |", "| --- | --- | --- |"]
    for index in range(trait_start, trait_end):
        match = re.match(r"    fn (\w+)", advanced_text[index])
        if match:
            name = match[1]
            if name in ["stored_entries", "for_each_stored_entry"]:
                status, meaning = "mapped", "Observation.stored_entries / for_each_stored_entry: exact native values and mathematical coordinates; stored_entries.rs covers all 17 representations and sparse/strided forms. Sparse point reads never expand a dense cache. Performance qualification remains separate."
            else:
                status, meaning = "semantic", "Mathematical point access, independent typed observation or transactional native writes; no public escaping mutable slice."
            counts[status] = counts.get(status, 0) + 1
            lines.append(f"| [`RawStorage::{name}`:{index+1}](../src/advanced.rs#L{index+1}) | {status} | {meaning} |")
    lines += ["",
              "The old private generic tensor and layout modules are implementation references,",
              "not separately importable public layers. Public structured aliases above are",
              "included because their inherited methods remain externally callable.", "",
              "## Audit gate", "", f"Declarations and aliases: **{sum(counts.values())}**; " + ", ".join(f"{status}: {count}" for status, count in sorted(counts.items())) + ".", "",
              "Run `python3 tests/migration/audit_math_surface.py` to check that every current",
              "declaration and reviewed source hash still matches this map. Updating it requires",
              "explicit `--write`; this command never changes baseline assets.", ""]
    return "\n".join(lines)


def main():
    """Fail if the source surface or reviewed map changed without an audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write only the reviewed API map")
    arguments = parser.parse_args()
    expected = render()
    if arguments.write:
        DOCUMENT.write_text(expected)
    else:
        assert DOCUMENT.read_text() == expected, "Legacy math surface map is stale; review changed declarations."
    print("Legacy math API map: PASS (source inventory only; numerical baselines untouched)")


if __name__ == "__main__":
    main()
