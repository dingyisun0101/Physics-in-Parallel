# Mathematical labels and regular views

`Axis::with_length(4).and_then(|declared_axis| declared_axis.with_name("site"))` declares labels 1 through 4.
`Axis::with_integer_indices(-2..=2).and_then(|declared_axis| declared_axis.with_name("site"))` declares five signed labels.
`Axis::with_labels(["x", "y", "z"]).and_then(|declared_axis| declared_axis.with_name("component"))` declares three categorical
labels in that order. Names identify local argument slots; equal names do not
automatically align, contract or broadcast objects. Mathematical compatibility
compares the ordered index sets in corresponding slots.

`Axis::with_index_progression(7, -2, 4).and_then(|declared_axis| declared_axis.with_name("site"))` declares labels 7, 5, 3, 1.
The arguments are first label, signed nonzero step and cardinality. Every label
must fit i128; this metadata range does not choose the representation of tensor
elements. Zero cardinality is an explicit empty axis. Unit-step and singleton
axes have canonical consecutive-index metadata.

Use `Selection` to state which arguments remain:

```rust
use staged_math::tensor::Selection;
let reversed_odd_sites = Selection::new()
    .select_progression("site", 7, -2, 4)?;
let one_component = Selection::new().fix_index("component", "y")?;
# Ok::<(), staged_math::Error>(())
```

`select_progression` visits the stated labels in exactly that order. All nonempty
selected labels must exist on the source integer axis. Zero step, an absent
intermediate label, overflow, unknown axis and repeated selection of an axis
report errors. An empty progression selects no values; its requested origin need
not occur on the source. Integer selectors are rejected on categorical axes.

`select_range("site", 1..=5)` retains the inclusive label interval in the source's
declared order. Both endpoints must occur. On labels 7, 5, 3, 1 the result is
5, 3, 1. `fix_index` removes an argument; it never silently reduces an axis to a
length-one axis. Permutations reorder arguments and preserve their labels.

Definition views share mathematical identity and bind with the underlying owner.
Ready views borrow that owner. Copies and result operations create independent
owners. Selected writes preserve unselected values, fixed representation and
lifetime requirements. Interleaved odd/even selections can be split mutably when
their actual coordinate sets are disjoint; intersecting or reversed aliases
cannot. Retained transitions use the same exact containment and overlap rules,
including constraints declared on permanent aliases.

Logical observation, mapping, summation and encoded data use the declared order,
with the last argument varying fastest. Raw storage offsets are private. A
negative label step does not itself specify a hardware address direction: a
newly initialized descending axis and a reversed view can have different storage
layouts while exposing the same mathematical index set.

Encoded axes preserve full-width integer origins and steps as decimal strings
under the optional Serde feature. Restoring an encoded view restores its selected
values and logical axes as an independent object, not as an alias of an unsaved
parent allocation.

## Element access

Definitions expose `element_view`, which returns a scalar definition sharing the
selected mathematical identity. Matrix coordinates are row then column; Vector
coordinates are component labels. A Tensor accepts named coordinates in any
order, with exactly one index for each axis.

Ready owners expose `observe_element` and `write_native_element`. Observation
returns an independent scalar observation; native writes validate the owner's
fixed representation and lifetime bounds before changing the selected entry.
Matrix and Vector observations expose `native_value_at`; Tensor observations
accept named coordinates. Access never casts values. A logical one-entry
observation does not promise a one-entry physical GPU transfer: compute owns
readback, caching and coherence.

## Explicit renaming and reindexing

`renamed_view` changes local names in a definition alias, simultaneously. Unknown
or repeated source names, empty names and collisions in the final names error.
This supports a Gram product: rename the transposed matrix's remaining sample
axis to `dual_sample` so its two free slots have distinct local names.

`reindexed_view` explicitly replaces the ordered labels of each argument while
preserving every argument's cardinality. The value at ordinal k receives the new
label at ordinal k; no numerical permutation is implied. This can deliberately
relabel components 1, 2, 3 as x, y, z. Changing argument order uses permutation.

`axis_renaming(...).write_result_to(NewObject)` and
`axis_reindexing(...).write_result_to(NewObject)` create
independent definitions or ready owners. Consuming forms return the original
source on failure. Reindexing cannot resize, cast or edit an initialized owner's
binding. Mutable aliases and retained updates continue to refer to the original
owner's coordinates even when their local names or labels differ.
