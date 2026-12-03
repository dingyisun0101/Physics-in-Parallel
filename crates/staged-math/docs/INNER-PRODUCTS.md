# Bilinear and Hermitian pairings

Use `bilinear_inner_product` to sum corresponding entry products. Use
`hermitian_inner_product` to conjugate each left entry before multiplying.
These methods work on Vector and on Tensor of any order, including an order-zero
tensor. They return Scalar in the unchanged numeric domain and representation.
For Complex, a pairing of two different objects generally remains Complex;
use a real-valued norm method when that is the desired mathematical operation.

Corresponding argument positions must have exactly the same ordered index sets.
Local axis names may differ. There is no broadcasting or automatic axis
permutation. Reindex or permute explicitly when correspondence should change.
An empty collection has pairing zero. An order-zero tensor has one entry, so its
pairing consists of one product, accumulated from the additive identity.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{NewObject, WriteResultTo, domain::Real, input};
use staged_math::execution::ExecutionContext;
use staged_math::tensor::{Axis, Tensor};

let environment = ExecutionContext::cpu()?;
let left = Tensor::<Real>::from_initializer(
    [Axis::with_length(2).and_then(|declared_axis| declared_axis.with_name("row"))?, Axis::with_labels(["x", "y"]).and_then(|declared_axis| declared_axis.with_name("component"))?],
    input::native_values(vec![1_f64, 2., 3., 4.]),
)?;
let right = Tensor::<Real>::from_initializer(
    [Axis::with_length(2).and_then(|declared_axis| declared_axis.with_name("sample"))?, Axis::with_labels(["x", "y"]).and_then(|declared_axis| declared_axis.with_name("direction"))?],
    input::native_values(vec![2_f64, 3., 4., 5.]),
)?;
let pairing = (&left).write_result_to(NewObject).bilinear_inner_product(&right)?;
let pairing = pairing.initialize(&environment)?;
assert_eq!(pairing.observe()?.native_value::<f64>()?, 40.);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

The fold starts at positive zero and visits entries in the left object's declared
logical order. Integer execution checks every multiplication and partial sum.
Real/Complex execution checks the completed fold: once a component becomes
nonfinite, subsequent componentwise additions cannot make it finite again. A
failed field fold replays checked operations against the same immutable inputs
to locate its first failure. No invalid result is published. A final finite
value cannot excuse an overflowing intermediate. Reversed/strided views retain
their declared order, and errors identify the corresponding original labels.
Scalar representation, conjugation and contiguous addressing are selected outside
the native loop. The fused CPU kernel uses constant numerical accumulation
scratch and does not allocate a full product array. Sparse operands are read
directly; current sparse traversal still visits logical entries and has separate
performance work pending.

A full, unpermuted nonreflected compact owner supplies its stored entries in
logical order. Equal supports pair their canonical slices directly; mixed
supports visit the smaller compact support and read the other operand at those
logical coordinates. Implicit positive-zero products are omitted. Explicitly
stored zeros are still evaluated, and no partial sums are reassociated. Aliases
and reflected pairs without this proof retain logical traversal. Thus a full
million-entry diagonal pairing uses O(n) work and constant accumulation scratch,
rather than visiting its n² logical matrix positions. This optimization preserves
the fold's result bits and first-failure coordinates under the finite-value policy.

All four field representations and all twelve integer representations are
supported. Integer result bounds enclose every partial sum; declare appropriate
lifetime bounds or a representation as with other integer operations. Boolean
has no numerical pairing. Already bound field widths cannot silently change.

A borrowed source with `NewObject` keeps its owner. Moving the source into that
writer consumes it on success and returns `OperationFailure` with the unchanged
source on failure. An existing Scalar destination supplies checked storage. A
Tensor cannot change its frontend role into Scalar in place.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{NewObject, WriteResultTo, domain::Real, input};
use staged_math::execution::ExecutionContext;
use staged_math::scalar::Scalar;
use staged_math::tensor::{Axis, Vector};

let environment = ExecutionContext::cpu()?;
let velocity = Vector::<Real>::from_initializer(
    Axis::with_labels(["x", "y"]).and_then(|declared_axis| declared_axis.with_name("component"))?, input::native_values(vec![3_f32, 4.]),
)?.initialize(&environment)?;
let mut squared_speed = Scalar::from_initializer(input::native_value(0_f32))?
    .initialize(&environment)?;
(&velocity).write_result_to(&mut squared_speed).hermitian_inner_product(&velocity)?;
assert_eq!(squared_speed.observe()?.native_value::<f32>()?, 25.);
let independent = velocity.try_clone()?;
let pairing = independent.write_result_to(NewObject).bilinear_inner_product(&velocity)?;
assert_eq!(pairing.observe()?.native_value::<f32>()?, 25.);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Supplied definition destinations produce ScalarUpdate recipes for an ordered or
simultaneous UpdatePlan. They do not execute during construction. Ready supplied
writes compute and validate before publication, preserving the destination on a
numerical, index or binding error. Vector delegates to the same fused primitive.
The current implementation is CPU execution; ready GPU operands use managed
readback, whose transport buffers and synchronization are additional costs.
