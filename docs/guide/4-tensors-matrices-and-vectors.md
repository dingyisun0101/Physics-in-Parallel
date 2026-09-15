# 4. Tensors, matrices, and vectors

**Outcome:** choose and operate on containers without depending on their internal
storage. This chapter is independent of the particle example.

## Select the mathematical type

| Type | Shape | Typical use |
| --- | --- | --- |
| `Tensor<T>` | Arbitrary rank | Scalar fields and general multidimensional data. |
| `Matrix<T>` | Rows × columns | Linear operators and matrix products. |
| `VectorList<T>` | Number of vectors × dimension | Particle coordinates or batches of vectors. |

Every constructor selects `Backend::Dense` or `Backend::Sparse` explicitly.
Dense storage suits occupied contiguous data. Sparse storage saves stored values
when zeros are common, but does not make every logical operation cheap.

## Construct and multiply matrices

This complete program can replace `src/main.rs` in the chapter 3 project:

```rust
use physics_in_parallel::math::{Backend, Matrix};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Matrix::from_values(2, 3, Backend::Dense, vec![1_i64, 2, 3, 4, 5, 6])?;
    let b = Matrix::from_values(3, 2, Backend::Dense, vec![7_i64, 8, 9, 10, 11, 12])?;
    let mut output = Matrix::zeros(2, 2, Backend::Sparse)?;
    a.matmul_into(&b, &mut output)?;
    assert_eq!(output.get(0, 0)?, 58);
    assert_eq!(output.get(0, 1)?, 64);
    assert_eq!(output.get(1, 0)?, 139);
    assert_eq!(output.get(1, 1)?, 154);
    assert_eq!(output.backend(), Backend::Sparse);
    Ok(())
}
```

`multiply` is elementwise multiplication; `matmul` is matrix multiplication.
Do not substitute one for the other. Allocating operations preserve the
receiver's backend, while `*_into` methods preserve the caller's output backend.
PiP does not switch representations automatically.

## Builders and coordinates

`empty` returns a safe builder. Dense builders must initialize every logical
element before `finish`; sparse unwritten elements are implicit zeros. Use `zeros`
or `filled` when those initial values express the intended state.

Basic access uses coordinates and returns values. Use `VectorList::vector_into`
and `axis_into` when a caller-owned slice avoids repeated allocation. Note that
`VectorList::zeros(dim, num_vectors, backend)` takes dimension before count,
while its reported shape is `[num_vectors, dim]`.

Shape errors are explicit. For output-reuse arithmetic, shape validation occurs
before mutation. A panic in arithmetic or a user callback is not a rollback
contract. Check the method's documented error and mutation semantics.

## Understand sparse costs

Sparse storage keeps an explicit representation choice. A general map can turn
implicit zeros into nonzeros; division must observe `0 / 0`. Such operations may
visit the full logical domain. `values()` also traverses logical values. Estimate
result occupancy, not only input occupancy, before selecting a backend.

Read each rustdoc method's complexity and result-backend sections. Use
[performance contracts](../PERFORMANCE.md#sparse-costs) for details, and reserve
[raw storage](11-advanced-extensions.md) for a justified backend-sensitive path.

---

**Previous:** [3. Your first simulation](3-first-simulation.md) · **Guide index:** [Documentation](../README.md)

**Next:** [5. Randomness and sampling](5-randomness-and-sampling.md)
