# 12. AI-assisted integration

**Outcome:** use AI to integrate PiP with less numerical scaffolding and fewer
invented APIs. **All AI agents must first read [docs/AGENTS.md](../AGENTS.md).**

## Give the agent a scientific contract

Supply the PiP version, relevant model or numerical code, units, shapes, backend
choice, RNG specification, pool owner, and one trusted small reference result.
Name the relevant guide and rustdoc methods instead of pasting the whole library.

A useful request is:

> Replace this application's hand-written dense matrix product with PiP's
> public Matrix API. Preserve f64 input, row/column order, and numerical tolerance.
> Reuse the destination allocation in the existing loop. Keep the current Rayon
> pool and validate the result against our small reference matrix.

The agent should use `Matrix` and `matmul_into`, verify shape and backend
contracts, and keep the application-owned loop and scientific checks. It should
not implement a new matrix engine or guess a SIMD API.

## Expose scientific choices once

PiP takes validated runtime values. Your application owns configuration structs,
JSON parsing, CLI options, or workflow adapters. After integration, existing
configuration can expose timestep, laws, sampling, and observations without
rewriting numerical machinery for every experiment.

PiP alone does not translate study JSON into a runnable task graph. If a project
also uses a workflow runner, that runner owns experiment expansion, dependencies,
recording, and execution; the adapter passes resolved values and seeds to PiP.
Keep those ownership boundaries visible to the agent.

## Migrate an existing simulation

The [migration procedure](../AGENTS.md#migrate-an-existing-project-to-pip) covers
inventory, baselines, mapping containers and physical laws, RNG and threading,
serialization, validation, and cutover. Keep numerical and physical equivalence
separate from successful compilation.

Changing representation can expose a precision, accumulation-order, or indexing
assumption. Changing RNG algorithms does not preserve a sequence merely because
the seed stayed the same. Record justified tolerances and intended differences.

## Keep the context focused

Use the [API index](../reference/api-index.md) to load only the owning public
contract. Retain one canonical example and a small validation case. This can
reduce the code and context an agent generates and repeatedly debugs; actual
token savings depend on the project and task.

Ask the agent to report concrete changes, checks, measured errors, and any limits.
A completed simulation does not prove the equations, integrator, or parameter
choices are scientifically appropriate.

---

**Previous:** [11. Advanced extensions](11-advanced-extensions.md) · **Guide index:** [Documentation](../README.md)

**Next:** [Migration instructions](../AGENTS.md#migrate-an-existing-project-to-pip) · [Examples](../EXAMPLES.md)
