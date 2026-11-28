# 7. Particle state

**Outcome:** initialize and mutate canonical particle state while preserving its
invariants. Use the chapter 3 simulation as a complete working reference.

## State and attributes

`PhysObj` is the ordinary particle state. The model prelude supplies canonical
attribute identifiers:

| Attribute | Meaning |
| --- | --- |
| `ATTR_R` | Position vectors. |
| `ATTR_V` | Velocity vectors. |
| `ATTR_A` | Acceleration accumulated for the next integration step. |
| `ATTR_M`, `ATTR_M_INV` | Mass and inverse mass. |
| `ATTR_ALIVE`, `ATTR_RIGID` | Model selection and fixed-body flags. |

`create_template(dim, count)` creates the canonical state. Typed accessors return
universal vector lists and report incompatible state through `ParticleStateError`.
Use the normal model APIs before reaching for heterogeneous raw attributes.

## Complete initialization example

```rust
use physics_in_parallel::prelude::models::{
    ATTR_A, ATTR_R, create_template, is_alive, set_mass, set_rigid,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut particles = create_template(2, 2)?;
    particles.set_attribute_vector(ATTR_R, 0, &[0.25, 0.5])?;
    particles.set_attribute_vector(ATTR_R, 1, &[0.75, 0.5])?;
    set_mass(&mut particles, 0, 2.0)?;
    set_rigid(&mut particles, 1, true)?;
    particles.attribute_mut::<f64>(ATTR_A)?.fill(0.0);
    assert!(is_alive(&particles, 0)?);
    Ok(())
}
```

Use `set_mass` to validate and update mass and inverse mass together. Directly
changing one column can make the state inconsistent. Use rigid flags for fixed
bodies rather than inventing incompatible mass values.

## Selection and ownership

A force, thermostat, and observer may have different requirements for selected
particles. Force routines permit zero inverse mass; kinetic observers and
thermostats require positive finite inverse mass for included particles. Check
`ParticleSelection` and the operation contract rather than assuming every
method treats dead or rigid particles identically.

Borrow columns for local calculations; avoid copying an entire particle system
merely to inspect one attribute. Keep model state in one owner. If a workflow
runner records the state, expose the canonical payload rather than a second
unsynchronized copy.

Changing particle positions invalidates neighbor geometry. Changing alive flags
can alter which results are scientifically meaningful. Preserve such changes in
saved state and analysis metadata when they affect comparisons.

For full construction, borrowing, and error details, use the
[models API](https://docs.rs/physics_in_parallel/4.2.0-alpha/physics_in_parallel/models/index.html).

---

**Previous:** [6. Spaces, lattices, and pairs](6-spaces-lattices-and-pairs.md) · **Guide index:** [Documentation](../README.md)

**Next:** [8. Forces, integration, and thermostats](8-forces-integration-and-thermostats.md)
