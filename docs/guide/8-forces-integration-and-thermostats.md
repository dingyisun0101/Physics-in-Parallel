# 8. Forces, integration, and thermostats

**Outcome:** compose physical operations into an explicit numerical method.
Read particle-state invariants first; the complete loop remains in chapter 3.

## Define forces and their identity

`Spring` and `PowerLawDecay` are validated immutable laws. Their networks identify
interactions by particle pairs. Inserting an existing pair replaces the previous
law and returns it; it does not create an unnoticed duplicate interaction.
Bulk insertion validates before committing, and deserialization rejects duplicate
pairs. Keep cutoff and range choices consistent with the intended science.

Forces accumulate into acceleration. Clear acceleration once at the start of a
step, then apply all intended force contributions before integrating. Clearing
between different force modules would discard earlier contributions; never
clearing would accumulate contributions from previous timesteps.

## Choose an integrator and operator order

`ExplicitEuler` and `SemiImplicitEuler` are different numerical methods.
Semi-implicit Euler updates velocity before using it for the position update.
Do not switch integrators as an undocumented performance optimization.

The chapter 3 sequence is:

```text
zero acceleration → accumulate springs → semi-implicit Euler
                  → reflecting walls → Langevin thermostat → optional observation
```

The application owns the timestep, splitting order, and stopping rules. Adding
more operations does not turn this sequence into a higher-order integrator.
Compare against analytical motion, conservation properties, or timestep
convergence appropriate to the physical model.

## Thermostat and reproducibility

A `LangevinThermostat` holds a resolved RNG and continuation state. Construct it
once for a continuing simulation, rather than restarting it every iteration.
Preserve its selected particles, parameters, seed/method, and stochastic state
when claiming exact restart. A snapshot of coordinates alone is insufficient.

Thermostat amplitude validation occurs before mutation; invalid inputs preserve
velocities and the thermostat counter. Custom callbacks can have side effects
outside an operation's state-rollback guarantee. Read the concrete method's
contract before treating every error as transactional.

## Observe without changing dynamics

Use `kinetic_summary` when energy, temperature, and population are needed together.
It shares traversal work and avoids redundant particle-column copies. Observations
should not consume dynamics RNG streams or silently advance state. Large kinetic
reductions use fixed blocks; their rounding may differ from one sequential sum.

The library's [correctness suite](../CORRECTNESS.md) includes independent Euler,
force, Langevin, and trajectory references. It validates those operations, not
an arbitrary application's complete physical model.

---

**Previous:** [7. Particle state](7-particle-state.md) · **Guide index:** [Documentation](../README.md)

**Next:** [9. Serialization and NumPy](9-serialization-and-numpy.md)
