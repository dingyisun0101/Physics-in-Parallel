# Downstream core code for review

These are unchanged excerpts from the revisions used in the compatibility audit.
They show existing scientific contracts, not implementations of the proposed
prepared API. The source links pin each excerpt to a commit. No downstream
source or production dependency was changed.

## OmniFluid: ordered physical phases

[src/physics.rs:614–631](https://github.com/dingyisun0101/OmniFluid/blob/d9f0ebee0a42fcef140ac64fe0f4eff1b9a52b84/src/physics.rs#L614-L631)

```rust
        particles.attribute_mut::<f64>(ATTR_A)?.fill(0.0);
        springs.apply(particles, ParticleSelection::AliveOnly)?;
        if let Some((archive, _)) = &self.archive_dynamics {
            archive_dynamics::apply_drag(particles, archive)?;
        }
        self.integrator.apply(particles, self.time_step)?;
        if let Some((archive, rng)) = &self.archive_dynamics {
            archive_dynamics::displace(particles, archive, rng, source_iteration)?;
        }
        self.boundary.apply(particles)?;
        if let Some(thermostat) = &mut self.thermostat {
            thermostat.apply(particles, self.time_step)?;
        }
        *stats = observe_stats(
            particles,
            springs,
            (source_iteration + 1) as f64 * self.time_step,
        )?;
```

The ordering is part of the model: clear acceleration, accumulate springs and
optional archive drag, integrate, optionally displace, apply boundaries, apply
the retained thermostat, then observe. Masks and topology updates precede this
excerpt. PiP's direct particle APIs continue to support this code. A prepared
particle phase must preserve this order, custom attributes, selection, and
thermostat counters. Selecting f32 also requires consistent mask and application
arithmetic; prepared particle dynamics are not implemented on this branch.

## DSES simulator: ordered replacement events

[src/replacement.rs:173–227](https://github.com/dingyisun0101/DSES-simulator/blob/c43f87cda5aae3f00cfbffdf450ffcf794ca3e38/src/replacement.rs#L173-L227)

```rust
    pub(crate) fn apply_preflighted(
        &self,
        space: &mut Space,
        abundance: &mut Abundance,
        interaction: &InteractionMatrix,
        batch: PairBatch<'_>,
        sweep: u64,
        workspace: &mut ReplacementWorkspace,
    ) -> usize {
        let mut replacements = 0;
        for pair in 0..batch.num_pairs() {
            // PiP resolves both endpoints to row-major site indices under the
            // lattice boundary, so no coordinate normalization happens here.
            let (source_site, target_site) = (batch.source_site(pair), batch.target_site(pair));
            let source = space.data()[source_site];
            let target = space.data()[target_site];
            if source == target {
                continue;
            }
            if let ReplacementConfig::Seeded { seed_taxon, .. } = self.config
                && source != seed_taxon
                && target != seed_taxon
            {
                continue;
            }

            let effective_target = match self.config {
                ReplacementConfig::RandomTarget { exclude_source, .. } => self
                    .sample_effective_target(workspace, source, exclude_source, sweep, pair)
                    .unwrap_or(target),
                ReplacementConfig::Pairwise { .. } | ReplacementConfig::Seeded { .. } => target,
            };
            let probability = interaction.coefficient(source, effective_target);
            let succeeds = probability >= 1.0
                || (probability > 0.0
                    && self
                        .rng
                        .unit_f64(sweep, DOMAIN_REPLACEMENT_BERNOULLI, pair as u64, 0, 0)
                        < probability);
            if succeeds {
                space.set_flat(target_site as isize, source);
                abundance[source] += 1;
                abundance[target] -= 1;
                if let Some(weighted_taxa) = workspace.weighted_taxa.as_mut() {
                    weighted_taxa
                        .set_weight(source, abundance[source])
                        .expect("validated abundance update cannot overflow weighted index");
                    weighted_taxa
                        .set_weight(target, abundance[target])
                        .expect("validated abundance update cannot overflow weighted index");
                }
                replacements += 1;
            }
        }
        replacements
```

Every successful event changes what the next event reads. Counts and the
weighted index update immediately, while the random coordinate retains the
global pair index. This cannot use simultaneous field assignment without
changing the model. Direct lattice, pairing, indexed RNG and integer APIs remain
usable. A future prepared ordered-event layer must retain this ordering and
exact counts; probability representation requires its own numerical checks.

## DSES dispatcher: requested and realized initial conditions

[studies/random_at_energy/src/preparation.rs:569–593](https://github.com/dingyisun0101/DSES-dispatcher/blob/5e872d4da36a107cfdc14ce6902d7f00e125846b/studies/random_at_energy/src/preparation.rs#L569-L593)

```rust
            let distribution = random_distribution_at_energy(
                &certificate.composition,
                energy,
                distribution_seed,
                tolerance,
                4096,
                8,
                60,
            )?;
            validate_target_support(&certificate.composition, &distribution)?;
            let achieved_energy = composition_energy(&certificate.composition, &distribution)?;
            let initial = InitialStateRecipe::Random {
                distribution: DistributionSource::Inline {
                    weights: distribution.clone(),
                },
                rng: ResolvedRng::new(initial_state_seed, RngMethod::IndexedSplitMix64),
            }
            .create(start.lattice.clone(), reference.species)?;
            let realized_frequencies = initial.frequencies();
            // A lattice that misses a reference survivor would start at infinite energy.
            if validate_target_support(&certificate.composition, &realized_frequencies).is_err() {
                continue;
            }
            let realized_energy =
                composition_energy(&certificate.composition, &realized_frequencies)?;
```

The dispatcher generates a composition, samples a finite lattice, then checks
the realized support and energy. Continuous composition and integer occupancy
are distinct. Ecological/GLV functions and the retry/seed policy belong to the
application stack. A PiP representation profile does not change their concrete
f64 arithmetic. These checks remain outside numerical backend execution.

## DSES analysis: native-time means and exact occupancy

[src/diagnostics/persistent_set_prediction.py:229–245](https://github.com/dingyisun0101/DSES-analysis/blob/b648114c6ed4f51710bfaf6c0f5909be3f772032/src/diagnostics/persistent_set_prediction.py#L229-L245)

```python
def _average(times, frequencies, start, end):
    if not np.isfinite([start, end]).all() or not times[0] <= start < end <= times[-1]:
        raise ValueError("Average window must be increasing and within saved time coordinates")
    first = int(np.searchsorted(times, start, side="right"))
    stop = int(np.searchsorted(times, end, side="left"))
    previous_time = start
    previous = _interpolate_row(times, frequencies, start)
    integrated = np.zeros(frequencies.shape[1])
    for index in range(first, stop, 2048):
        block_times = times[index : min(stop, index + 2048)]
        block = np.asarray(frequencies[index : min(stop, index + 2048)])
        dt = np.diff(np.r_[previous_time, block_times])
        left = np.vstack([previous, block[:-1]])
        integrated += np.sum((left + block) * (dt / 2)[:, None], axis=0)
        previous_time, previous = block_times[-1], block[-1]
    integrated += (previous + _interpolate_row(times, frequencies, end)) * (end - previous_time) / 2
    return integrated / (end - start)
```

[src/diagnostics/persistent_set_prediction.py:267–275](https://github.com/dingyisun0101/DSES-analysis/blob/b648114c6ed4f51710bfaf6c0f5909be3f772032/src/diagnostics/persistent_set_prediction.py#L267-L275)

```python
def _observed_mask(frequencies, case, indices=None):
    if case["model"] == "lattice":
        counts = case.get("native_counts")
        if counts is not None:
            return np.asarray(counts if indices is None else counts[indices]) >= 1
        # Positive lattice shares represent occupied sites; do not compare
        # normalized floating values with 1/L where rounding can erase one site.
        return frequencies > 0
    return frequencies >= case["cutoff"]
```

The analysis preserves saved time coordinates, interpolates window boundaries,
and uses exact native counts when available to decide final occupancy. It has
no direct PiP dependency. Existing artifacts remain compatible; f32 simulation
outputs would still need end-to-end accuracy fixtures. Python analysis precision
is an independent choice.

## fandong: simultaneous thresholds and integer Ising decisions

[core/src/system.rs:113–136](https://github.com/dingyisun0101/fandong/blob/81148f48dbaf4bbe5d2150b182db5e3779b3ed80/core/src/system.rs#L113-L136)

```rust
    pub fn step(&mut self) -> Result<StepSummary> {
        let iteration = self
            .iteration
            .checked_add(1)
            .ok_or(Error::IterationOverflow)?;
        self.changed_nodes.clear();
        let mut excited = 0;
        for (i, next) in self.next.iter_mut().enumerate() {
            *next = Microstate::from_condition(self.influences[i] > self.activation_thresholds[i]);
            excited += usize::from(*next == Microstate::Excited);
            if *next != self.states[i] {
                // Construction checks the largest possible ID before allocating this buffer.
                self.changed_nodes.push(i as u32);
            }
        }
        std::mem::swap(&mut self.states, &mut self.next);
        self.iteration = iteration;
        self.refresh_influences();
        Ok(StepSummary {
            iteration,
            excited,
            changed: self.changed_nodes.len(),
        })
    }
```

[core/src/ising.rs:145–181](https://github.com/dingyisun0101/fandong/blob/81148f48dbaf4bbe5d2150b182db5e3779b3ed80/core/src/ising.rs#L145-L181)

```rust
    /// One simultaneous zero-temperature sweep, with zero field mapped to -1.
    pub fn step(&mut self) -> Result<()> {
        let iteration = self
            .iteration
            .checked_add(1)
            .ok_or(Error::IterationOverflow)?;
        self.local.copy_from_slice(&self.fields);
        for (_, nodes, ()) in self.edges.iter() {
            let [i, j] = [nodes.nodes[0], nodes.nodes[1]];
            self.local[i] += i64::from(self.spins[j]);
            self.local[j] += i64::from(self.spins[i]);
        }
        for (out, &field) in self.next.iter_mut().zip(&self.local) {
            *out = if field > 0 { 1 } else { -1 };
        }
        std::mem::swap(&mut self.spins, &mut self.next);
        self.iteration = iteration;
        Ok(())
    }

    /// Exact conventional single-configuration Hamiltonian.
    pub fn energy(&self) -> i128 {
        let bonds: i128 = self
            .edges
            .iter()
            .map(|(_, nodes, ())| {
                -i128::from(self.spins[nodes.nodes[0]]) * i128::from(self.spins[nodes.nodes[1]])
            })
            .sum();
        bonds
            - self
                .fields
                .iter()
                .zip(&self.spins)
                .map(|(&h, &s)| i128::from(h) * i128::from(s))
                .sum::<i128>()
    }
```

The threshold model requires strict `>`, simultaneous decisions and the original
binary64 threshold boundaries. The Ising model uses integer decision fields and
i128 energy. Analytic real fields and decision-equivalent integer fields remain
distinct. Existing direct APIs support this stack. Prepared graph reductions and
decision operators remain future work; narrowing thresholds to f32 or energy to
a GPU-supported integer width is not an automatic compatible migration.

## DSES archived: historical sequential sweep

[src/models/eco_system.rs:96–110](https://github.com/dingyisun0101/DSES-archived/blob/26bc00e0b6994afed77554326cf36be1dd7df6c4/src/models/eco_system.rs#L96-L110)

```rust
    /// One Monte Carlo sweep: for each deme, attempt an event decided by `decider`.
    /// Returns `false` if the run should terminate (only one nonzero taxon remains).
    pub fn evolve_once(&mut self) -> bool {
        let sweep = self.num_deme;
        let (sources, targets) = self.rpg.random(sweep);

        for step in 0..sweep {
            let coord_i = sources.get_vector(step);
            let coord_j = targets.get_vector(step);
            self.decide(&coord_i, &coord_j);
        }

        // return the continue/stop flag
        self.table.tick()
    }
```

This historical code uses its own numerical infrastructure and has no direct
PiP dependency. It confirms the sequential event model, but it is not an active
consumer build or evidence of a completed migration.

## Review decisions

- Keep direct public layers available alongside model preparation.
- Keep simultaneous assignments and ordered events explicit and distinct.
- Keep scientific phase order, random coordinates, integer counts and decision
  boundaries in the public numerical contracts.
- Keep studies, retries, artifact policy and analysis outside PiP execution.
- Require complete same-representation numerical checks before moving each
  remaining family to prepared execution.

[Qualification and coverage](MIGRATION-QUALIFICATION.md) records the original
consumer comparisons. The [boundary follow-up](BOUNDARY-QUALIFICATION.md) reran
all four Rust consumer suites against the refactor with identical successful
test sets. Python analysis results remain from the earlier qualification.

