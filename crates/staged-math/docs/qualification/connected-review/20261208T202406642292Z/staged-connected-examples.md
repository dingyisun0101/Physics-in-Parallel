# Executed connected API examples

These are the twelve accepted examples updated to the implemented grammar.
The final example includes a temporary canonical input fixture and removes it afterwards.

## 1. Declaration, labelled vector/scalar, deferred algebra, late attachment, materialization and observation

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let cartesian_components = Axis::with_labels(["x", "y", "z"])?
        .with_name("component")?;
    let mut displacement = Vector::declare(cartesian_components)?;
    let mut scale_factor = Scalar::declare()?;

    let scaled_displacement = (&displacement)
        .scalar_multiplication(&scale_factor)
        .write_result_to(NewObject)?;
    let mut displacement_length = (&scaled_displacement)
        .euclidean_norm()
        .write_result_to(NewObject)?;

    // Supply inputs later, after defining the calculation.
    displacement.with_initializer(real!([3, 4, 0]))?;
    scale_factor.with_initializer(real!(2))?;

    let execution_context = ExecutionContext::cpu()?;
    displacement_length.materialize(&execution_context)?;

    let length_observation = displacement_length.observe()?;
    let length = length_observation.native_value::<f32>()?;
    assert_eq!(length, 10.0);
    Ok(())
}
```


## 2. Joint inputs and multiple observable objects, reusable prepared runs and explicit precision

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let cartesian_components = Axis::with_labels(["x", "y", "z"])?;
    let displacement = Vector::declare(cartesian_components)?
        .with_representation::<f64>()?;
    let scale_factor = Scalar::declare()?;

    let scaled_displacement = (&displacement)
        .scalar_multiplication(&scale_factor)
        .write_result_to(NewObject)?;
    let displacement_length = (&scaled_displacement)
        .euclidean_norm()
        .write_result_to(NewObject)?;

    let calculation = State::declare()
        .include(&displacement)
        .include(&scale_factor)
        .include(&scaled_displacement)
        .include(&displacement_length);

    // Later: collect all inputs for this run in one place.
    let inputs = Initializers::new()
        .with_initializer(&displacement, real!([3, 4, 0]))?
        .with_initializer(&scale_factor, real!(2))?;

    let execution_context = ExecutionContext::cpu()?;
    let prepared_calculation = calculation.prepare_from(inputs, &execution_context)?;
    assert_eq!(prepared_calculation.representation_of(&scale_factor)?, "f64");

    let calculation_run = prepared_calculation.instantiate()?;

    let original_observation = calculation_run.observe(&displacement)?;
    let scaled_observation = calculation_run.observe(&scaled_displacement)?;
    let length_observation = calculation_run.observe(&displacement_length)?;

    assert_eq!(original_observation.native_values::<f64>()?, &[3.0, 4.0, 0.0]);
    assert_eq!(scaled_observation.native_values::<f64>()?, &[6.0, 8.0, 0.0]);
    assert_eq!(length_observation.native_value::<f64>()?, 10.0);
    Ok(())
}
```


## 3. Numerical domain, integer bounds, representation/storage conversions and errors

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let mut particle_count = Scalar::declare()?
        .with_integer_bounds(IntegerBounds::inclusive(0..=1_000)?)?;
    particle_count.with_initializer(integer!(300))?;

    let count_as_real = (&particle_count)
        .exact_conversion::<f32>()
        .write_result_to(NewObject)?;

    let mut count_as_byte = (&count_as_real)
        .exact_conversion::<u8>()
        .write_result_to(NewObject)?;

    let mut calculation = State::declare()
        .include(&particle_count)
        .include(&count_as_real);

    let execution_context = ExecutionContext::cpu()?;
    // Check the invalid conversion before binding the successful graph in place.
    let conversion_error = count_as_byte
        .materialize(&execution_context)
        .expect_err("300 cannot be represented by u8");

    assert_eq!(conversion_error.kind(), ErrorKind::Overflow);
    println!("{conversion_error}");

    calculation.materialize(&execution_context)?;

    assert_eq!(calculation.representation_of(&particle_count)?, "u16");
    assert_eq!(calculation.representation_of(&count_as_real)?, "f32");

    let integer_observation = calculation.observe(&particle_count)?;
    let real_observation = calculation.observe(&count_as_real)?;
    assert_eq!(integer_observation.native_value::<u16>()?, 300);
    assert_eq!(real_observation.native_value::<f32>()?, 300.0);

    Ok(())
}
```


## 4. Borrowed, consuming, supplied and in-place operations with retained updates

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let mut heating_power = Scalar::declare()?;
    heating_power.with_initializer(real!(3))?;

    let mut cooling_power = Scalar::declare()?;
    cooling_power.with_initializer(real!(1))?;

    let mut time_interval = Scalar::declare()?;
    time_interval.with_initializer(real!(0.5))?;

    let mut stored_energy = Scalar::declare()?;
    stored_energy.with_initializer(real!(10))?;

    let mut heat_increment = Scalar::declare()?;
    heat_increment.with_initializer(real!(0))?;

    // Borrow the sources and describe an independent result.
    let net_power = (&heating_power)
        .scalar_subtraction(&cooling_power)
        .write_result_to(NewObject)?;

    // Consume the intermediate handle into the next expression.
    let transferred_heat = net_power
        .scalar_multiplication(&time_interval)
        .write_result_to(NewObject)?;

    // Describe a write into a designated existing object.
    let calculate_increment = (&transferred_heat)
        .assignment()
        .write_result_to(&mut heat_increment)?;

    // Describe an update of the source object itself.
    let accumulate_energy = (&mut stored_energy)
        .scalar_addition(&heat_increment)
        .write_result_to(ThisObject)?;

    let mut evolution = UpdatePlan::ordered((
        calculate_increment,
        accumulate_energy,
    ));

    let execution_context = ExecutionContext::cpu()?;
    evolution.materialize(&execution_context)?;

    let initial_observation = evolution.observe(&stored_energy)?;
    assert_eq!(initial_observation.native_value::<f32>()?, 10.0);

    for expected_energy in [11.0_f32, 12.0] {
        evolution.execute()?;
        let energy_observation = evolution.observe(&stored_energy)?;
        assert_eq!(energy_observation.native_value::<f32>()?, expected_energy);
    }

    assert_eq!(evolution.completed_steps()?, 2);
    Ok(())
}
```


## 5. Tensor argument algebra, indexing, views and checked shared identity

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let sites = Axis::with_integer_indices(-1..=1)?.with_name("site")?;
    let components = Axis::with_labels(["x", "y", "z"])?
        .with_name("component")?;

    let mut positions = Tensor::declare([sites, components])?;
    positions.with_initializer(real!([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]))?;

    let y_selection = Selection::new().fix_index("component", "y")?;
    let y_components = positions.view(y_selection.clone())?;
    let central_y = y_components.element_view([
        ("site", Index::Integer(0)),
    ])?;

    let mut y_translation = Tensor::declare(y_components.axes().to_vec())?;
    y_translation.with_initializer(constant(real!(10)))?;

    let translate_y = {
        let mut selected_components = positions.view_mut(y_selection)?;
        (&mut selected_components)
            .tensor_addition(&y_translation)
            .write_result_to(ThisObject)?
    };

    let mut evolution = State::declare()
        .include(&positions)
        .include(&y_components)
        .include(&central_y)
        .with_transition(UpdatePlan::ordered((translate_y,)));

    let execution_context = ExecutionContext::cpu()?;
    evolution.materialize(&execution_context)?;

    let initial_y_observation = evolution.observe(&y_components)?;
    evolution.execute()?;

    let positions_observation = evolution.observe(&positions)?;
    let updated_y_observation = evolution.observe(&y_components)?;
    let central_y_observation = evolution.observe(&central_y)?;

    assert_eq!(positions_observation.native_values::<f32>()?, &[
        1.0, 12.0, 3.0,
        4.0, 15.0, 6.0,
        7.0, 18.0, 9.0,
    ]);
    assert_eq!(updated_y_observation.native_values::<f32>()?, &[12.0, 15.0, 18.0]);
    assert_eq!(central_y_observation.native_value::<f32>()?, 15.0);

    // Earlier observations remain snapshots of their observation time.
    assert_eq!(initial_y_observation.native_values::<f32>()?, &[2.0, 5.0, 8.0]);
    Ok(())
}
```


## 6. Dense/sparse/compact linear systems and reusable factorization

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let equations = Axis::with_integer_indices(-1..=1)?
        .with_name("equation")?;
    let unknowns = equations.clone().with_name("unknown")?;
    let execution_context = ExecutionContext::cpu()?;

    // Repeat the same mathematical calculation with three storage choices.
    for coefficient_storage in [
        Storage::Dense,
        Storage::Sparse,
        Storage::Symmetric,
    ] {
        let mut stiffness = Matrix::declare(equations.clone(), unknowns.clone())?
            .with_storage(coefficient_storage)?;
        stiffness.with_initializer(real!([
            [ 2, -1,  0],
            [-1,  2, -1],
            [ 0, -1,  2],
        ]))?;

        let mut end_load = Vector::declare(equations.clone())?;
        end_load.with_initializer(real!([1, 0, 1]))?;

        let mut central_load = Vector::declare(equations.clone())?;
        central_load.with_initializer(real!([0, 2, 0]))?;

        let factors = (&stiffness)
            .cholesky_factorization()
            .with_dense_workspace()
            .write_result_to(NewObject)?;

        let displacement_under_end_load = (&factors)
            .linear_solve(&end_load)
            .write_result_to(NewObject)?;
        let displacement_under_central_load = (&factors)
            .linear_solve(&central_load)
            .write_result_to(NewObject)?;

        let mut equilibrium = State::declare()
            .include(&displacement_under_end_load)
            .include(&displacement_under_central_load);
        equilibrium.materialize(&execution_context)?;

        for (displacement, expected) in [
            (&displacement_under_end_load, [1.0_f32, 1.0, 1.0]),
            (&displacement_under_central_load, [1.0_f32, 2.0, 1.0]),
        ] {
            let observation = equilibrium.observe(displacement)?;
            for (actual, expected) in observation
                .native_values::<f32>()?
                .iter()
                .zip(expected)
            {
                assert!((actual - expected).abs() < 1e-5_f32);
            }
        }
    }
    Ok(())
}
```


## 7. Coordinate spaces, bases, general maps and explicit metrics

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let cartesian_space = CoordinateSpace::declare(
        Axis::with_labels(["x", "y"])?.with_name("cartesian_component")?,
    );
    let local_space = CoordinateSpace::declare(
        Axis::with_labels(["u", "v"])?.with_name("local_component")?,
    );

    let mut oblique_basis = Basis::declare(local_space.clone(), cartesian_space.clone())?;
    oblique_basis.with_initializer(real!([[1, 1], [0, 1]]))?;

    let mut local_coordinates = Vector::declare(local_space.coordinate_axis().clone())?;
    local_coordinates.with_initializer(real!([2, 3]))?;

    let cartesian_displacement = (&oblique_basis)
        .linear_combination(&local_coordinates)
        .write_result_to(NewObject)?;

    let recovered_coordinates = (&oblique_basis)
        .coordinates_in_basis(&cartesian_displacement)
        .write_result_to(NewObject)?;

    let mut cartesian_metric = MetricTensor::declare(cartesian_space.clone())?;
    cartesian_metric.with_initializer(real!([[1, 0], [0, 1]]))?;

    let local_metric = (&cartesian_metric)
        .basis_transformation(&oblique_basis)
        .write_result_to(NewObject)?;

    let squared_length_in_cartesian = (&cartesian_metric)
        .squared_norm(&cartesian_displacement)
        .write_result_to(NewObject)?;
    let squared_length_in_local = (&local_metric)
        .squared_norm(&local_coordinates)
        .write_result_to(NewObject)?;

    let mut projection = LinearMap::declare(cartesian_space.clone(), cartesian_space)?;
    projection.with_initializer(real!([[1, 0], [0, 0]]))?;
    let projected_displacement = (&projection)
        .linear_transformation(&cartesian_displacement)
        .write_result_to(NewObject)?;

    let mut state = State::declare()
        .include(&cartesian_displacement)
        .include(&recovered_coordinates)
        .include(&projected_displacement)
        .include(&squared_length_in_cartesian)
        .include(&squared_length_in_local);
    state.materialize(&ExecutionContext::cpu()?)?;

    for (vector, expected) in [
        (&cartesian_displacement, [5.0_f32, 3.0]),
        (&recovered_coordinates, [2.0_f32, 3.0]),
        (&projected_displacement, [5.0_f32, 0.0]),
    ] {
        let observation = state.observe(vector)?;
        for (actual, expected) in observation.native_values::<f32>()?.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5_f32);
        }
    }
    for squared_length in [&squared_length_in_cartesian, &squared_length_in_local] {
        let observation = state.observe(squared_length)?;
        assert!((observation.native_value::<f32>()? - 34.0).abs() < 1e-4_f32);
    }
    Ok(())
}
```


## 8. Tensor products, contractions and complex/bilinear algebra in a scientific calculation

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let polarization = Axis::with_labels(["horizontal", "vertical"])?
        .with_name("polarization")?;

    let mut field_amplitude = Vector::declare(polarization)?;
    field_amplitude.with_initializer(constant(
        Scalar::from_cartesian(real!(1), real!(1))?,
    ))?;

    let bilinear_pairing = (&field_amplitude)
        .bilinear_pairing(&field_amplitude)
        .write_result_to(NewObject)?;

    let hermitian_pairing = (&field_amplitude)
        .hermitian_inner_product(&field_amplitude)
        .write_result_to(NewObject)?;

    let conjugate_amplitude = (&field_amplitude)
        .conjugation()
        .write_result_to(NewObject)?;

    let row_amplitude = field_amplitude.as_tensor()
        .renamed_view([("polarization", "row_polarization")])?;
    let column_amplitude = conjugate_amplitude.as_tensor()
        .renamed_view([("polarization", "column_polarization")])?;

    let coherence = (&row_amplitude)
        .tensor_product(&column_amplitude)
        .write_result_to(NewObject)?;

    let coherence_response = (&coherence)
        .contraction(
            field_amplitude.as_tensor(),
            [("column_polarization", "polarization")],
        )
        .write_result_to(NewObject)?;

    let mut state = State::declare()
        .include(&bilinear_pairing)
        .include(&hermitian_pairing)
        .include(&coherence)
        .include(&coherence_response);
    state.materialize(&ExecutionContext::cpu()?)?;

    let bilinear_observation = state.observe(&bilinear_pairing)?;
    let hermitian_observation = state.observe(&hermitian_pairing)?;
    let coherence_observation = state.observe(&coherence)?;
    let response_observation = state.observe(&coherence_response)?;

    assert_eq!(bilinear_observation.native_value::<ComplexValue<f32>>()?,
        ComplexValue::new(0.0, 4.0));
    assert_eq!(hermitian_observation.native_value::<ComplexValue<f32>>()?,
        ComplexValue::new(4.0, 0.0));
    assert_eq!(coherence_observation.native_values::<ComplexValue<f32>>()?,
        &[ComplexValue::new(2.0, 0.0); 4]);
    assert_eq!(response_observation.native_values::<ComplexValue<f32>>()?,
        &[ComplexValue::new(4.0, 4.0); 2]);
    Ok(())
}
```


## 9. Fields, lattice/graph topology and spatial queries

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let sites = Axis::with_integer_indices(-1..=1)?.with_name("site")?;
    let components = Axis::with_labels(["x", "y"])?.with_name("component")?;

    let mut minimum = Vector::declare(components.clone())?;
    let mut maximum = Vector::declare(components.clone())?;
    let mut cell_width = Scalar::declare()?;
    let mut spatial_index = SpatialIndex::declare(
        sites.clone(), components, &minimum, &maximum, &cell_width,
    )?;

    // Supply geometry together, after declaring its relationships.
    minimum.with_initializer(real!([0, 0]))?;
    maximum.with_initializer(real!([4, 4]))?;
    cell_width.with_initializer(real!(1))?;
    spatial_index.with_initializer(real!([
        [0, 0],
        [0.5, 0.5],
        [3.5, 3.5],
    ]))?;

    let execution_context = ExecutionContext::cpu()?;
    spatial_index.materialize(&execution_context)?;
    let candidate_pairs = spatial_index.observe_candidate_pairs()?;
    assert_eq!(candidate_pairs, vec![[Index::Integer(-1), Index::Integer(0)]]);

    // For this example, the graph relation is cell candidacy itself.
    let mut candidate_graph = NeighborGraph::declare(sites.clone(), candidate_pairs)?;
    candidate_graph.with_initializer(constant(real!(1)))?;

    let lattice = CartesianLattice::declare([sites], [false])?;
    let mut temperature = Field::declare(lattice, [])?;
    temperature.with_initializer(real!([10, 20, 30]))?;

    let neighbor_temperature_sum = (&candidate_graph)
        .weighted_neighborhood_summation(temperature.values())
        .write_result_to(NewObject)?;

    let mut state = State::declare()
        .include(&temperature)
        .include(temperature.values())
        .include(&neighbor_temperature_sum);
    state.materialize(&execution_context)?;

    let field_observation = state.observe(&temperature)?;
    let tensor_observation = state.observe(temperature.values())?;
    let sum_observation = state.observe(&neighbor_temperature_sum)?;

    assert_eq!(field_observation.native_values::<f32>()?, &[10.0, 20.0, 30.0]);
    assert_eq!(tensor_observation.native_values::<f32>()?,
        field_observation.native_values::<f32>()?);
    assert_eq!(sum_observation.native_values::<f32>()?, &[20.0, 10.0, 0.0]);
    Ok(())
}
```


## 10. Reproducible random recipes, categorical weights and indexed sampling

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let particles = Axis::with_labels(["alpha", "beta", "gamma"])?
        .with_name("particle")?;
    let spatial_components = Axis::with_labels(["x", "y", "z"])?
        .with_name("component")?;
    let components_per_particle = spatial_components.len();

    let mut velocity = Tensor::declare([
        particles.clone(), spatial_components,
    ])?;
    let mut selection_weights = WeightedDistribution::declare(particles)?;

    // Later, configure the experiment and attach its initial values.
    let experiment_seed = 7182;
    let random = IndexedRng::new(ResolvedRng::new(
        experiment_seed, RngMethod::IndexedSplitMix64,
    ))?;

    let velocity_coordinates = RandomCoordinates::new(
        0, random::domain("particle_experiment.initial_velocity.v1"),
    ).with_components(components_per_particle)?;

    velocity.with_initializer(
        IndexedNormal::new(random, velocity_coordinates)
            .mean(real!(0))
            .standard_deviation(real!(0.25)),
    )?;
    selection_weights.with_initializer(integer!([2, 1, 1]))?;

    let selected_particle = (&selection_weights)
        .weighted_sampling(&random, SamplingCoordinates {
            iteration: 0,
            stream: random::domain("particle_experiment.particle_selection.v1"),
            item: 0,
            component: 0,
        })
        .write_result_to(NewObject)?;

    let experiment = State::declare()
        .include(&velocity)
        .include(&selection_weights)
        .include(&selected_particle);
    let prepared_experiment = experiment.prepare(&ExecutionContext::cpu()?)?;

    let first_run = prepared_experiment.instantiate()?;
    let replay_run = prepared_experiment.instantiate()?;

    let first_velocity = first_run.observe(&velocity)?;
    let replay_velocity = replay_run.observe(&velocity)?;
    assert_eq!(first_velocity.native_values::<f32>()?,
        replay_velocity.native_values::<f32>()?);

    let particle_index = first_run.observe(&selected_particle)?;
    assert_eq!(particle_index, replay_run.observe(&selected_particle)?);
    println!("Selected particle: {particle_index:?}");

    let weight_observation = first_run.observe(&selection_weights)?;
    assert_eq!(weight_observation.summary().total_weight, 4);
    assert_eq!(weight_observation.weights().native_values::<u8>()?, &[2, 1, 1]);
    Ok(())
}
```


## 11. Real/Complex Fourier transforms with reusable workspaces

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    let probes = Axis::with_labels(["probe_a", "probe_b"])?
        .with_name("probe")?;
    let samples = Axis::with_integer_indices(0..=3)?
        .with_name("sample")?;
    let frequency_modes = Axis::with_integer_indices(0..=2)?
        .with_name("frequency_mode")?;

    let mut signal = Tensor::declare([probes, samples.clone()])?;

    let spectrum = (&signal)
        .discrete_fourier_transform(
            "sample",
            frequency_modes,
            FourierNormalization::Inverse,
        )
        .write_result_to(NewObject.codomain::<Complex>())?;

    let reconstructed_signal = (&spectrum)
        .inverse_discrete_fourier_transform(
            "frequency_mode",
            samples,
            FourierNormalization::Inverse,
        )
        .write_result_to(NewObject.codomain::<Real>())?;

    // Supply the measurements after declaring the analysis.
    signal.with_initializer(real!([
        [1, 0, -1,  0],
        [0, 1,  0, -1],
    ]))?;

    let analysis = State::declare()
        .include(&signal)
        .include(&spectrum)
        .include(&reconstructed_signal);
    let execution_context = ExecutionContext::cpu()?;
    let prepared_analysis = analysis.prepare(&execution_context)?;
    let analysis_run = prepared_analysis.instantiate()?;

    let spectral_observation = analysis_run.observe(&spectrum)?;
    println!("{:?}", spectral_observation.native_values::<ComplexValue<f32>>()?);

    let original = analysis_run.observe(&signal)?;
    let reconstructed = analysis_run.observe(&reconstructed_signal)?;
    for (&original_sample, &reconstructed_sample) in original
        .native_values::<f32>()?
        .iter()
        .zip(reconstructed.native_values::<f32>()?)
    {
        assert!((original_sample - reconstructed_sample).abs() < 1e-6_f32);
    }
    Ok(())
}
```


## 12. Canonical I/O, checkpoints and mixed-backend Workflow execution

```rust
use staged_math::prelude::*;

fn main() -> Result<()> {
    // Test fixture: create the same canonical input an application would supply.
    let fixture_directory = std::env::temp_dir().join(format!(
        "staged-connected-review-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .expect("system clock").as_nanos(),
    ));
    std::fs::create_dir(&fixture_directory).expect("create isolated fixture");
    let input_file = fixture_directory.join("initial_velocity.staged");
    let checkpoint_file = fixture_directory.join("velocity_checkpoint.staged");
    let final_file = fixture_directory.join("final_velocity.staged");
    let mut fixture_velocity = Vector::declare(
        Axis::with_labels(["x", "y", "z"])?.with_name("component")?,
    )?;
    fixture_velocity.with_initializer(real!([4, 8, 12]))?;
    fixture_velocity.materialize(&ExecutionContext::cpu()?)?;
    fixture_velocity.prepare_serialization_to(input_file.as_path())?.execute()?;

    let components = Axis::with_labels(["x", "y", "z"])?
        .with_name("component")?;
    let mut velocity = Vector::declare(components)?;

    velocity.with_initializer(
        Vector::prepare_deserialization_from(input_file.as_path())?,
    )?;

    let damp_velocity = (&mut velocity)
        .scalar_multiplication(real!(0.5))
        .write_result_to(ThisObject)?;

    let experiment = State::declare()
        .include(&velocity)
        .with_transition(UpdatePlan::ordered((damp_velocity,)));

    let execution_context = ExecutionContext::mixed()?;
    let prepared_experiment = experiment.prepare(&execution_context)?;
    let mut running_experiment = prepared_experiment.instantiate()?;

    // One mathematical transition, followed by a coherent checkpoint.
    running_experiment.execute()?;
    let program_revision = "velocity-halving:v1";
    let checkpoint = running_experiment.checkpoint(program_revision)?;
    checkpoint
        .prepare_serialization_to(checkpoint_file.as_path())?
        .execute()?;

    drop(running_experiment);

    let saved_checkpoint = StateCheckpoint::prepare_deserialization_from(
        checkpoint_file.as_path(),
    )?.execute()?;

    let mut resumed_experiment = prepared_experiment
        .instantiate_from_checkpoint(&saved_checkpoint, program_revision)?;
    assert_eq!(resumed_experiment.completed_steps(), 1);

    resumed_experiment.execute()?;
    assert_eq!(resumed_experiment.completed_steps(), 2);

    let final_velocity = resumed_experiment.observe(&velocity)?;
    final_velocity
        .prepare_serialization_to(final_file.as_path())?
        .execute()?;

    println!("{:?}", execution_context.report());
    assert_eq!(final_velocity.native_values::<f32>()?, &[1., 2., 3.]);
    std::fs::remove_dir_all(&fixture_directory).expect("remove fixture");
    Ok(())
}
```
