#![cfg(all(feature = "cpu", feature = "serde"))]
use staged_math::{
    ErrorKind, MathematicalOperations, Result, ThisObject,
    execution::{
        ExecutionContext, Initializers, MathematicalModel, ModelInputBatch, ModelInputSchema,
        UpdatePlan, prepare_model_inputs_from,
    },
    initialization::Initializer,
    scalar::{IntegerBounds, Scalar},
    serialization,
};
use std::io::Cursor;

struct Inputs {
    total: Initializer,
    increment: Initializer,
    count: Initializer,
}
struct Accumulation {
    total: Scalar,
    increment: Scalar,
    count: Scalar,
    program: UpdatePlan,
    reversed: bool,
}
impl Accumulation {
    fn with_representation<R: staged_math::scalar::Representation>(&self) -> Self {
        Self {
            total: self.total.clone().with_representation::<R>().unwrap(),
            increment: self.increment.clone().with_representation::<R>().unwrap(),
            count: self.count.clone(),
            program: self.program.clone(),
            reversed: self.reversed,
        }
    }
    fn declare(reversed: bool) -> Self {
        let mut total = Scalar::declare().unwrap();
        let increment = Scalar::declare().unwrap();
        let count = Scalar::declare()
            .unwrap()
            .with_integer_bounds(IntegerBounds::inclusive(0_u8..=8).unwrap())
            .unwrap();
        let update = (&mut total)
            .scalar_addition(&increment)
            .write_result_to(ThisObject)
            .unwrap();
        Self {
            total,
            increment,
            count,
            program: UpdatePlan::ordered((update,)),
            reversed,
        }
    }
}
impl MathematicalModel for Accumulation {
    type Inputs = Inputs;
    fn computation(&self) -> &UpdatePlan {
        &self.program
    }
    fn initializers_from(&self, inputs: Inputs) -> Result<Initializers> {
        Initializers::new()
            .with_initializer(&self.total, inputs.total)?
            .with_initializer(&self.increment, inputs.increment)?
            .with_initializer(&self.count, inputs.count)
    }
    fn input_schema(&self) -> Result<ModelInputSchema> {
        let schema = ModelInputSchema::new("accumulation-inputs:v1")?;
        if self.reversed {
            schema
                .with_input("increment", &self.increment)?
                .with_input("count", &self.count)?
                .with_input("total", &self.total)
        } else {
            schema
                .with_input("total", &self.total)?
                .with_input("increment", &self.increment)?
                .with_input("count", &self.count)
        }
    }
}
fn batch(context: &ExecutionContext) -> ModelInputBatch {
    let original = Accumulation::declare(false).with_representation::<f64>();
    let run = original
        .prepare_from(
            Inputs {
                total: 2_f64.into(),
                increment: 0.5_f64.into(),
                count: 7_u8.into(),
            },
            context,
        )
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    original.input_schema().unwrap().capture_from(&run).unwrap()
}
fn bytes(batch: &ModelInputBatch) -> Vec<u8> {
    let mut bytes = Vec::new();
    batch
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    bytes
}
fn rewrite_header(bytes: &[u8], change: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut header = serde_json::from_slice(&bytes[16..16 + length]).unwrap();
    change(&mut header);
    let header = serde_json::to_vec(&header).unwrap();
    let mut output = b"STGMATH4".to_vec();
    output.extend_from_slice(&(header.len() as u64).to_le_bytes());
    output.extend_from_slice(&header);
    output.extend_from_slice(&bytes[16 + length..]);
    output
}

#[test]
fn one_canonical_batch_initializes_reconstructed_models_by_stable_field_identity() {
    let context = ExecutionContext::cpu().unwrap();
    let batch = batch(&context);
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        batch.input_keys().collect::<Vec<_>>(),
        ["total", "increment", "count"]
    );
    let saved = bytes(&batch);
    let model = Accumulation::declare(true).with_representation::<f64>();
    let prepared = model
        .prepare_from(
            prepare_model_inputs_from(serialization::reader(Cursor::new(saved))).unwrap(),
            &context,
        )
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    first.execute().unwrap();
    assert_eq!(
        first
            .observe(&model.total)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        2.5
    );
    assert_eq!(
        second
            .observe(&model.total)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        2.
    );
    assert_eq!(
        first
            .observe(&model.increment)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        0.5
    );
    assert_eq!(
        first
            .observe(&model.count)
            .unwrap()
            .native_value::<u8>()
            .unwrap(),
        7
    );
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn loaded_batches_reuse_raw_sources_and_convert_only_requested_inputs() {
    let context = ExecutionContext::cpu().unwrap();
    let batch = batch(&context);
    let model = Accumulation::declare(false);
    let saved = bytes(&batch);
    let loaded =
        ModelInputBatch::prepare_deserialization_from(serialization::reader(Cursor::new(saved)))
            .unwrap()
            .execute()
            .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let source = loaded
        .clone()
        .into_source()
        .with_exact_conversion_for::<f32>("total")
        .unwrap()
        .with_conversion_for::<f32>("increment")
        .unwrap();
    let mut run = model
        .with_representation::<f32>()
        .prepare_from(source, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(run.representation_of(&model.total).unwrap(), "f32");
    assert_eq!(run.representation_of(&model.count).unwrap(), "u8");
    assert_eq!(
        run.observe(&model.total)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        2.5
    );
    drop(run);
    let run = model
        .with_representation::<f64>()
        .prepare_from(loaded.into_source(), &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(run.representation_of(&model.total).unwrap(), "f64");
    drop(run);
    assert!(
        model
            .prepare_from(
                batch
                    .clone()
                    .into_source()
                    .with_conversion_for::<f32>("total")
                    .unwrap(),
                &context
            )
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
    assert!(
        batch
            .into_source::<Inputs>()
            .with_conversion_for::<f32>("total")
            .unwrap()
            .with_conversion_for::<f64>("total")
            .is_err()
    );
}

#[test]
fn registration_rejects_aliases_duplicate_keys_and_initialized_expressions() {
    let model = Accumulation::declare(false);
    assert!(ModelInputSchema::new("").is_err());
    assert!(
        ModelInputSchema::new("v1")
            .unwrap()
            .with_input("", &model.total)
            .is_err()
    );
    assert!(
        ModelInputSchema::new("v1")
            .unwrap()
            .with_input("value", &model.total)
            .unwrap()
            .with_input("value", &model.increment)
            .is_err()
    );
    assert_eq!(
        ModelInputSchema::new("v1")
            .unwrap()
            .with_input("total", &model.total)
            .unwrap()
            .with_input("alias", &model.total.clone())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Aliasing
    );
    let mut constant = Scalar::declare().unwrap();
    constant.with_initializer(staged_math::real!(1)).unwrap();
    assert!(
        ModelInputSchema::new("v1")
            .unwrap()
            .with_input("constant", &constant)
            .is_err()
    );
}

#[test]
fn invalid_semantic_metadata_and_late_numeric_failures_publish_no_partial_run() {
    let context = ExecutionContext::cpu().unwrap();
    let saved = bytes(&batch(&context));
    let model = Accumulation::declare(false).with_representation::<f64>();
    for invalid in [
        rewrite_header(&saved, |header| {
            header["metadata"]["revision"] = serde_json::json!("other-model:v1")
        }),
        rewrite_header(&saved, |header| {
            header["metadata"]["inputs"][0]["key"] = serde_json::json!("unknown-field")
        }),
        rewrite_header(&saved, |header| {
            header["metadata"]["inputs"][0]["key"] = serde_json::json!("increment")
        }),
        rewrite_header(&saved, |header| {
            header["metadata"]["inputs"][0]["descriptor"]["role"] = serde_json::json!("vector")
        }),
    ] {
        assert!(
            model
                .prepare_from(
                    prepare_model_inputs_from(serialization::reader(Cursor::new(invalid))).unwrap(),
                    &context
                )
                .and_then(|prepared| prepared.instantiate())
                .is_err()
        );
        assert_eq!(context.resident_bytes(), 0);
    }
    let mut nonfinite = saved.clone();
    let header_length = u64::from_le_bytes(nonfinite[8..16].try_into().unwrap()) as usize;
    nonfinite[16 + header_length..24 + header_length].copy_from_slice(&f64::NAN.to_le_bytes());
    let prepared = model
        .prepare_from(
            prepare_model_inputs_from(serialization::reader(Cursor::new(nonfinite))).unwrap(),
            &context,
        )
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        prepared.instantiate().err().unwrap().kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(context.resident_bytes(), 0);
    let mut bounds = saved;
    *bounds.last_mut().unwrap() = 255;
    assert_eq!(
        model
            .prepare_from(
                prepare_model_inputs_from(serialization::reader(Cursor::new(bounds))).unwrap(),
                &context
            )
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn incomplete_batches_and_unknown_conversion_keys_are_reported_before_filling() {
    let context = ExecutionContext::cpu().unwrap();
    let saved = bytes(&batch(&context));
    let model = Accumulation::declare(false).with_representation::<f64>();
    let mut missing = rewrite_header(&saved, |header| {
        header["metadata"]["inputs"].as_array_mut().unwrap().pop();
        header["objects"].as_array_mut().unwrap().pop();
    });
    missing.pop();
    let error = model
        .prepare_from(
            prepare_model_inputs_from(serialization::reader(Cursor::new(missing))).unwrap(),
            &context,
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(error.to_string().contains("count"));
    let source = prepare_model_inputs_from(serialization::reader(Cursor::new(saved)))
        .unwrap()
        .with_conversion_for::<f32>("missing-field")
        .unwrap();
    assert!(model.prepare_from(source, &context).is_err());
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "formulations")]
#[test]
fn field_batches_validate_topology_while_optional_axis_names_can_differ() {
    use staged_math::{
        formulation::Field,
        structure::CartesianLattice,
        tensor::{Axis, Tensor},
    };
    struct FieldInputs {
        density: Tensor,
        increment: Initializer,
    }
    struct FieldModel {
        density: Field,
        increment: Scalar,
        program: UpdatePlan,
    }
    impl FieldModel {
        fn declare(named: bool, periodic: bool) -> Self {
            let mut axis = Axis::with_integer_indices(-1..=1).unwrap();
            if named {
                axis = axis.with_name("saved_site").unwrap();
            }
            let mut density =
                Field::declare(CartesianLattice::new([axis], [periodic]).unwrap(), [])
                    .unwrap()
                    .with_representation::<f64>()
                    .unwrap();
            let increment = Scalar::declare()
                .unwrap()
                .with_representation::<f64>()
                .unwrap();
            let update = (&mut density)
                .scalar_addition(&increment)
                .write_result_to(ThisObject)
                .unwrap();
            Self {
                density,
                increment,
                program: UpdatePlan::ordered((update,)),
            }
        }
    }
    impl MathematicalModel for FieldModel {
        type Inputs = FieldInputs;
        fn computation(&self) -> &UpdatePlan {
            &self.program
        }
        fn initializers_from(&self, inputs: FieldInputs) -> Result<Initializers> {
            Initializers::new()
                .with_initializer(&self.density, inputs.density)?
                .with_initializer(&self.increment, inputs.increment)
        }
        fn input_schema(&self) -> Result<ModelInputSchema> {
            ModelInputSchema::new("field-inputs:v1")?
                .with_input("density", &self.density)?
                .with_input("increment", &self.increment)
        }
    }
    let context = ExecutionContext::cpu().unwrap();
    let original = FieldModel::declare(true, true);
    let mut source = Tensor::declare(original.density.values().axes().to_vec())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    source.with_initializer(vec![1_f64, 2., 3.]).unwrap();
    let run = original
        .prepare_from(
            FieldInputs {
                density: source,
                increment: 0.5_f64.into(),
            },
            &context,
        )
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let batch = original.input_schema().unwrap().capture_from(&run).unwrap();
    drop(run);
    assert_eq!(context.resident_bytes(), 0);
    let model = FieldModel::declare(false, true);
    let mut restored = model
        .prepare_from(batch.clone().into_source(), &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    restored.execute().unwrap();
    assert_eq!(
        restored
            .observe(&model.density)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1.5, 2.5, 3.5]
    );
    assert_eq!(model.density.topology().axes()[0].name(), None);
    drop(restored);
    let changed_boundary = FieldModel::declare(false, false);
    assert_eq!(
        changed_boundary
            .prepare_from(batch.into_source(), &context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "structures")]
#[test]
fn expression_initializers_keep_requested_names_and_independent_mutable_owners() {
    use staged_math::{
        execution::ObjectCollection,
        tensor::{Axis, Matrix, Tensor, Vector},
    };
    let context = ExecutionContext::cpu().unwrap();
    let components = Axis::with_length(2).unwrap();
    let mut source = Tensor::declare([components.with_name("saved_component").unwrap()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(vec![1_f32, 2.]).unwrap();
    let mut initialized =
        Tensor::declare([components.with_name("current_component").unwrap()]).unwrap();
    initialized.with_initializer(&source).unwrap();
    let mut vector = Vector::declare(components.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    vector.with_initializer(source.clone()).unwrap();
    assert_eq!(initialized.axes()[0].name(), Some("current_component"));
    assert_eq!(vector.component_axis().name(), None);
    let update = (&mut initialized)
        .scalar_addition(&staged_math::real!(1))
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = ObjectCollection::new()
        .include(&source)
        .include(&initialized)
        .include(&vector)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe(&initialized)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2., 3.]
    );
    assert_eq!(
        run.observe(&source)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 2.]
    );
    assert_eq!(
        run.observe(&vector)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 2.]
    );
    drop(run);
    let mut vector_source = Vector::declare(components.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    vector_source.with_initializer(vec![1_f32, 2.]).unwrap();
    for source in [
        Tensor::declare([components.clone()])
            .and_then(|mut declaration| {
                declaration.with_initializer(vector_source.clone())?;
                Ok(declaration)
            })
            .unwrap(),
        Tensor::declare([components.clone()])
            .and_then(|mut declaration| {
                declaration.with_initializer(&vector_source)?;
                Ok(declaration)
            })
            .unwrap(),
    ] {
        assert_eq!(
            source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap(),
            &[1., 2.]
        );
    }
    let mut matrix_source = Matrix::declare(components.clone(), components.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    matrix_source
        .with_initializer(vec![1_f32, 2., 3., 4.])
        .unwrap();
    for source in [
        Tensor::declare([components.clone(), components.clone()])
            .and_then(|mut declaration| {
                declaration.with_initializer(matrix_source.clone())?;
                Ok(declaration)
            })
            .unwrap(),
        Tensor::declare([components.clone(), components])
            .and_then(|mut declaration| {
                declaration.with_initializer(&matrix_source)?;
                Ok(declaration)
            })
            .unwrap(),
    ] {
        assert_eq!(
            source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap(),
            &[1., 2., 3., 4.]
        );
    }
    assert_eq!(context.resident_bytes(), 0);
}
