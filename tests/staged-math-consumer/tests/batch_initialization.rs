//! A complete model source binds once, far from declaration, without partial ready state.
#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, Result, ThisObject,
    execution::{ExecutionContext, Initializers, MathematicalModel, ObjectCollection, UpdatePlan},
    initialization::{self, Initializer, InitializerRecipe},
    scalar::Scalar,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Model fields carry mathematical handles, with no scalar-domain parameters.
struct Accumulation {
    total: Scalar,
    increment: Scalar,
    computation: UpdatePlan,
}
struct InitialValues {
    total: Initializer,
    increment: Initializer,
}
impl Accumulation {
    fn declare() -> Result<Self> {
        let mut total = Scalar::declare()?;
        let increment = Scalar::declare()?;
        let update = (&mut total)
            .scalar_addition(&increment)
            .write_result_to(ThisObject)?;
        Ok(Self {
            total,
            increment,
            computation: UpdatePlan::ordered((update,)),
        })
    }
}
impl MathematicalModel for Accumulation {
    type Inputs = InitialValues;
    fn computation(&self) -> &UpdatePlan {
        &self.computation
    }
    fn initializers_from(&self, values: InitialValues) -> Result<Initializers> {
        Initializers::new()
            .with_initializer(&self.total, values.total)?
            .with_initializer(&self.increment, values.increment)
    }
}

#[test]
fn model_source_accepts_borrowed_configuration_without_extending_its_lifetime_into_the_run() {
    struct BorrowedConfiguration<'inputs> {
        model: Accumulation,
        configuration: std::marker::PhantomData<&'inputs str>,
    }
    impl<'inputs> MathematicalModel for BorrowedConfiguration<'inputs> {
        type Inputs = (&'inputs str, &'inputs str);
        fn computation(&self) -> &UpdatePlan {
            &self.model.computation
        }
        fn initializers_from(&self, (total, increment): Self::Inputs) -> Result<Initializers> {
            Initializers::new()
                .with_initializer(
                    &self.model.total,
                    staged_math::initialization::Initializer::from_real_decimal(total)?,
                )?
                .with_initializer(
                    &self.model.increment,
                    staged_math::initialization::Initializer::from_real_decimal(increment)?,
                )
        }
    }
    let model = BorrowedConfiguration {
        model: Accumulation::declare().unwrap(),
        configuration: std::marker::PhantomData,
    };
    let total = model.model.total.clone();
    let initial_total = String::from("12.5");
    let increment = String::from("0.25");
    let context = ExecutionContext::cpu().unwrap();
    let mut run = model
        .prepare_from((initial_total.as_str(), increment.as_str()), &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    drop(model);
    drop((initial_total, increment));
    run.execute().unwrap();
    assert_eq!(
        run.observe(&total).unwrap().native_value::<f32>().unwrap(),
        12.75_f32
    );
}

#[test]
fn one_model_accepts_complete_sources_far_after_declaration_and_independent_dtypes() {
    let model = Accumulation::declare().unwrap();
    let context = ExecutionContext::cpu().unwrap();
    let integer_sources = Initializers::new()
        .with_initializer(
            &model.total.clone().with_representation::<i16>().unwrap(),
            2_i16,
        )
        .unwrap()
        .with_initializer(
            &model
                .increment
                .clone()
                .with_representation::<i16>()
                .unwrap(),
            3_i16,
        )
        .unwrap();
    let mut integers = model
        .computation
        .prepare_from(integer_sources, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let real_sources = Initializers::new()
        .with_initializer(
            &model.total.clone().with_representation::<f64>().unwrap(),
            10_f64,
        )
        .unwrap()
        .with_initializer(
            &model
                .increment
                .clone()
                .with_representation::<f64>()
                .unwrap(),
            0.5_f64,
        )
        .unwrap();
    let mut reals = model
        .computation
        .prepare_from(real_sources, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    integers.execute().unwrap();
    integers.execute().unwrap();
    reals.execute().unwrap();
    assert_eq!(
        integers
            .observe(&model.total)
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        8
    );
    assert_eq!(
        reals
            .observe(&model.total)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        10.5
    );
    assert!(
        model
            .computation
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    drop((integers, reals));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn sources_are_deferred_and_read_only_inputs_initialize_once_per_independent_run() {
    let context = ExecutionContext::cpu().unwrap();
    let mut model = Accumulation::declare().unwrap();
    model.total = model.total.with_representation::<i16>().unwrap();
    model.increment = model.increment.with_representation::<i16>().unwrap();
    let evaluations = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&evaluations);
    let sources = Initializers::new()
        .with_initializer(&model.total, 2_i16)
        .unwrap()
        .with_initializer(
            &model.increment,
            initialization::generated_native(move |_| {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(3_i16)
            }),
        )
        .unwrap();
    let prepared = model.computation.prepare_from(sources, &context).unwrap();
    assert_eq!(evaluations.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
    let mut first = prepared.instantiate().unwrap();
    for _ in 0..5 {
        first.execute().unwrap();
    }
    assert_eq!(evaluations.load(Ordering::SeqCst), 1);
    assert_eq!(
        first
            .observe(&model.total)
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        17
    );
    let second = prepared.instantiate().unwrap();
    assert_eq!(evaluations.load(Ordering::SeqCst), 2);
    assert_eq!(
        second
            .observe(&model.total)
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        2
    );
}

#[test]
fn missing_conflicting_and_duplicate_sources_fail_before_filling_any_numbers() {
    let context = ExecutionContext::cpu().unwrap();
    let model = Accumulation::declare().unwrap();
    let evaluations = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&evaluations);
    let incomplete = Initializers::new()
        .with_initializer(
            &model.total,
            initialization::generated_native(move |_| {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(2_i16)
            }),
        )
        .unwrap();
    assert!(
        model
            .computation
            .prepare_from(incomplete, &context)
            .is_err()
    );
    assert_eq!(evaluations.load(Ordering::SeqCst), 0);
    let conflicting = model
        .prepare_from(
            InitialValues {
                total: 2_i16.into(),
                increment: 3_f64.into(),
            },
            &context,
        )
        .err()
        .unwrap();
    assert_eq!(conflicting.kind(), ErrorKind::Domain);
    let aliases = Initializers::new()
        .with_initializer(&model.total, 1_i16)
        .unwrap()
        .with_initializer(&model.total.clone(), 1_i16)
        .err()
        .unwrap();
    assert!(aliases.to_string().contains("more than one"));
    let mut constant = Scalar::declare().unwrap();
    constant.with_initializer(staged_math::real!(1)).unwrap();
    assert!(
        Initializers::new()
            .with_initializer(&constant, initialization::zeros())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

struct ScalarSource(Scalar);
impl InitializerRecipe<Scalar> for ScalarSource {
    fn define(self, _: &[staged_math::domain::Axis]) -> Result<Scalar> {
        Ok(self.0)
    }
}
#[test]
fn source_cycles_and_late_value_failures_leave_no_partial_collection() {
    let context = ExecutionContext::cpu().unwrap();
    let first = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    let second = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    let cycles = Initializers::new()
        .with_initializer(&first, ScalarSource(second.clone()))
        .unwrap()
        .with_initializer(&second, ScalarSource(first.clone()))
        .unwrap();
    let error = ObjectCollection::new()
        .prepare_from(cycles, &context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert!(error.to_string().contains("cycle"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
    let sources = Initializers::new()
        .with_initializer(&first, 2_f64)
        .unwrap()
        .with_initializer(&second, f64::NAN)
        .unwrap();
    let prepared = ObjectCollection::new()
        .prepare_from(sources, &context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        prepared.instantiate().err().unwrap().kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "tensor")]
#[test]
fn batch_inputs_have_independent_owners_even_when_their_source_recipe_is_shared() {
    use staged_math::{NewObject, domain::Axis, tensor::Vector};
    let context = ExecutionContext::cpu().unwrap();
    let mut first = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    let second = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    let shared = vec![3_i16, 4];
    let sources = Initializers::new()
        .with_initializer(&first, shared.clone())
        .unwrap()
        .with_initializer(&second, shared)
        .unwrap();
    let update = (&mut first)
        .tensor_addition(&second)
        .write_result_to(ThisObject)
        .unwrap();
    let computation = UpdatePlan::ordered((update,));
    let mut run = computation
        .prepare_from(sources, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe(&first).unwrap().native_values::<i16>().unwrap(),
        [6, 8]
    );
    assert_eq!(
        run.observe(&second)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        [3, 4]
    );
    let doubled = (&second)
        .tensor_addition(&second)
        .write_result_to(NewObject)
        .unwrap();
    assert!(doubled.prepare(&context).is_err());
}

#[cfg(feature = "tensor")]
#[test]
fn changed_argument_signatures_and_rank_alias_duplicates_are_rejected() {
    use staged_math::{domain::Axis, tensor::Vector};
    struct WrongAxes;
    impl InitializerRecipe<Vector> for WrongAxes {
        fn define(self, _: &[Axis]) -> Result<Vector> {
            Vector::declare(Axis::with_length(3)?).and_then(|mut declaration| {
                declaration.with_initializer(initialization::zeros())?;
                Ok(declaration)
            })
        }
    }
    let vector = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    assert_eq!(
        Initializers::new()
            .with_initializer(&vector, WrongAxes)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Indices
    );
    let sources = Initializers::new()
        .with_initializer(&vector, initialization::zeros())
        .unwrap();
    assert!(
        sources
            .with_initializer(vector.as_tensor(), initialization::zeros())
            .is_err()
    );
}

#[cfg(feature = "formulations")]
#[test]
fn field_batch_sources_share_the_ordinary_tensor_initialization_contract() {
    use staged_math::{domain::Axis, formulation::Field, structure::CartesianLattice};
    let context = ExecutionContext::cpu().unwrap();
    let field = Field::declare(
        CartesianLattice::periodic([Axis::with_length(2).unwrap()]).unwrap(),
        [Axis::with_length(3).unwrap()],
    )
    .unwrap();
    let sources = Initializers::new()
        .with_initializer(&field, vec![2_f32; 6])
        .unwrap();
    let run = ObjectCollection::new()
        .include(&field)
        .prepare_from(sources, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        run.observe(&field).unwrap().native_values::<f32>().unwrap(),
        [2.; 6]
    );
}

#[test]
fn scalar_late_preparation_remains_independent_of_containers() {
    use staged_math::{initialization, scalar::Scalar};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let source = initialization::generated_native(move |_| {
        count.fetch_add(1, Ordering::SeqCst);
        Ok(3_f32)
    });
    let prepared = Scalar::declare()
        .unwrap()
        .prepare_from(source, &context)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(first.observe().unwrap().native_value::<f32>().unwrap(), 3.);
    assert_eq!(second.observe().unwrap().native_value::<f32>().unwrap(), 3.);
    drop(first);
    drop(second);
    assert_eq!(context.resident_bytes(), 0);
}
