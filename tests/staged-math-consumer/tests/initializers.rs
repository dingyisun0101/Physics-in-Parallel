#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, NewObject, Result, WriteResultTo,
    execution::ExecutionContext,
    initialization::{self, InitializerRecipe},
    real,
    scalar::Scalar,
    tensor::{Axis, Matrix, Tensor},
};

struct ShiftedProfile {
    base: Scalar,
    shift: Scalar,
}
impl InitializerRecipe<Tensor> for &ShiftedProfile {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        let base = Tensor::declare(
            axes.to_vec(),
            Some(initialization::constant(self.base.clone())),
        )?;
        (&base)
            .write_result_to(NewObject)
            .scalar_addition(&self.shift)
    }
}
impl InitializerRecipe<Scalar> for &ShiftedProfile {
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        assert!(axes.is_empty());
        (&self.base)
            .write_result_to(NewObject)
            .scalar_addition(&self.shift)
    }
}
#[test]
fn custom_recipes_compose_definitions_and_bind_precision_only_at_preparation() {
    let environment = ExecutionContext::cpu().unwrap();
    let profile = ShiftedProfile {
        base: real!(1.25),
        shift: real!(0.5),
    };
    let mut values = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
        None,
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    values.set_initializer(&profile).unwrap();
    let mut scalar = Scalar::declare(None).unwrap();
    scalar.set_initializer(&profile).unwrap();
    assert_eq!(environment.resident_bytes(), 0);
    let prepared = values.prepare(&environment).unwrap();
    assert_eq!(environment.resident_bytes(), 0);
    let mut first = prepared.materialize().unwrap();
    let second = prepared.materialize().unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<f64>().unwrap(),
        &[1.75; 6]
    );
    first.write_native_values(&[0f64; 6]).unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<f64>().unwrap(),
        &[1.75; 6]
    );
    assert_eq!(
        scalar
            .materialize(&environment)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        1.75
    );
}

#[test]
fn initializer_contract_checks_the_exact_requested_signature() {
    struct WrongAxes;
    impl InitializerRecipe<Tensor> for WrongAxes {
        fn define(self, _: &[Axis]) -> Result<Tensor> {
            Tensor::declare(
                [Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("wrong_name"))?],
                Some(initialization::zeros()),
            )
        }
    }
    assert_eq!(
        Tensor::declare(
            [Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("component"))
                .unwrap()],
            None
        )
        .unwrap()
        .set_initializer(WrongAxes)
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Indices
    );
}

#[test]
fn identity_initialization_preserves_logical_labels_and_source_width() {
    let environment = ExecutionContext::cpu().unwrap();
    let row = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let column = row.with_name("column").unwrap();
    let identity = Matrix::declare(row, column, Some(initialization::identity_matrix()))
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    assert_eq!(
        identity
            .materialize(&environment)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 0., 0., 0., 1., 0., 0., 0., 1.]
    );
    let wrong = Matrix::declare(
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
        Some(initialization::identity_matrix()),
    );
    assert_eq!(wrong.err().unwrap().kind(), ErrorKind::Indices);
}
