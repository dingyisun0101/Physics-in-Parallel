#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, Result,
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
        let mut base = Tensor::declare(axes.to_vec())?;
        base.with_initializer(initialization::constant(self.base.clone()))?;
        (&base)
            .scalar_addition(&self.shift)
            .write_result_to(NewObject)
    }
}
impl InitializerRecipe<Scalar> for &ShiftedProfile {
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        assert!(axes.is_empty());
        (&self.base)
            .scalar_addition(&self.shift)
            .write_result_to(NewObject)
    }
}
#[test]
fn custom_recipes_compose_definitions_and_bind_precision_only_at_preparation() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut base = Scalar::declare().unwrap();
    base.with_initializer(real!(1.25)).unwrap();
    let mut shift = Scalar::declare().unwrap();
    shift.with_initializer(real!(0.5)).unwrap();
    let profile = ShiftedProfile { base, shift };
    let mut values = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    values.with_initializer(&profile).unwrap();
    let mut scalar = Scalar::declare().unwrap();
    scalar.with_initializer(&profile).unwrap();
    assert_eq!(environment.resident_bytes(), 0);
    let prepared = values.prepare(&environment).unwrap();
    assert_eq!(environment.resident_bytes(), 0);
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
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
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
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
            Tensor::declare([Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("wrong_name"))?])
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::zeros())?;
                Ok(declaration)
            })
        }
    }
    assert_eq!(
        Tensor::declare([Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap()])
        .unwrap()
        .with_initializer(WrongAxes)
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
    let mut identity = Matrix::declare(row, column).unwrap();
    identity
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    let identity = identity.with_representation::<f64>().unwrap();
    assert_eq!(
        identity
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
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
    )
    .and_then(|mut declaration| {
        declaration.with_initializer(initialization::identity_matrix())?;
        Ok(declaration)
    });
    assert_eq!(wrong.err().unwrap().kind(), ErrorKind::Indices);
}
