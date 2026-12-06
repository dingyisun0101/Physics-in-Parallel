//! Domain erasure preserves mathematical facts, identity and fixed native sources.
use super::{CapturedObject, graph};
use crate::{
    ErrorKind,
    domain::{DomainSet, Inferred, Integer, Real},
    initialization::NativeValues,
    object::{BinaryArithmetic, ObjectDefinition, ObjectExpression, UnaryArithmetic},
    scalar::{ComplexValue, Representation},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn native<R: Representation>(value: R) -> ObjectDefinition<Inferred> {
    ObjectDefinition::new(
        Arc::from([]),
        ObjectExpression::Native(NativeValues::new(vec![value])),
    )
    .unwrap()
    .with_representation::<R>()
    .unwrap()
}
fn bind(object: ObjectDefinition<Inferred>) -> graph::BoundGraph {
    graph::bind(&[CapturedObject::new(object)]).unwrap()
}

#[test]
fn unconstrained_definition_defaults_only_after_domain_constraints() {
    let zero = ObjectDefinition::<Inferred>::literal(Arc::from("0"));
    let real = bind(zero.clone());
    assert_eq!(real.report.objects[0].domain, "Real");
    assert_eq!(real.metadata[0].representation, "f32");

    let integer = bind(zero.clone().with_representation::<i16>().unwrap());
    assert_eq!(integer.report.objects[0].domain, "Integer");
    assert_eq!(integer.metadata[0].representation, "i16");

    let complex = bind(zero.with_representation::<ComplexValue<f64>>().unwrap());
    assert_eq!(complex.report.objects[0].domain, "Complex");
    assert_eq!(
        complex.metadata[0].representation,
        std::any::type_name::<ComplexValue<f64>>()
    );
}

#[test]
fn erased_operands_keep_their_original_domain_and_allocation_identity() {
    let integer = ObjectDefinition::<Integer>::literal(Arc::from("2"));
    let erased = integer.inferred();
    assert_eq!(integer.key(), erased.key());
    let result = erased.addition(&native(3_i16)).unwrap();
    let graph = bind(result);
    assert!(
        graph
            .report
            .objects
            .iter()
            .all(|object| object.domain == "Integer")
    );
    assert!(
        graph
            .report
            .objects
            .iter()
            .all(|object| object.representation == "i16")
    );

    let real = ObjectDefinition::<Real>::literal(Arc::from("2"));
    let invalid = integer.inferred().addition(&real.inferred()).unwrap();
    let error = graph::bind(&[CapturedObject::new(invalid)]).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(error.to_string().contains("explicit domain conversion"));
}

#[test]
fn arithmetic_constraints_reject_inadmissible_domains_before_decoding() {
    let decodes = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&decodes);
    let source = NativeValues::deferred(1, move || {
        observed.fetch_add(1, Ordering::SeqCst);
        Ok(vec![ComplexValue::new(1_f32, 2_f32)])
    });
    let complex =
        ObjectDefinition::<Inferred>::new(Arc::from([]), ObjectExpression::Native(source)).unwrap();
    let invalid = complex.unary(UnaryArithmetic::AbsoluteValue).unwrap();
    let error = graph::bind(&[CapturedObject::new(invalid)]).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert_eq!(decodes.load(Ordering::SeqCst), 0);

    let invalid = native(3_i8)
        .binary(&native(2_i8), BinaryArithmetic::Division, false)
        .unwrap();
    assert_eq!(
        graph::bind(&[CapturedObject::new(invalid)])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let boolean = bind(
        native(true)
            .unary(UnaryArithmetic::LogicalNegation)
            .unwrap(),
    );
    assert_eq!(boolean.report.objects[0].domain, "Boolean");
}

#[test]
fn late_sources_resolve_domain_and_preserve_their_fixed_dtype() {
    let declaration = ObjectDefinition::<Inferred>::input(Arc::from([])).unwrap();
    let root = CapturedObject::new(declaration.clone())
        .with_source(CapturedObject::new(native(7_i32)))
        .unwrap();
    let graph = graph::bind(&[root]).unwrap();
    assert_eq!(graph.report.objects[0].domain, "Integer");
    assert_eq!(graph.metadata[0].representation, "i32");
    assert_eq!(graph.indices[&declaration.key()], graph.report.outputs[0]);
    assert_eq!(graph.report.objects.len(), 2);

    let constrained = declaration.with_representation::<f32>().unwrap();
    let root = CapturedObject::new(constrained)
        .with_source(CapturedObject::new(native(7_f64)))
        .unwrap();
    assert_eq!(
        graph::bind(&[root]).err().unwrap().kind(),
        ErrorKind::Representation
    );
}

#[test]
fn alias_admissibility_cannot_be_lost_by_erasing_a_descriptor() {
    let definition = ObjectDefinition::<Inferred>::literal(Arc::from("1"));
    let ordered = definition.clone().with_domains(DomainSet::ORDERED).unwrap();
    let complex = definition
        .in_domain::<crate::domain::Complex>()
        .unwrap()
        .inferred();
    assert_eq!(ordered.key(), complex.key());
    let error = graph::bind(&[CapturedObject::new(ordered), CapturedObject::new(complex)])
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
}

#[test]
fn source_domain_cannot_override_a_mathematically_typed_declaration() {
    let declaration = ObjectDefinition::<Real>::input(Arc::from([]))
        .unwrap()
        .inferred();
    let root = CapturedObject::new(declaration)
        .with_source(CapturedObject::new(native(7_i32)))
        .unwrap();
    assert_eq!(
        graph::bind(&[root]).err().unwrap().kind(),
        ErrorKind::Domain
    );
}

#[test]
fn ready_lookup_cannot_reinterpret_an_inferred_integer_owner_as_real() {
    let definition = native(7_i16);
    let graph = bind(definition.clone());
    let bindings = super::collection::CollectionBindings {
        report: graph.report,
        metadata: graph.metadata,
        slots: [(definition.key(), 0)].into(),
        _identities: Vec::new(),
    };
    assert_eq!(
        bindings
            .slot(definition.key(), super::ObjectRequirements::of(&definition))
            .unwrap(),
        0
    );
    let real_alias = definition.in_domain::<Real>().unwrap();
    let error = bindings
        .slot(real_alias.key(), super::ObjectRequirements::of(&real_alias))
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
}

#[cfg(feature = "cpu")]
#[test]
fn shared_late_source_does_not_alias_distinct_declared_owners() {
    let context = staged_compute::ExecutionContext::builder().build().unwrap();
    let first = ObjectDefinition::<Inferred>::input(Arc::from([])).unwrap();
    let second = ObjectDefinition::<Inferred>::input(Arc::from([])).unwrap();
    let shared_source = native(11_i16);
    let roots = [
        CapturedObject::new(first.clone())
            .with_source(CapturedObject::new(shared_source.clone()))
            .unwrap(),
        CapturedObject::new(second.clone())
            .with_source(CapturedObject::new(shared_source))
            .unwrap(),
    ];
    let update = crate::execution::Update {
        destination: CapturedObject::new(first),
        values: CapturedObject::new(native(99_i16)),
    };
    let plan = crate::execution::UpdatePlan::ordered((update,));
    let prepared = super::prepare_retained(&roots, &plan, &context).unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    let changed = state.observe_with(super::RootObservation(0)).unwrap();
    let unchanged = state.observe_with(super::RootObservation(1)).unwrap();
    assert_eq!(changed.values.native_values::<i16>().unwrap(), &[99]);
    assert_eq!(unchanged.values.native_values::<i16>().unwrap(), &[11]);
}

#[test]
fn explicit_inclusion_of_inferred_sources_preserves_bound_field_precision() {
    use crate::domain::Complex;
    let complex = native(2_f64).inclusion::<Complex>().unwrap();
    let graph = bind(complex.inferred());
    assert_eq!(
        graph.metadata[0].representation,
        std::any::type_name::<ComplexValue<f64>>()
    );
    let real = native(2_f64).inclusion::<Real>().unwrap();
    assert_eq!(bind(real.inferred()).metadata[0].representation, "f64");
    let conflict = native(2_f64)
        .inclusion::<Real>()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    assert_eq!(
        graph::bind(&[CapturedObject::new(conflict)])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );

    let integer = ObjectDefinition::<Inferred>::literal(Arc::from("0"))
        .inclusion::<Integer>()
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    assert!(
        bind(integer.inferred())
            .report
            .objects
            .iter()
            .all(|object| object.domain == "Integer")
    );
}

#[test]
fn inferred_domain_inclusion_cannot_project_complex_or_coerce_boolean() {
    let projected = native(ComplexValue::new(1_f32, 0.))
        .inclusion::<Real>()
        .unwrap();
    assert_eq!(
        graph::bind(&[CapturedObject::new(projected)])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let coerced = native(true).inclusion::<Integer>().unwrap();
    assert_eq!(
        graph::bind(&[CapturedObject::new(coerced)])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}

#[test]
fn raw_primitives_reject_inadmissible_empty_domains_before_any_decode() {
    let decodes = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&decodes);
    let axes: Arc<[crate::domain::Axis]> =
        Arc::from([crate::domain::Axis::with_length(0).unwrap()]);
    let source = ObjectDefinition::<Inferred>::new(
        Arc::clone(&axes),
        ObjectExpression::Native(NativeValues::deferred(0, move || {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(Vec::<ComplexValue<f32>>::new())
        })),
    )
    .unwrap();
    // Deliberately bypass the frontend helper: the primitive contract must still enforce its domain.
    let invalid = ObjectDefinition::<Inferred>::primitive(
        axes,
        vec![CapturedObject::new(source)],
        super::UnaryPrimitive(UnaryArithmetic::AbsoluteValue),
    )
    .unwrap();
    let error = graph::bind(&[CapturedObject::new(invalid)]).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert_eq!(decodes.load(Ordering::SeqCst), 0);
}

#[test]
fn ready_lowering_uses_the_same_domain_contract_without_inspecting_entries() {
    use crate::object::Primitive;
    let metadata = super::value::ObjectMetadata {
        axes: Arc::from([crate::domain::Axis::with_length(0).unwrap()]),
        representation: std::any::type_name::<ComplexValue<f32>>(),
        storage: crate::object::Storage::Dense,
        integer_bounds: None,
    };
    let error = super::UnaryPrimitive(UnaryArithmetic::AbsoluteValue)
        .prepare(&metadata, std::slice::from_ref(&metadata))
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(error.to_string().contains("absolute value"));
    assert!(error.to_string().contains("Complex"));
}

#[test]
fn integer_lifetime_requirements_resolve_an_otherwise_polymorphic_literal() {
    let definition = ObjectDefinition::<Inferred>::literal(Arc::from("0"))
        .with_integer_bounds(crate::scalar::IntegerBounds::inclusive(0..=300).unwrap())
        .unwrap();
    let graph = bind(definition);
    assert_eq!(graph.report.objects[0].domain, "Integer");
    assert_eq!(graph.metadata[0].representation, "u16");
}

#[cfg(feature = "cpu")]
#[test]
fn resolved_graph_still_executes_homogeneous_native_kernels() {
    let context = staged_compute::ExecutionContext::builder().build().unwrap();
    let result = native(12_i16)
        .addition(&ObjectDefinition::<Integer>::literal(Arc::from("5")).inferred())
        .unwrap();
    let prepared = result.prepare(&context).unwrap();
    assert_eq!(
        prepared
            .binding_report()
            .objects
            .last()
            .unwrap()
            .representation,
        "i16"
    );
    let observed = prepared.instantiate().unwrap().observe().unwrap();
    assert_eq!(observed.values.native_values::<i16>().unwrap(), &[17]);
    assert!(observed.values.native_values::<f32>().is_err());
}
