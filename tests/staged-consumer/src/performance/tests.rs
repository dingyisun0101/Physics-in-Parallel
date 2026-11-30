//! Public CPU integration checks for unsafe SIMD extents and deferred tuning.
use super::{
    kernel::{Configuration, PreparedKernel},
    state::{self, Kind, Raw, Source, Spec},
};
use crate::Precision;
use cubecl::prelude::*;
use cubecl_environment::stream::Stream;
use staged_compute::ExecutionContext;
use std::sync::Arc;

/// Scoped partitions preserve global edges, precision, ordering and independent outputs.
#[test]
fn pooled_native_lowering_matches_serial_at_partition_boundaries() {
    let context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for kind in [
            Kind::Add,
            Kind::Sum,
            Kind::Stencil,
            Kind::Chain,
            Kind::SeparateChain,
        ] {
            for len in [0, 1, 2, 3, 17, 4097, 65_537, 262_145] {
                let spec = Spec {
                    len,
                    precision,
                    kind,
                    workers: context.resources().capacity(),
                };
                let plan = state::pooled_native_definition(spec)
                    .prepare(&context)
                    .unwrap();
                let mut first = plan.initialize().unwrap();
                let mut second = plan.initialize().unwrap();
                let mut serial = state::generated_native_definition(spec)
                    .initialize(&context)
                    .unwrap();
                for _ in 0..2 {
                    first.execute().unwrap();
                    serial.execute().unwrap();
                }
                assert_eq!(
                    first.observe().unwrap(),
                    serial.observe().unwrap(),
                    "{spec:?}"
                );
                second.execute().unwrap();
                assert_eq!(second.observe().unwrap(), spec.expected(), "{spec:?}");
                drop((first, second, serial, plan));
                assert_eq!(context.resident_bytes(), 0);
            }
        }
    }
}

/// Direct typed generation and deferred byte decoding implement the same initializer.
#[test]
fn generated_native_inputs_match_deferred_decoding_in_each_precision() {
    let context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for kind in [
            Kind::Add,
            Kind::Sum,
            Kind::Stencil,
            Kind::Chain,
            Kind::SeparateChain,
        ] {
            for len in [0, 1, 9, 4097, 65_537] {
                let spec = Spec {
                    len,
                    precision,
                    kind,
                    workers: context.resources().capacity(),
                };
                let encoded = state::native_definition(spec, Arc::new(Source::new(spec)))
                    .prepare(&context)
                    .unwrap();
                let generated = state::generated_native_definition(spec)
                    .prepare(&context)
                    .unwrap();
                assert_eq!(context.resident_bytes(), 0);
                let mut encoded = encoded.initialize().unwrap();
                let mut generated = generated.initialize().unwrap();
                encoded.execute().unwrap();
                generated.execute().unwrap();
                assert_eq!(
                    generated.observe().unwrap(),
                    encoded.observe().unwrap(),
                    "initializer {spec:?}"
                );
                assert_eq!(generated.observe().unwrap(), spec.expected());
                drop((encoded, generated));
                assert_eq!(context.resident_bytes(), 0);
            }
        }
    }
}

/// Native lowerings share representation/order, independent state and payload leases.
#[test]
fn native_lowerings_match_all_laws_and_release_accounted_payload() {
    let context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for kind in [
            Kind::Add,
            Kind::Sum,
            Kind::Stencil,
            Kind::Chain,
            Kind::SeparateChain,
        ] {
            for len in [0, 1, 2, 3, 7, 8, 9, 17, 4097, 65_537] {
                let spec = Spec {
                    len,
                    precision,
                    kind,
                    workers: context.resources().capacity(),
                };
                let plan = state::native_definition(spec, Arc::new(Source::new(spec)))
                    .prepare(&context)
                    .unwrap();
                let mut first = plan.initialize().unwrap();
                let mut second = plan.initialize().unwrap();
                assert_eq!(
                    context.resident_bytes(),
                    2 * spec.sizes().iter().sum::<usize>()
                );
                first.execute().unwrap();
                let mut snapshot = first.observe().unwrap();
                assert_eq!(snapshot, spec.expected(), "native {spec:?}");
                second.execute().unwrap();
                first.execute().unwrap();
                assert_eq!(second.observe().unwrap(), snapshot);
                if let Some(value) = snapshot.first_mut() {
                    *value = -999.0;
                }
                assert_eq!(first.observe().unwrap(), spec.expected());
                assert_eq!(first.completed_steps(), 2);
                drop((first, second));
                assert_eq!(context.resident_bytes(), 0);
            }
        }
    }
}

/// A malformed source must fail before kernels with proved bounds are submitted.
#[test]
fn undersized_inputs_are_rejected_before_dispatch() {
    let client = cubecl::Device::cpu().unwrap().client();
    let stream = Stream::new();
    for precision in [Precision::F32, Precision::F64] {
        let spec = Spec {
            len: 4097,
            precision,
            kind: Kind::Add,
            workers: 1,
        };
        let mut source = Source::new(spec);
        source.a.truncate(spec.width());
        let mut raw = Raw::fixed(
            client.clone(),
            stream,
            spec,
            &source,
            Configuration { units: 1, lanes: 8 },
        );
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| raw.execute())).is_err());
    }
}

/// Fusion preserves IEEE evaluation order, including values that expose reassociation.
#[test]
fn fusion_preserves_each_precision_rounding_order() {
    let client = cubecl::Device::cpu().unwrap().client();
    let stream = Stream::new();
    macro_rules! typed {
        ($ty:ty, $precision:expr, $large:expr) => {{
            let a: Vec<$ty> = vec![
                $large,
                -$large,
                1.0 / 3.0,
                -1.0 / 3.0,
                0.0,
                1.0,
                1e-30,
                $large + 2.0,
                $large,
            ];
            let b = vec![0.5 as $ty; a.len()];
            let source = Source {
                a: <$ty>::as_bytes(&a).to_vec(),
                b: <$ty>::as_bytes(&b).to_vec(),
            };
            let expected: Vec<f64> = a
                .iter()
                .map(|&v| (((v + 0.5) + 0.5) + 0.5) as f64)
                .collect();
            for kind in [Kind::Chain, Kind::SeparateChain] {
                let spec = Spec {
                    len: a.len(),
                    precision: $precision,
                    kind,
                    workers: 1,
                };
                let context = ExecutionContext::cpu().unwrap();
                let source_copy = Source {
                    a: source.a.clone(),
                    b: source.b.clone(),
                };
                let mut native = state::native_definition(spec, Arc::new(source_copy))
                    .initialize(&context)
                    .unwrap();
                native.execute().unwrap();
                assert_eq!(
                    native.observe().unwrap(),
                    expected,
                    "native rounding {spec:?}"
                );
                let source_copy = Source {
                    a: source.a.clone(),
                    b: source.b.clone(),
                };
                let mut pooled = state::pooled_encoded_definition(spec, Arc::new(source_copy))
                    .initialize(&context)
                    .unwrap();
                pooled.execute().unwrap();
                assert_eq!(
                    pooled.observe().unwrap(),
                    expected,
                    "pooled rounding {spec:?}"
                );
                for lanes in [1, 2, 4, 8] {
                    let mut raw = Raw::fixed(
                        client.clone(),
                        stream,
                        spec,
                        &source,
                        Configuration { units: 1, lanes },
                    );
                    raw.execute();
                    assert_eq!(raw.observe(), expected, "{spec:?}/lanes={lanes}");
                }
            }
        }};
    }
    typed!(f32, Precision::F32, 16_777_216.0);
    typed!(f64, Precision::F64, 9_007_199_254_740_992.0);
}

/// Every configured kernel must cover empty, tiny, odd, tiled and periodic extents.
#[test]
fn simd_tails_periodic_edges_and_fusion_match_exactly() {
    let client = cubecl::Device::cpu().unwrap().client();
    let stream = Stream::new();
    for precision in [Precision::F32, Precision::F64] {
        for kind in [
            Kind::Add,
            Kind::Sum,
            Kind::Stencil,
            Kind::Chain,
            Kind::SeparateChain,
        ] {
            for len in [0, 1, 2, 3, 7, 8, 9, 17, 4095, 4096, 4097, 65_537] {
                let spec = Spec {
                    len,
                    precision,
                    kind,
                    workers: 4,
                };
                let source = Source::new(spec);
                let expected = spec.expected();
                for units in [1, 4] {
                    for lanes in [1, 2, 4, 8] {
                        if kind == Kind::Sum && lanes != 1 {
                            continue;
                        }
                        let configuration = Configuration { units, lanes };
                        let mut raw =
                            Raw::fixed(client.clone(), stream, spec, &source, configuration);
                        raw.execute();
                        assert_eq!(raw.observe(), expected, "{spec:?}/{configuration}");
                        raw.execute();
                        assert_eq!(
                            raw.observe(),
                            expected,
                            "immutable inputs {spec:?}/{configuration}"
                        );
                    }
                }
            }
        }
    }
}

/// Tuning is deferred, resolves one immutable plan policy, and shares no live state.
#[test]
fn tuning_and_fusion_preserve_independent_instances_and_payload_accounting() {
    let context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for kind in [Kind::Stencil, Kind::Chain, Kind::SeparateChain] {
            let spec = Spec {
                len: 4097,
                precision,
                kind,
                workers: context.resources().capacity(),
            };
            let kernel = Arc::new(PreparedKernel::new(None));
            let definition =
                state::definition(spec, Arc::new(Source::new(spec)), Arc::clone(&kernel));
            let plan = definition.prepare(&context).unwrap();
            assert_eq!(context.resident_bytes(), 0);
            let mut first = plan.initialize().unwrap();
            let mut second = plan.initialize().unwrap();
            first.execute().unwrap();
            let selected = kernel.selected();
            assert!(selected.units <= spec.workers);
            let snapshot = first.observe().unwrap();
            assert_eq!(snapshot, spec.expected());
            second.execute().unwrap();
            first.execute().unwrap();
            assert_eq!(first.completed_steps(), 2);
            assert_eq!(second.completed_steps(), 1);
            assert_eq!(kernel.selected(), selected);
            assert_eq!(second.observe().unwrap(), snapshot);
            assert_eq!(first.observe().unwrap(), snapshot);
            assert_eq!(
                context.resident_bytes(),
                2 * spec.sizes().iter().sum::<usize>()
            );
            drop((first, second));
            assert_eq!(context.resident_bytes(), 0);
        }
    }
}
