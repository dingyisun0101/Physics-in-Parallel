//! Provider comparison stays with the module that owns Fourier normalization.
use super::*;
#[test]
#[ignore = "requires explicit partitioned CUDA performance qualification"]
fn measure_fourier_provider_costs() {
    if std::env::var_os("STAGED_CUDA_MEASURE").is_none() {
        return;
    }
    let context = staged_compute::ExecutionContext::builder()
        .mode(staged_compute::ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let n = 65536usize;
    macro_rules! check {
        ($r:ty) => {{
            let source = crate::input::fixed_width_values(vec![0.5 as $r; n])
                .into_definition(std::sync::Arc::from([Axis::with_length(n).unwrap()]))
                .unwrap()
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let input = source.metadata();
            let mut output = input.clone();
            output.representation = std::any::type_name::<ComplexValue<$r>>();
            output.axes = std::sync::Arc::from([Axis::with_length(n / 2 + 1).unwrap()]);
            let op = FourierPrimitive {
                axis: 0,
                length: n,
                inverse: false,
                normalization: FourierNormalization::Inverse,
                source_domains: DomainSet::FIELD,
                result_domains: DomainKind::Complex.admissible(),
            };
            crate::preparation::device::measure_providers(
                &context,
                &source,
                output.clone(),
                op.lower(&output, std::slice::from_ref(&input)).unwrap(),
                op.cuda_lower(&output, std::slice::from_ref(&input))
                    .unwrap()
                    .unwrap(),
                1,
                "real Fourier transform",
            );
            drop(source);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
