//! One resident pass preserves every stage's finite/domain checks and failure order.
use super::super::addressing::position;
use cubecl::prelude::*;
#[cube(launch)]
pub(super) fn evaluate<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    source: &[F],
    mapping: &[u32],
    parameters: &[F],
    program: &[u32],
    output: &mut [F],
    status: &mut [Atomic<u32>],
    negative_zero: InputScalar,
    #[comptime] stages: usize,
) {
    if ABSOLUTE_POS < output.len() {
        let mut value = source[position(mapping, ABSOLUTE_POS)];
        for stage in 0..comptime!(stages) {
            let opcode = program[stage * 3];
            let binary = program[stage * 3 + 1];
            let failure = (stage as u32 * output.len() as u32 + ABSOLUTE_POS as u32) * 16;
            if binary == 1 {
                let operand = parameters[program[stage * 3 + 2] as usize];
                if opcode == 0 {
                    value += operand;
                }
                if opcode == 1 {
                    value -= operand;
                }
                if opcode == 2 {
                    value *= operand;
                }
                if opcode == 3 {
                    if operand == F::new(0.0_f32) {
                        status[0].fetch_min(failure + 3);
                    }
                    value /= operand;
                }
            } else {
                if opcode == 0 {
                    value = -value;
                }
                if opcode == 2 {
                    value = F::abs(value);
                }
                if opcode == 3 {
                    if value < F::new(0.0_f32) {
                        status[0].fetch_min(failure + 2);
                    }
                    value = F::sqrt(value);
                }
                if opcode == 4 {
                    value = F::floor(value);
                }
                if opcode == 5 {
                    value = F::ceil(value);
                }
                if opcode == 6 {
                    if value < F::new(0.0_f32) {
                        value = F::ceil(value);
                    } else {
                        value = F::floor(value);
                    }
                }
                if opcode == 7 {
                    let original = value;
                    let low = F::floor(value);
                    let delta = value - low;
                    value = low;
                    if delta > F::new(0.5_f32)
                        || (delta == F::new(0.5_f32) && low % F::new(2.0_f32) != F::new(0.0_f32))
                    {
                        value = low + F::new(1.0_f32);
                    }
                    if value == F::new(0.0_f32) {
                        if original < F::new(0.0_f32) {
                            value = negative_zero.get::<F>();
                        } else if original == F::new(0.0_f32) {
                            value = original;
                        }
                    }
                }
                if opcode == 9 {
                    value *= value;
                }
            }
            if value.is_nan() || value.is_inf() {
                status[0].fetch_min(failure + 4);
            }
        }
        output[ABSOLUTE_POS] = value;
    }
}
