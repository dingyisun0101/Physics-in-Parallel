//! Recycles an unpublished full owner only at its statically proven last use.
//! Retained roots and live aliases keep their independent immutable source values.
use super::{
    compiled::{CompiledKind, Program},
    element::Element,
    runtime::{NativeValue, read_values},
};
use staged_compute::{KernelContext, Phase};
use std::sync::Arc;

/// Reusing a transient allocation changes neither the represented numbers nor
/// the published ownership graph. Numerical failure drops the whole launch.
pub(super) fn addition<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
    index: usize,
    values: &mut [Option<NativeValue<R>>],
) -> staged_compute::Result<Option<NativeValue<R>>> {
    let instruction = &program.instructions[index];
    let CompiledKind::Addition(left, right) = instruction.kind else {
        return Ok(None);
    };
    let length = instruction.layout.len();
    let mut candidate = None;
    for source in [left, right] {
        if !program.release_after[index].contains(&source) {
            continue;
        }
        let source_value = values[source].as_ref().expect("live compiled operand");
        if Arc::strong_count(&source_value.owner) == 1
            && source_value.layout.contiguous_range() == Some(0..length)
            // Native owners charge exactly their immutable physical entry span.
            // A prefix view must not qualify as a complete reusable owner. This
            // metadata proof avoids taking a read lock just before the write lock.
            && length.checked_mul(std::mem::size_of::<R>())
                == Some(source_value.owner.byte_len())
        {
            candidate = Some(source);
            break;
        }
    }
    let Some(candidate) = candidate else {
        return Ok(None);
    };
    let bounds = values[left]
        .as_ref()
        .expect("live left operand")
        .bounds
        .zip(values[right].as_ref().expect("live right operand").bounds)
        .and_then(|(left, right)| R::addition_bounds(left, right));
    let source = values[candidate].take().expect("proved last-use owner");
    {
        let native = context.host(&source.owner)?;
        #[cfg(feature = "cuda")]
        native.synchronize(context)?;
        let mut output = native.values.write().map_err(|_| {
            staged_compute::Error::new(
                Phase::Execution,
                "transient native storage lock was poisoned",
            )
        })?;
        native.invalidate();
        let checked = |entry, left: R, right: R| {
            if bounds.is_some() {
                Ok(left.native_addition(right))
            } else {
                left.checked_addition(right).map_err(|error| {
                    super::runtime::numerical_error(super::diagnostic::at_entry::<R>(
                        error,
                        instruction.object,
                        "tensor/scalar addition",
                        entry,
                        &instruction.axes,
                    ))
                })
            }
        };
        if bounds.is_some() && left == right {
            double_slice(&mut output);
        } else if left == right {
            for (entry, value) in output.iter_mut().enumerate() {
                *value = checked(entry, *value, *value)?;
            }
        } else {
            let other = values[if candidate == left { right } else { left }]
                .as_ref()
                .expect("other live operand");
            let input = read_values(context, &other.owner)?;
            if let Some(range) = other.layout.contiguous_range() {
                if bounds.is_some() {
                    if candidate == left {
                        add_slice::<R, false>(&mut output, &input[range]);
                    } else {
                        add_slice::<R, true>(&mut output, &input[range]);
                    }
                } else {
                    for (entry, (value, other)) in output.iter_mut().zip(&input[range]).enumerate()
                    {
                        *value = if candidate == left {
                            checked(entry, *value, *other)?
                        } else {
                            checked(entry, *other, *value)?
                        };
                    }
                }
            } else {
                for (entry, (value, position)) in
                    output.iter_mut().zip(other.layout.positions()).enumerate()
                {
                    *value = if candidate == left {
                        checked(entry, *value, input[position])?
                    } else {
                        checked(entry, input[position], *value)?
                    };
                }
            }
        }
    }
    Ok(Some(NativeValue {
        owner: source.owner,
        layout: Arc::clone(&instruction.layout),
        bounds,
    }))
}

/// The compiled range proof makes this loop infallible. Keeping diagnostics and
/// operand-order dispatch outside it allows the native compiler to vectorize.
#[inline(never)]
fn add_slice<R: Element, const REVERSED: bool>(output: &mut [R], input: &[R]) {
    for (value, other) in output.iter_mut().zip(input) {
        *value = if REVERSED {
            other.native_addition(*value)
        } else {
            value.native_addition(*other)
        };
    }
}
/// The same proof covers x+x without constructing a second shared owner.
#[inline(never)]
fn double_slice<R: Element>(output: &mut [R]) {
    for value in output {
        *value = value.native_addition(*value);
    }
}
