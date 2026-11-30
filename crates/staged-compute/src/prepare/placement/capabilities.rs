use super::DeviceCapabilities;
#[cfg(feature = "cuda")]
use super::ScalarFormat;
use crate::ExecutionContext;
impl ExecutionContext {
    /// Queries initialized GPU capabilities without exposing upstream backend types.
    pub fn gpu_capabilities(&self) -> Option<DeviceCapabilities> {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.inner.gpu {
            use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
            let formats = [
                (ScalarFormat::Int8, ElemType::Int(IntKind::I8)),
                (ScalarFormat::Int16, ElemType::Int(IntKind::I16)),
                (ScalarFormat::Int32, ElemType::Int(IntKind::I32)),
                (ScalarFormat::Int64, ElemType::Int(IntKind::I64)),
                (ScalarFormat::Uint8, ElemType::UInt(UIntKind::U8)),
                (ScalarFormat::Uint16, ElemType::UInt(UIntKind::U16)),
                (ScalarFormat::Uint32, ElemType::UInt(UIntKind::U32)),
                (ScalarFormat::Uint64, ElemType::UInt(UIntKind::U64)),
                (ScalarFormat::Float32, ElemType::Float(FloatKind::F32)),
                (ScalarFormat::Float64, ElemType::Float(FloatKind::F64)),
            ];
            let properties = gpu.client.properties();
            return Some(DeviceCapabilities {
                device: gpu.info.id.clone(),
                scalar_formats: formats
                    .into_iter()
                    .filter_map(|(format, element)| {
                        let usage = properties.features.type_usage(element);
                        (usage.contains(cubecl::ir::features::TypeUsage::Buffer)
                            && usage.contains(cubecl::ir::features::TypeUsage::Arithmetic))
                        .then_some(format)
                    })
                    .collect(),
                max_workgroup_size: properties.hardware.max_units_per_cube,
                max_shared_memory_bytes: properties.hardware.max_shared_memory_size,
            });
        }
        None
    }
    /// Accepted device payload limit, capped by physical capacity.
    pub fn gpu_payload_limit(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.inner.gpu {
            return Some(
                gpu.memory
                    .limit
                    .unwrap_or(gpu.info.memory_bytes)
                    .min(gpu.info.memory_bytes),
            );
        }
        None
    }
}
