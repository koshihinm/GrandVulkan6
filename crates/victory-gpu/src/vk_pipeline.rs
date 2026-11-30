//! A translated compute shader as a Vulkan compute pipeline, and a dispatch
//! of it.
//!
//! The chain, for one `victory_shader::emit::HostShader`:
//!
//! 1. its host root signature (user data, root CBVs, SRVs, UAVs) becomes
//!    root parameters (`vk_root::host_root`) and a binding plan
//!    (`vk_root::plan`): user data is the push-constant range, root
//!    descriptors are the bindings of set 0;
//! 2. its DXIL becomes SPIR-V (`victory_shader::emit::spirv::convert`) with
//!    the bindings placed where that plan says;
//! 3. descriptor set layouts and the pipeline layout come from the plan
//!    (`vk_layout`), the compute pipeline from the module and the layout.
//!
//! shortcuts (a first path, enough for a shader that reads only its user
//! data and root buffers):
//!
//! * Shaders that pick descriptors from the view heap (SM 6.6 dynamic
//!   resources) or read descriptor tables are not supported: their bindings
//!   are absent from the map, so the conversion refuses them.
//! * Root descriptors are plain buffer bindings of set 0 (storage buffers
//!   for SRVs and UAVs, uniform buffers for CBVs). Allocating and writing
//!   those sets is the caller's: [`Gpu::record_compute_dispatch`] binds
//!   what it is given.
//! * The SPIR-V entry point is assumed to be `main`.

use std::fmt;

use ash::{Device, vk};
use victory_shader::HwStage;
use victory_shader::emit::spirv::{self, SpirvError};
use victory_shader::emit::{HostShader, ROOT_CBV_SPACE, USER_DATA_SPACE};

use crate::vk_gpu::Gpu;
use crate::vk_heap::{HeapLayouts, StaticSamplers};
use crate::vk_layout::{DEFAULT_MAX_UNBOUNDED, LayoutError, PlanLayout};
use crate::vk_root::{self, HostRootInput, Mapped, Place, Plan, PlanError, RangeKind, Visibility};

/// The binding map `dxil-spirv` takes, from the places `vk_root` chose, with
/// heap accesses going to `heap` (`vk_heap`).
pub fn binding_map(plan: &Plan, mapped: &[Mapped], heap: Option<spirv::Heap>) -> spirv::BindingMap {
    spirv::BindingMap {
        entries: mapped
            .iter()
            .map(|m| spirv::Entry {
                class: match m.class {
                    RangeKind::Srv => spirv::Class::Srv,
                    RangeKind::Uav => spirv::Class::Uav,
                    RangeKind::Cbv => spirv::Class::Cbv,
                    RangeKind::Sampler => spirv::Class::Sampler,
                },
                space: m.space,
                register: m.register,
                target: match m.place {
                    Place::Descriptor { set, binding } => {
                        spirv::Target::Descriptor { set, binding }
                    }
                    Place::Push { offset_in_words } => spirv::Target::Push { offset_in_words },
                },
            })
            .collect(),
        heap,
        root_constant_words: plan.push.map_or(0, |r| r.size / 4),
        static_samplers: None,
        static_sampler_base: 0,
        record_outputs: false,
        record_inputs: false,
        link_inputs: None,
    }
}

#[derive(Debug)]
pub enum ComputeError {
    /// The shader is not a compute shader.
    NotCompute,
    Plan(PlanError),
    Convert(SpirvError),
    Layout(LayoutError),
    Vulkan(vk::Result),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompute => write!(f, "not a compute shader"),
            Self::Plan(e) => write!(f, "root signature: {e}"),
            Self::Convert(e) => write!(f, "SPIR-V: {e}"),
            Self::Layout(e) => write!(f, "layout: {e}"),
            Self::Vulkan(e) => write!(f, "vulkan: {e}"),
        }
    }
}

impl std::error::Error for ComputeError {}

impl From<PlanError> for ComputeError {
    fn from(e: PlanError) -> Self {
        Self::Plan(e)
    }
}
impl From<SpirvError> for ComputeError {
    fn from(e: SpirvError) -> Self {
        Self::Convert(e)
    }
}
impl From<LayoutError> for ComputeError {
    fn from(e: LayoutError) -> Self {
        Self::Layout(e)
    }
}
impl From<vk::Result> for ComputeError {
    fn from(e: vk::Result) -> Self {
        Self::Vulkan(e)
    }
}

/// A compute pipeline made from a translated shader.
pub struct VkCompute {
    device: Device,
    pub layout: PlanLayout,
    pub pipeline: vk::Pipeline,
    /// The binding plan the pipeline was made from: which set and binding
    /// each root descriptor is, and the push-constant range.
    pub plan: Plan,
    /// The shader's immediate samplers (set `vk_heap::STATIC_SAMPLER_SET`).
    pub statics: Option<StaticSamplers>,
}

impl Drop for VkCompute {
    fn drop(&mut self) {
        // SAFETY: made on this device, not shared; the layout drops after.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

impl Gpu {
    /// Makes a compute pipeline from a translated compute shader.
    ///
    /// `mesh_shaders`, `max_push_constants` and `heap` are as for
    /// [`Gpu::create_layout_from_plan`]; with `heap` the shader's heap
    /// accesses go to the heaps' sets (`vk_heap`), without it they are
    /// refused.
    pub fn create_compute_from_host_shader(
        &self,
        api: &spirv::Api,
        host: &HostShader,
        mesh_shaders: bool,
        max_push_constants: u32,
        heap: Option<&HeapLayouts>,
    ) -> Result<VkCompute, ComputeError> {
        if !matches!(host.stage, HwStage::Cs) {
            return Err(ComputeError::NotCompute);
        }
        let input = HostRootInput {
            user_data_dwords: host.user_data_dwords(),
            root_cbvs: &host.root_cbvs,
            root_srvs: &host.root_srvs,
            root_uavs: &host.root_uavs,
        };
        let (params, bindings) =
            vk_root::host_root(&input, USER_DATA_SPACE, ROOT_CBV_SPACE, Visibility::All);
        let plan = vk_root::plan(&params)?;
        let mut map = binding_map(&plan, &vk_root::map_bindings(&plan, &bindings), heap.map(|_| crate::vk_heap::HEAP));
        let statics = match (heap, host.static_samplers.is_empty()) {
            (Some(_), false) => {
                map.static_samplers = Some((crate::vk_heap::STATIC_SAMPLER_SET, host.static_samplers.len() as u32));
                Some(self.create_static_samplers(&host.static_samplers)?)
            }
            _ => None,
        };

        let words = spirv::convert(api, &host.dxil, None, Some(&map))?;
        let module = self.create_shader_module(&words)?;
        // Root views are raw buffers (HostShader's notes); root CBVs are
        // uniform buffers.
        let layout = self.create_layout_from_plan(
            &plan,
            &|b| match b.kind {
                RangeKind::Cbv => vk::DescriptorType::UNIFORM_BUFFER,
                RangeKind::Sampler => vk::DescriptorType::SAMPLER,
                RangeKind::Srv | RangeKind::Uav => vk::DescriptorType::STORAGE_BUFFER,
            },
            mesh_shaders,
            DEFAULT_MAX_UNBOUNDED,
            max_push_constants,
            heap,
            statics.as_ref().map(|s| s.layout),
        )?;

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module.handle)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.pipeline_layout);
        // SAFETY: `info` and what it points to outlive the call.
        let made = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        let pipeline = match made {
            Ok(mut handles) => handles.remove(0),
            Err((partial, error)) => {
                // SAFETY: handles the call made and nothing else holds.
                unsafe {
                    for handle in partial {
                        self.device.destroy_pipeline(handle, None);
                    }
                }
                return Err(error.into());
            }
        };
        // The module is not needed once the pipeline exists: it drops here.
        drop(module);

        Ok(VkCompute {
            device: self.device.clone(),
            layout,
            pipeline,
            plan,
            statics,
        })
    }

    /// Records a dispatch of `compute` into `commands`: binds the pipeline
    /// and the descriptor `sets` given (set 0 onward; none is fine for a
    /// shader with no root descriptors), pushes `user_data` into the
    /// push-constant range (at most as many dwords as the range holds), and
    /// dispatches `groups`.
    ///
    /// # Safety
    /// `commands` must be in the recording state, from this device; `sets`
    /// must match `compute.plan`'s layouts and stay alive until the work
    /// finishes.
    pub unsafe fn record_compute_dispatch(
        &self,
        commands: vk::CommandBuffer,
        compute: &VkCompute,
        sets: &[vk::DescriptorSet],
        user_data: &[u32],
        groups: [u32; 3],
    ) {
        // SAFETY: as the function's contract says.
        unsafe {
            self.device.cmd_bind_pipeline(
                commands,
                vk::PipelineBindPoint::COMPUTE,
                compute.pipeline,
            );
            if !sets.is_empty() {
                self.device.cmd_bind_descriptor_sets(
                    commands,
                    vk::PipelineBindPoint::COMPUTE,
                    compute.layout.pipeline_layout,
                    0,
                    sets,
                    &[],
                );
            }
            if let Some(range) = compute.layout.push {
                let words = user_data.len().min((range.size / 4) as usize);
                if words > 0 {
                    let bytes =
                        std::slice::from_raw_parts(user_data.as_ptr().cast::<u8>(), words * 4);
                    self.device.cmd_push_constants(
                        commands,
                        compute.layout.pipeline_layout,
                        range.stage_flags,
                        range.offset,
                        bytes,
                    );
                }
            }
            self.device
                .cmd_dispatch(commands, groups[0], groups[1], groups[2]);
        }
    }
}
