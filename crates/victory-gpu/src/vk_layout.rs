//! Vulkan descriptor set layouts and the pipeline layout from a root
//! signature [`Plan`] (`vk_root`).
//!
//! Unbounded D3D12 ranges become variable-count bindings that are
//! partially bound and updatable after bind, which the device features
//! `vk_gpu` enables allow (`runtime_descriptor_array`,
//! `descriptor_binding_partially_bound`,
//! `descriptor_binding_variable_descriptor_count` and the update-after-bind
//! features of the sampled and storage image and the storage and uniform
//! buffer types).
//!
//! shortcut: the descriptor type of an SRV or UAV is only known from the
//! shader (a texture or a buffer). [`default_descriptor_type`] guesses
//! without it (SRV as a sampled image, UAV as a storage buffer); the caller
//! passes its own chooser once the translated shader's resource list can say.
//! Texel buffer types are never guessed because update-after-bind is not
//! enabled for them.

use std::fmt;

use ash::{Device, vk};

use crate::vk_gpu::Gpu;
use crate::vk_heap::HeapLayouts;
use crate::vk_root::{Binding, Plan, RangeKind, mask_stages};

/// The most descriptors a variable-count (unbounded) binding is created
/// with when the caller gives no other limit.
pub const DEFAULT_MAX_UNBOUNDED: u32 = 16_384;

#[derive(Debug)]
pub enum LayoutError {
    Vulkan(vk::Result),
    /// The plan's push-constant range is over the device's limit; the
    /// caller must keep the root constants in a buffer instead.
    PushTooLarge {
        size: u32,
        max: u32,
    },
    /// The plan has this many sets, more than fit below the heaps' sets.
    SetsBelowHeap(usize),
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan(r) => write!(f, "vulkan: {r}"),
            Self::PushTooLarge { size, max } => {
                write!(f, "root constants need {size} bytes, device allows {max}")
            }
            Self::SetsBelowHeap(n) => write!(f, "{n} descriptor sets below the heaps' (at most 1)"),
        }
    }
}

impl std::error::Error for LayoutError {}

impl From<vk::Result> for LayoutError {
    fn from(r: vk::Result) -> Self {
        Self::Vulkan(r)
    }
}

/// A guess at a binding's Vulkan descriptor type without the shader. See
/// the module notes.
pub fn default_descriptor_type(binding: &Binding) -> vk::DescriptorType {
    match binding.kind {
        RangeKind::Cbv => vk::DescriptorType::UNIFORM_BUFFER,
        RangeKind::Sampler => vk::DescriptorType::SAMPLER,
        RangeKind::Srv => vk::DescriptorType::SAMPLED_IMAGE,
        RangeKind::Uav => vk::DescriptorType::STORAGE_BUFFER,
    }
}

/// What [`Gpu::create_layout_from_plan`] made: one layout per set of the
/// plan (index = set number) and the pipeline layout over them.
pub struct PlanLayout {
    device: Device,
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    pub pipeline_layout: vk::PipelineLayout,
    pub push: Option<vk::PushConstantRange>,
}

impl Drop for PlanLayout {
    fn drop(&mut self) {
        // SAFETY: the handles were made on this device and nothing else
        // owns them; the pipeline layout goes first.
        unsafe {
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            for &layout in &self.set_layouts {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

impl Gpu {
    /// Creates the layouts a [`Plan`] describes.
    ///
    /// * `choose` gives each binding's descriptor type.
    /// * `mesh_shaders`: whether `VK_EXT_mesh_shader` is enabled; stage masks
    ///   are cut accordingly (`vk_root::mask_stages`).
    /// * `max_unbounded` is the descriptor count an unbounded range is
    ///   created with ([`DEFAULT_MAX_UNBOUNDED`]); it must not be over the
    ///   device's update-after-bind limit for the type.
    /// * `max_push_constants` is the device's `maxPushConstantsSize`.
    /// * `statics`: the immediate samplers' set layout, after the heaps'
    ///   (`vk_heap::STATIC_SAMPLER_SET`); only with `heap`.
    /// * `heap`: the descriptor heaps' layouts, put after the plan's set 0
    ///   (`vk_heap::RESOURCE_SET`, `vk_heap::SAMPLER_SET`); the plan then has
    ///   at most that one set.
    #[allow(clippy::too_many_arguments)] // each a part of the layout
    pub fn create_layout_from_plan(
        &self,
        plan: &Plan,
        choose: &dyn Fn(&Binding) -> vk::DescriptorType,
        mesh_shaders: bool,
        max_unbounded: u32,
        max_push_constants: u32,
        heap: Option<&HeapLayouts>,
        statics: Option<vk::DescriptorSetLayout>,
    ) -> Result<PlanLayout, LayoutError> {
        if heap.is_some() && plan.sets.len() > crate::vk_heap::RESOURCE_SET as usize {
            return Err(LayoutError::SetsBelowHeap(plan.sets.len()));
        }
        if let Some(range) = plan.push {
            let end = range.offset + range.size;
            if end > max_push_constants {
                return Err(LayoutError::PushTooLarge {
                    size: end,
                    max: max_push_constants,
                });
            }
        }

        // Everything made so far is freed if a later step fails.
        let mut made = PlanLayout {
            device: self.device.clone(),
            set_layouts: Vec::with_capacity(plan.sets.len()),
            pipeline_layout: vk::PipelineLayout::null(),
            push: None,
        };

        for set in &plan.sets {
            let mut bindings = Vec::with_capacity(set.bindings.len());
            let mut flags = Vec::with_capacity(set.bindings.len());
            let mut update_after_bind = false;
            for b in &set.bindings {
                let count = if b.variable { max_unbounded } else { b.count };
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b.binding)
                        .descriptor_type(choose(b))
                        .descriptor_count(count)
                        .stage_flags(vk::ShaderStageFlags::from_raw(mask_stages(
                            b.stages,
                            mesh_shaders,
                        ))),
                );
                if b.variable {
                    update_after_bind = true;
                    flags.push(
                        vk::DescriptorBindingFlags::PARTIALLY_BOUND
                            | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT
                            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
                    );
                } else {
                    flags.push(vk::DescriptorBindingFlags::empty());
                }
            }

            let mut flags_info =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let mut info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            if update_after_bind {
                info = info
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .push_next(&mut flags_info);
            }
            // SAFETY: `info` and what it points to outlive the call.
            let layout = unsafe { self.device.create_descriptor_set_layout(&info, None)? };
            made.set_layouts.push(layout);
        }

        let push: Vec<vk::PushConstantRange> = plan
            .push
            .map(|r| {
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::from_raw(mask_stages(
                        r.stages,
                        mesh_shaders,
                    )))
                    .offset(r.offset)
                    .size(r.size)
            })
            .into_iter()
            .collect();
        let mut sets = made.set_layouts.clone();
        if let Some(heap) = heap {
            if sets.is_empty() {
                sets.push(heap.empty);
            }
            sets.extend([heap.resources, heap.samplers]);
            // The immediate samplers' set follows the heaps'.
            if let Some(statics) = statics {
                sets.push(statics);
            }
        }
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&push);
        // SAFETY: `info` and what it points to outlive the call.
        made.pipeline_layout = unsafe { self.device.create_pipeline_layout(&info, None)? };
        made.push = push.first().copied();
        Ok(made)
    }
}
