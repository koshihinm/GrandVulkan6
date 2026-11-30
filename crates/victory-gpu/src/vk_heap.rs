//! The title's descriptor heaps as Vulkan descriptor sets.
//!
//! The translated shaders reach most resources through the heaps
//! (`ResourceDescriptorHeap[i]`, `SamplerDescriptorHeap[i]`: the index is
//! the title's own descriptor index). In Vulkan the view heap is one
//! update-after-bind set with an array per descriptor type, the bindings
//! [`HeapSlot`] numbers, each as long as the heap; the sampler heap is a
//! set with one array of samplers. Every pipeline layout has them at sets
//! [`RESOURCE_SET`] and [`SAMPLER_SET`], after the root descriptors' set 0,
//! and the converter is told so ([`HEAP`]).
//!
//! shortcut: the layouts only. Writing the title's descriptors into the
//! sets (decoding its RDNA image and buffer descriptors into views of host
//! resources) comes with title memory on the card.

use ash::{Device, vk};
use victory_shader::emit::spirv::{Heap, HeapSlot};

use crate::vk_gpu::Gpu;

/// The set of the view heap.
pub const RESOURCE_SET: u32 = 1;
/// The set of the sampler heap.
pub const SAMPLER_SET: u32 = 2;
/// Where the converter puts heap accesses.
pub const HEAP: Heap = Heap { resources: RESOURCE_SET, samplers: SAMPLER_SET };

/// The most views a D3D12 view heap holds (tier 3 binding).
const MOST_VIEWS: u32 = 1 << 20;
/// The most samplers a D3D12 sampler heap holds.
const MOST_SAMPLERS: u32 = 2048;

/// The heaps' set layouts, and an empty one for a pipeline whose root
/// signature has no root descriptors (set 0 must exist below the heaps).
pub struct HeapLayouts {
    device: Device,
    pub resources: vk::DescriptorSetLayout,
    pub samplers: vk::DescriptorSetLayout,
    pub empty: vk::DescriptorSetLayout,
    /// Descriptors in each array of the view heap's set.
    pub views: u32,
    /// Samplers in the sampler heap's set.
    pub sampler_count: u32,
}

impl Drop for HeapLayouts {
    fn drop(&mut self) {
        // SAFETY: made on this device; pipelines made with them are gone.
        unsafe {
            for layout in [self.resources, self.samplers, self.empty] {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

/// The Vulkan descriptor type of a slot.
pub fn descriptor_type(slot: HeapSlot) -> vk::DescriptorType {
    match slot {
        HeapSlot::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        HeapSlot::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        HeapSlot::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        HeapSlot::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        HeapSlot::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        HeapSlot::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
    }
}

/// How many descriptors each view array can hold on this device: the
/// heap's size, or less if the device's update-after-bind limits are lower.
fn view_count(limits: &vk::PhysicalDeviceDescriptorIndexingProperties<'_>) -> u32 {
    [
        MOST_VIEWS,
        limits.max_per_stage_descriptor_update_after_bind_sampled_images,
        limits.max_per_stage_descriptor_update_after_bind_storage_images,
        limits.max_per_stage_descriptor_update_after_bind_storage_buffers,
        limits.max_per_stage_descriptor_update_after_bind_uniform_buffers,
        limits.max_descriptor_set_update_after_bind_sampled_images,
        limits.max_descriptor_set_update_after_bind_storage_images,
        limits.max_descriptor_set_update_after_bind_storage_buffers,
        limits.max_descriptor_set_update_after_bind_uniform_buffers,
        // All six arrays count towards the stage's total.
        limits.max_per_stage_update_after_bind_resources / 6,
    ]
    .into_iter()
    .min()
    .unwrap_or(0)
}

impl Gpu {
    /// The heaps' set layouts; `None` without the descriptor indexing
    /// features.
    pub fn create_heap_layouts(&self) -> Result<Option<HeapLayouts>, vk::Result> {
        if !self.descriptor_indexing {
            return Ok(None);
        }
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut indexing);
        // SAFETY: a plain query; the chain lives through the call.
        unsafe { self.instance.get_physical_device_properties2(self.physical_device, &mut properties) };
        let views = view_count(&indexing);
        let sampler_count = MOST_SAMPLERS.min(indexing.max_descriptor_set_update_after_bind_samplers);
        let stages = vk::ShaderStageFlags::ALL;
        let flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;

        let make = |bindings: &[vk::DescriptorSetLayoutBinding<'_>]| {
            let binding_flags = vec![flags; bindings.len()];
            let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(bindings)
                .push_next(&mut flags_info);
            // SAFETY: `info` and what it points to live through the call.
            unsafe { self.device.create_descriptor_set_layout(&info, None) }
        };
        let resource_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = HeapSlot::ALL
            .iter()
            .map(|&slot| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(slot as u32)
                    .descriptor_type(descriptor_type(slot))
                    .descriptor_count(views)
                    .stage_flags(stages)
            })
            .collect();
        let resources = make(&resource_bindings)?;
        let samplers = match make(&[vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(sampler_count)
            .stage_flags(stages)])
        {
            Ok(layout) => layout,
            Err(e) => {
                // SAFETY: made above, used by nothing.
                unsafe { self.device.destroy_descriptor_set_layout(resources, None) };
                return Err(e);
            }
        };
        // SAFETY: an empty layout.
        let empty = match unsafe { self.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None) } {
            Ok(layout) => layout,
            Err(e) => {
                // SAFETY: made above, used by nothing.
                unsafe {
                    self.device.destroy_descriptor_set_layout(resources, None);
                    self.device.destroy_descriptor_set_layout(samplers, None);
                }
                return Err(e);
            }
        };
        tracing::info!(views, samplers = sampler_count, "Vulkan descriptor heap layouts");
        Ok(Some(HeapLayouts { device: self.device.clone(), resources, samplers, empty, views, sampler_count }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_count_is_the_lowest_limit() {
        let mut limits = vk::PhysicalDeviceDescriptorIndexingProperties {
            max_per_stage_descriptor_update_after_bind_sampled_images: u32::MAX,
            max_per_stage_descriptor_update_after_bind_storage_images: u32::MAX,
            max_per_stage_descriptor_update_after_bind_storage_buffers: u32::MAX,
            max_per_stage_descriptor_update_after_bind_uniform_buffers: u32::MAX,
            max_descriptor_set_update_after_bind_sampled_images: u32::MAX,
            max_descriptor_set_update_after_bind_storage_images: u32::MAX,
            max_descriptor_set_update_after_bind_storage_buffers: u32::MAX,
            max_descriptor_set_update_after_bind_uniform_buffers: 500_000,
            max_per_stage_update_after_bind_resources: u32::MAX,
            ..Default::default()
        };
        assert_eq!(view_count(&limits), 500_000);
        limits.max_descriptor_set_update_after_bind_uniform_buffers = u32::MAX;
        assert_eq!(view_count(&limits), MOST_VIEWS);
    }

    #[test]
    fn heap_layouts_are_made_where_descriptor_indexing_is() {
        let Some(gpu) = Gpu::headless() else { return };
        let layouts = gpu.create_heap_layouts().unwrap();
        assert_eq!(layouts.is_some(), gpu.descriptor_indexing);
        if let Some(l) = layouts {
            assert!(l.views > 0 && l.sampler_count > 0);
        }
    }
}
