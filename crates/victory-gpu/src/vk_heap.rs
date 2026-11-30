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
use victory_shader::emit::StaticSampler;
use victory_shader::emit::spirv::{Heap, HeapSlot};

use crate::vk_gpu::Gpu;

/// The set of the view heap.
pub const RESOURCE_SET: u32 = 1;
/// The set of the sampler heap.
pub const SAMPLER_SET: u32 = 2;
/// Where the converter puts heap accesses.
pub const HEAP: Heap = Heap { resources: RESOURCE_SET, samplers: SAMPLER_SET };
/// The set of a shader's immediate samplers (`s<n>` is binding n).
pub const STATIC_SAMPLER_SET: u32 = 3;

/// A shader's immediate samplers as Vulkan samplers, and the set layout
/// that holds them as immutable samplers.
pub struct StaticSamplers {
    device: Device,
    samplers: Vec<vk::Sampler>,
    pub layout: vk::DescriptorSetLayout,
}

impl Drop for StaticSamplers {
    fn drop(&mut self) {
        // SAFETY: made on this device; pipelines made with them are gone.
        unsafe {
            self.device.destroy_descriptor_set_layout(self.layout, None);
            for &s in &self.samplers {
                self.device.destroy_sampler(s, None);
            }
        }
    }
}

/// A `D3D12_FILTER`'s minification, magnification and mip filters, whether
/// it is anisotropic, and its reduction (0 standard, 1 comparison, 2 min,
/// 3 max).
fn filter(f: u32) -> (vk::Filter, vk::Filter, vk::SamplerMipmapMode, bool, u32) {
    let pick = |bits: u32| if bits & 1 != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let mip = if f & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST };
    (pick(f >> 4), pick(f >> 2), mip, f & 0x40 != 0, (f >> 7) & 3)
}

/// A `D3D12_TEXTURE_ADDRESS_MODE`.
fn address(mode: u32) -> vk::SamplerAddressMode {
    match mode {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        // Mirror once needs a device feature; mirrored repeat is close.
        5 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        _ => vk::SamplerAddressMode::REPEAT,
    }
}

/// The Vulkan sampler description of a D3D12 static sampler.
pub fn sampler_info(s: &StaticSampler) -> vk::SamplerCreateInfo<'static> {
    let (min, mag, mip, anisotropic, reduction) = filter(s.filter);
    let border = match s.border {
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    };
    let mut info = vk::SamplerCreateInfo::default()
        .min_filter(min)
        .mag_filter(mag)
        .mipmap_mode(mip)
        .address_mode_u(address(s.address[0]))
        .address_mode_v(address(s.address[1]))
        .address_mode_w(address(s.address[2]))
        .mip_lod_bias(s.mip_lod_bias)
        .min_lod(s.min_lod)
        .max_lod(s.max_lod.max(s.min_lod))
        .border_color(border);
    if anisotropic && s.max_anisotropy > 1 {
        info = info.anisotropy_enable(true).max_anisotropy(s.max_anisotropy.min(16) as f32);
    }
    if reduction == 1 {
        let compare = match s.comparison {
            1..=8 => vk::CompareOp::from_raw(s.comparison as i32 - 1),
            _ => vk::CompareOp::NEVER,
        };
        info = info.compare_enable(true).compare_op(compare);
    }
    info
}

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

/// The heaps' layouts of the host's device, made once; `None` without the
/// descriptor indexing features.
pub fn layouts(gpu: &'static Gpu) -> Option<&'static HeapLayouts> {
    // By device (one in a run; tests make several), made once each.
    type Made = std::collections::HashMap<u64, Option<&'static HeapLayouts>>;
    static LAYOUTS: std::sync::Mutex<Option<Made>> = std::sync::Mutex::new(None);
    let mut all = LAYOUTS.lock().unwrap_or_else(|e| e.into_inner());
    *all.get_or_insert_with(Made::new).entry(vk::Handle::as_raw(gpu.device.handle())).or_insert_with(|| match gpu.create_heap_layouts() {
        Ok(layouts) => layouts.map(|l| {
            // Shaders translated from now on clamp view heap indices to the
            // arrays' last element, kept null: an index a shader computes
            // past the arrays would read a descriptor that is not there.
            victory_shader::emit::set_view_heap_limit(l.views.saturating_sub(1));
            &*Box::leak(Box::new(l))
        }),
        Err(e) => {
            tracing::warn!("no Vulkan descriptor heap layouts ({e:?}): heap accesses are refused");
            None
        }
    })
}

impl Gpu {
    /// `samplers` as Vulkan samplers in an immutable-sampler set layout.
    pub fn create_static_samplers(&self, samplers: &[StaticSampler]) -> Result<StaticSamplers, vk::Result> {
        let mut made = StaticSamplers { device: self.device.clone(), samplers: Vec::new(), layout: vk::DescriptorSetLayout::null() };
        for s in samplers {
            // SAFETY: a plain description.
            made.samplers.push(unsafe { self.device.create_sampler(&sampler_info(s), None)? });
        }
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = made
            .samplers
            .iter()
            .enumerate()
            .map(|(i, s)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL)
                    .immutable_samplers(std::slice::from_ref(s))
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `info` and the samplers it names live through the call.
        made.layout = unsafe { self.device.create_descriptor_set_layout(&info, None)? };
        Ok(made)
    }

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

#[cfg(test)]
mod sampler_tests {
    use super::*;

    #[test]
    fn d3d12_samplers_become_vulkan_ones() {
        // Trilinear, wrap, a comparison (LESS_EQUAL) and anisotropy left off.
        let s = StaticSampler {
            filter: 0x95,
            address: [1, 3, 4],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 4,
            border: 2,
            min_lod: 0.0,
            max_lod: 13.0,
        };
        let info = sampler_info(&s);
        assert_eq!((info.min_filter, info.mag_filter), (vk::Filter::LINEAR, vk::Filter::LINEAR));
        assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
        assert_eq!(info.address_mode_v, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(info.address_mode_w, vk::SamplerAddressMode::CLAMP_TO_BORDER);
        assert_eq!((info.compare_enable, info.compare_op), (vk::TRUE, vk::CompareOp::LESS_OR_EQUAL));
        assert_eq!(info.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        assert_eq!(info.anisotropy_enable, vk::FALSE);

        let Some(gpu) = Gpu::headless() else { return };
        let made = gpu.create_static_samplers(&[s, s]).unwrap();
        assert_ne!(made.layout, vk::DescriptorSetLayout::null());
    }
}
