//! The title's shader-visible descriptor heaps as the Vulkan heap sets
//! (`vk_heap`): slot `i` of the view heap is element `i` of each array of the
//! resource set (the shader picks the array by how it reads the slot), slot
//! `i` of the sampler heap element `i` of the sampler set.
//!
//! Every slot starts as a null descriptor (reads give zeros:
//! `VK_EXT_robustness2`), samplers as a plain linear sampler. A slot the
//! title wrote is encoded from its record (`crate::descriptor::view`): a
//! constant buffer view as a uniform buffer over imported title memory
//! (`vk_import`), a buffer view as a storage buffer over the buffer's
//! memory, a texture view as an image view of the texture's image
//! (`vk_exec`), a sampler as a Vulkan sampler. A heap is looked at whole
//! the first time it is bound; after that, only the slots written since.
//!
//! shortcuts: typed buffer views (texel buffers), views of textures placed
//! in title memory without a resource object, and the console's own
//! sampler descriptions stay null or plain; one view heap and one sampler
//! heap at a time (binding another looks at it whole again).

use std::collections::HashMap;

use ash::vk;
use victory_shader::emit::spirv::HeapSlot;

use crate::descriptor::{View, VisibleHeap};
use crate::vk_gpu::Gpu;
use crate::vk_heap::HeapLayouts;
use crate::vk_import::TitleMemory;
use crate::vk_memory::{Allocator, Location, VkBuffer};

/// Slots written per `vkUpdateDescriptorSets` call.
const BATCH: usize = 4096;

/// What a texture view needs of its image (`vk_exec` answers).
pub(crate) trait Images {
    /// An image view of the texture `resource` as `format` (`DXGI_FORMAT`,
    /// 0: the resource's own) from `mip`, `mips` levels, for sampling or
    /// (`storage`) for storage; `None` if it has no image or cannot be
    /// viewed so.
    fn view_of(&mut self, resource: usize, format: u32, shape: Shape, storage: bool) -> Option<vk::ImageView>;
    /// Resources whose image was replaced since the last call: views of
    /// them made before name an image that is going.
    fn take_stale(&mut self) -> Vec<usize>;
}

pub(crate) struct Bindings {
    gpu: &'static Gpu,
    pool: vk::DescriptorPool,
    pub(crate) resources: vk::DescriptorSet,
    pub(crate) samplers: vk::DescriptorSet,
    views: u32,
    sampler_count: u32,
    default_sampler: vk::Sampler,
    /// Samplers made from the title's descriptions.
    made_samplers: HashMap<[u32; 13], vk::Sampler>,
    /// The heaps the sets hold now.
    view_heap: Option<VisibleHeap>,
    sampler_heap: Option<VisibleHeap>,
    /// Slots encoded since the start, for the log.
    pub(crate) encoded: u64,
    /// Of those, slots found changed by [`Bindings::refresh`].
    pub(crate) refreshed: u64,
    /// Which sets (`true`: samplers) had their elements past the heap filled.
    filled: Vec<bool>,
    /// The view heap's strides and format kinds
    /// (`victory_shader::emit::SLOT_STRIDES`), dword `i` for slot `i`.
    strides: Option<VkBuffer>,
    /// The view heap's slots that name each resource (by its object), for
    /// encoding them again when its image is replaced.
    by_resource: HashMap<usize, std::collections::HashSet<u32>>,
    /// The resource each view heap slot names now (the other way round).
    slot_resource: HashMap<u32, usize>,
    /// The bytes each slot was last encoded from, as [`Bindings::refresh`]
    /// and [`Bindings::sweep`] see them: the view heap's (32 a slot), the
    /// sampler heap's (16 a slot).
    raw: [Vec<u8>; 2],
    /// Where [`Bindings::sweep`] goes on from, in the view heap.
    sweep_at: u32,
    /// The submission being recorded (set by the executor), and the last
    /// one a draw's or dispatch's table window covered a slot naming each
    /// resource.
    pub(crate) now: u64,
    used: HashMap<usize, u64>,
    /// Slots made null because the image they named was freed for room:
    /// encoded again when a table window covers them (not by the sweep).
    lazy: std::collections::HashSet<u32>,
}

impl Bindings {
    pub(crate) fn new(gpu: &'static Gpu, layouts: &HeapLayouts, allocator: &std::sync::Arc<Allocator>) -> Result<Bindings, vk::Result> {
        let device = &gpu.device;
        let mut sizes: Vec<vk::DescriptorPoolSize> = HeapSlot::ALL
            .iter()
            .map(|&slot| vk::DescriptorPoolSize { ty: crate::vk_heap::descriptor_type(slot), descriptor_count: layouts.views })
            .collect();
        sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: layouts.sampler_count });
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(2)
            .pool_sizes(&sizes);
        // SAFETY: plain creation.
        let pool = unsafe { device.create_descriptor_pool(&info, None)? };
        let set_layouts = [layouts.resources, layouts.samplers];
        // SAFETY: the pool has room for both.
        let sets = match unsafe {
            device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts))
        } {
            Ok(sets) => sets,
            Err(e) => {
                unsafe { device.destroy_descriptor_pool(pool, None) };
                return Err(e);
            }
        };
        let info = vk::SamplerCreateInfo::default()
            .min_filter(vk::Filter::LINEAR)
            .mag_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: plain creation.
        let default_sampler = unsafe { device.create_sampler(&info, None)? };
        let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
        let strides = allocator.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, Location::Upload).ok().filter(|b| {
            b.mapped_ptr().is_some_and(|p| {
                // SAFETY: the mapping is `bytes` long.
                unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
                true
            })
        });
        Ok(Bindings {
            gpu,
            pool,
            resources: sets[0],
            samplers: sets[1],
            views: layouts.views,
            sampler_count: layouts.sampler_count,
            default_sampler,
            made_samplers: HashMap::new(),
            view_heap: None,
            sampler_heap: None,
            encoded: 0,
            refreshed: 0,
            filled: Vec::new(),
            strides,
            by_resource: HashMap::new(),
            slot_resource: HashMap::new(),
            now: 0,
            used: HashMap::new(),
            lazy: std::collections::HashSet::new(),
            raw: [Vec::new(), Vec::new()],
            sweep_at: 0,
        })
    }

    /// Makes the sets hold the heaps `bound` (the title's heap objects),
    /// encoding what was written since the last call.
    pub(crate) fn update(&mut self, bound: &[usize], memory: &mut TitleMemory, images: &mut dyn Images) {
        let written = crate::descriptor::take_written();
        for &object in bound {
            let Some(heap) = crate::descriptor::visible_heap(object) else { continue };
            let current = if heap.samplers { self.sampler_heap } else { self.view_heap };
            if current.map(|h| h.object) != Some(object) {
                self.whole(heap, memory, images);
            }
        }
        let Some(runs) = written else {
            // Too many writes to list: every slot again.
            for heap in [self.view_heap, self.sampler_heap].into_iter().flatten() {
                self.whole(heap, memory, images);
            }
            return;
        };
        let mut views = Vec::new();
        let mut samplers = Vec::new();
        for (at, count) in runs {
            for heap in [self.view_heap, self.sampler_heap].into_iter().flatten() {
                let step = if heap.samplers { 16 } else { 32 };
                let end = heap.start + u64::from(heap.count) * step;
                if at < heap.start || at >= end {
                    continue;
                }
                let first = ((at - heap.start) / step) as u32;
                let last = (first + count).min(heap.count);
                for i in first..last {
                    if heap.samplers { samplers.push(i) } else { views.push(i) }
                }
            }
        }
        if let Some(heap) = self.view_heap {
            self.encode(heap, views.into_iter(), memory, images);
        }
        if let Some(heap) = self.sampler_heap {
            self.encode(heap, samplers.into_iter(), memory, images);
        }
        self.refresh_stale(memory, images);
    }

    /// Encodes again the slots naming resources whose image was replaced
    /// (also while encoding: a slot encoded before the replacement in the
    /// same pass names the old image's view).
    fn refresh_stale(&mut self, memory: &mut TitleMemory, images: &mut dyn Images) {
        let Some(heap) = self.view_heap else { return };
        for _ in 0..4 {
            let stale = images.take_stale();
            if stale.is_empty() {
                return;
            }
            let slots: Vec<u32> = stale.iter().filter_map(|r| self.by_resource.get(r)).flat_map(|s| s.iter().copied()).collect();
            self.encode(heap, slots.into_iter(), memory, images);
        }
    }

    /// Takes `heap` into its set: every slot null (or the plain sampler),
    /// then every slot the title wrote.
    fn whole(&mut self, heap: VisibleHeap, memory: &mut TitleMemory, images: &mut dyn Images) {
        let started = std::time::Instant::now();
        if !heap.samplers {
            // Another view heap: what its slots name is found again.
            self.by_resource.clear();
            self.slot_resource.clear();
            self.lazy.clear();
        }
        if heap.samplers {
            self.sampler_heap = Some(heap);
        } else {
            self.view_heap = Some(heap);
        }
        let limit = if heap.samplers { self.sampler_count } else { self.views };
        let count = heap.count.min(self.usable(heap.samplers));
        // The bytes the slots are encoded from now (what refreshes compare to).
        let step = if heap.samplers { 16 } else { 32 };
        let raw = &mut self.raw[usize::from(heap.samplers)];
        raw.clear();
        raw.resize(count as usize * step, 0);
        if !crate::memory::read_into(heap.start as *const u8, raw) {
            raw.clear();
        }
        self.encode(heap, 0..count, memory, images);
        // The arrays' elements past the heap's slots: null (or the plain
        // sampler), so no index a shader computes reads an unwritten one.
        if !self.filled.contains(&heap.samplers) {
            let rest: Vec<(u32, Encoded)> = (count..limit)
                .map(|i| (i, if heap.samplers { Encoded::Sampler(self.default_sampler) } else { Encoded::Null }))
                .collect();
            for chunk in rest.chunks(BATCH) {
                self.write(chunk);
            }
            self.filled.push(heap.samplers);
        }
        tracing::info!(
            slots = count,
            samplers = heap.samplers,
            ms = started.elapsed().as_millis() as u64,
            "a title descriptor heap taken into the Vulkan heap sets"
        );
    }

    /// Notes that view heap slot `i` names `resource` now (and no longer
    /// what it named before).
    fn names(&mut self, i: u32, resource: Option<usize>) {
        let old = match resource {
            Some(r) => self.slot_resource.insert(i, r),
            None => self.slot_resource.remove(&i),
        };
        if old == resource {
            return;
        }
        if let Some(o) = old
            && let Some(set) = self.by_resource.get_mut(&o)
        {
            set.remove(&i);
            if set.is_empty() {
                self.by_resource.remove(&o);
            }
        }
        if let Some(r) = resource {
            self.by_resource.entry(r).or_default().insert(i);
        }
    }

    /// The last submission a table window covered a slot naming
    /// `resource` (0: none since the start).
    pub(crate) fn last_used(&self, resource: usize) -> u64 {
        self.used.get(&resource).copied().unwrap_or(0)
    }

    /// Makes the slots naming `resource` null (its image is being freed for
    /// room), to be encoded again when a draw's table window covers them.
    pub(crate) fn forget(&mut self, resource: usize) {
        let Some(slots) = self.by_resource.get(&resource) else { return };
        let nulls: Vec<(u32, Encoded)> = slots.iter().map(|&i| (i, Encoded::Null)).collect();
        self.lazy.extend(slots.iter().copied());
        for chunk in nulls.chunks(BATCH) {
            self.write(chunk);
        }
        self.used.remove(&resource);
    }

    /// Whether a view heap slot names `resource`.
    pub(crate) fn named(&self, resource: usize) -> bool {
        self.by_resource.contains_key(&resource)
    }

    /// Encodes `slots` of `heap` from their records.
    fn encode(&mut self, heap: VisibleHeap, slots: impl Iterator<Item = u32>, memory: &mut TitleMemory, images: &mut dyn Images) {
        let limit = self.usable(heap.samplers);
        let before = self.encoded;
        let mut pending: Vec<(u32, Encoded)> = Vec::with_capacity(BATCH);
        for i in slots.filter(|&i| i < limit) {
            let step = if heap.samplers { 16 } else { 32 };
            let view = crate::descriptor::view(heap.start + u64::from(i) * step);
            let encoded = if heap.samplers {
                Encoded::Sampler(self.sampler(view.as_ref()))
            } else {
                self.stride(i, view.as_ref());
                self.names(i, view.as_ref().and_then(resource_of));
                self.resource(view.as_ref(), memory, images)
            };
            pending.push((i, encoded));
            self.encoded += 1;
            if pending.len() == BATCH {
                self.write(&pending);
                pending.clear();
            }
        }
        self.write(&pending);
        let _ = before;
    }

    /// Encodes again the slots `first..first + count` of the bound view
    /// heap (`samplers`: sampler heap) whose descriptor bytes changed since
    /// they were last looked at here. Titles fill descriptor tables by
    /// copying descriptors as plain memory too (per-frame rings), which no
    /// call reports: the slots a draw's tables point at are looked at before
    /// it runs.
    pub(crate) fn refresh(&mut self, samplers: bool, first: u32, count: u32, memory: &mut TitleMemory, images: &mut dyn Images) {
        self.look(samplers, first, count, true, memory, images);
    }

    /// [`Bindings::refresh`]; `table`: the window a draw or dispatch reads
    /// (its slots' textures are in use now, and slots nulled for room are
    /// encoded again), else the sweep.
    fn look(&mut self, samplers: bool, first: u32, count: u32, table: bool, memory: &mut TitleMemory, images: &mut dyn Images) {
        let Some(heap) = (if samplers { self.sampler_heap } else { self.view_heap }) else { return };
        let step = if samplers { 16 } else { 32 };
        let end = first.saturating_add(count).min(heap.count).min(self.usable(samplers));
        if first >= end {
            return;
        }
        // The window's bytes, read at once.
        let mut now = vec![0u8; (end - first) as usize * step];
        if !crate::memory::read_into((heap.start + u64::from(first) * step as u64) as *const u8, &mut now) {
            return;
        }
        let raw = &mut self.raw[usize::from(samplers)];
        let need = end as usize * step;
        if raw.len() < need {
            raw.resize(need, 0);
        }
        let mut changed = Vec::new();
        for (k, bytes) in now.chunks_exact(step).enumerate() {
            let at = (first as usize + k) * step;
            let slot = first + k as u32;
            if raw[at..at + step] != *bytes {
                raw[at..at + step].copy_from_slice(bytes);
                changed.push(slot);
                if !samplers {
                    self.lazy.remove(&slot);
                }
            } else if table && !samplers && !self.lazy.is_empty() && self.lazy.remove(&slot) {
                changed.push(slot);
            }
        }
        if table && !samplers {
            for slot in first..end {
                if let Some(&r) = self.slot_resource.get(&slot) {
                    self.used.insert(r, self.now);
                }
            }
        }
        if !changed.is_empty() {
            self.refreshed += changed.len() as u64;
            self.encode(heap, changed.into_iter(), memory, images);
        }
    }

    /// Looks at the next `slots` slots of the view heap (and the whole
    /// sampler heap), as [`Bindings::refresh`] does, going round the heap
    /// call by call: slots shaders reach by an index they compute (no table
    /// names them) and the title fills as plain memory.
    pub(crate) fn sweep(&mut self, slots: u32, memory: &mut TitleMemory, images: &mut dyn Images) {
        if let Some(heap) = self.view_heap {
            let count = heap.count.min(self.usable(false));
            if self.sweep_at >= count {
                self.sweep_at = 0;
            }
            let first = self.sweep_at;
            self.sweep_at = first.saturating_add(slots);
            self.look(false, first, slots, false, memory, images);
        }
        if let Some(heap) = self.sampler_heap {
            self.look(true, 0, heap.count, false, memory, images);
        }
    }

    /// The slots a title heap may fill: every sampler; every view but the
    /// last, which stays null (translated shaders clamp view indices to it,
    /// `victory_shader::emit::set_view_heap_limit`).
    fn usable(&self, samplers: bool) -> u32 {
        if samplers { self.sampler_count } else { self.views.saturating_sub(1) }
    }

    /// Elements of each array of the resource set.
    pub(crate) fn views(&self) -> u32 {
        self.views
    }

    /// The view heap's strides table, if made: buffer and bytes.
    pub(crate) fn strides(&self) -> Option<(vk::Buffer, u64)> {
        self.strides.as_ref().map(|b| (b.buffer, b.size))
    }

    /// Notes slot `i`'s stride and format kind in the strides table.
    fn stride(&self, i: u32, view: Option<&View>) {
        let Some(p) = self.strides.as_ref().and_then(|b| b.mapped_ptr()) else { return };
        if i >= victory_shader::emit::SLOT_STRIDES_COUNT {
            return;
        }
        let word = view.and_then(buffer_view).map_or(0, |b| b.stride_word());
        // SAFETY: inside the table's mapping; the card is idle (every
        // submission is waited for).
        unsafe { (p as *mut u32).add(i as usize).write(word) };
    }

    fn sampler(&mut self, view: Option<&View>) -> vk::Sampler {
        let Some(View::Sampler(words)) = view else { return self.default_sampler };
        if let Some(&s) = self.made_samplers.get(words) {
            return s;
        }
        let f = |k: usize| f32::from_bits(words[k]);
        let s = victory_shader::emit::StaticSampler {
            filter: words[0],
            address: [words[1], words[2], words[3]],
            mip_lod_bias: f(4),
            max_anisotropy: words[5],
            comparison: words[6],
            // Border colours are given as floats here; opaque black or white
            // when they are those, else transparent black.
            border: match (f(10), f(7)) {
                (a, c) if a >= 1.0 && c >= 1.0 => 2,
                (a, _) if a >= 1.0 => 1,
                _ => 0,
            },
            min_lod: f(11),
            max_lod: f(12),
        };
        // SAFETY: a plain description.
        match unsafe { self.gpu.device.create_sampler(&crate::vk_heap::sampler_info(&s), None) } {
            Ok(made) => {
                self.made_samplers.insert(*words, made);
                made
            }
            Err(_) => self.default_sampler,
        }
    }

    fn resource(&mut self, view: Option<&View>, memory: &mut TitleMemory, images: &mut dyn Images) -> Encoded {
        let limits = &self.limits();
        match view {
            Some(View::Constant(address, size)) => {
                let size = u64::from(*size).max(16);
                match memory.buffer(*address, size) {
                    Some((buffer, offset, available)) if offset % limits.0 == 0 => {
                        Encoded::Buffer(HeapSlot::UniformBuffer, buffer, offset, size.min(available).min(limits.2))
                    }
                    _ => Encoded::Null,
                }
            }
            Some(View::Shader(resource, desc)) => self.view_of(*resource, desc.as_ref(), false, memory, images),
            Some(View::Unordered(resource, _, desc)) => self.view_of(*resource, desc.as_ref(), true, memory, images),
            Some(v @ View::Placed(_, resource_desc, _)) if resource_desc[0] == 1 => {
                // A buffer in title memory: the view's elements.
                let Some(b) = buffer_view(v) else { return Encoded::Null };
                let (address, size) = (b.start, b.size.max(4));
                match memory.buffer(address, size) {
                    Some((buffer, offset, available)) if offset % limits.1 == 0 => {
                        Encoded::Buffer(HeapSlot::StorageBuffer, buffer, offset, size.max(4).min(available).min(limits.3))
                    }
                    _ => Encoded::Null,
                }
            }
            Some(View::Placed(unordered, resource_desc, d)) => {
                // A texture in title memory: viewed through the resource
                // object standing for it.
                let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                let Some(texture) = crate::resource::placed_texture(address, resource_desc) else {
                    return Encoded::Null;
                };
                let words: Option<&[u32; 10]> = d[..10].try_into().ok();
                self.view_of(texture as usize, words, *unordered, memory, images)
            }
            _ => Encoded::Null,
        }
    }

    /// A shader or unordered view of `resource` with the view description
    /// `desc` (`D3D12_SHADER_RESOURCE_VIEW_DESC` /
    /// `D3D12_UNORDERED_ACCESS_VIEW_DESC` words).
    fn view_of(&mut self, resource: usize, desc: Option<&[u32; 10]>, unordered: bool, memory: &mut TitleMemory, images: &mut dyn Images) -> Encoded {
        let limits = self.limits();
        let Some(r) = crate::resource::describe(resource as crate::object::This) else { return Encoded::Null };
        if r.dimension == 1 {
            let Some(b) = buffer_of(resource, desc, unordered) else { return Encoded::Null };
            let (start, size) = (b.start, b.size.max(4));
            return match memory.buffer(start, size) {
                Some((buffer, offset, available)) if offset % limits.1 == 0 => {
                    Encoded::Buffer(HeapSlot::StorageBuffer, buffer, offset, size.min(available).min(limits.3))
                }
                _ => Encoded::Null,
            };
        }
        let Some(shape) = Shape::of(desc, unordered) else { return Encoded::Null };
        match images.view_of(resource, desc.map_or(0, |d| d[0]), shape, unordered) {
            Some(view) => Encoded::Image(if unordered { HeapSlot::StorageImage } else { HeapSlot::SampledImage }, view),
            None => Encoded::Null,
        }
    }

    /// Uniform and storage offset alignments, uniform and storage ranges.
    fn limits(&self) -> (u64, u64, u64, u64) {
        // SAFETY: a plain query.
        let l = unsafe { self.gpu.instance.get_physical_device_properties(self.gpu.physical_device) }.limits;
        (
            l.min_uniform_buffer_offset_alignment.max(1),
            l.min_storage_buffer_offset_alignment.max(1),
            u64::from(l.max_uniform_buffer_range),
            u64::from(l.max_storage_buffer_range),
        )
    }

    /// Writes `slots`: each slot's own kind in its array, null in the others.
    fn write(&self, slots: &[(u32, Encoded)]) {
        if slots.is_empty() {
            return;
        }
        let null = self.gpu.null_descriptors;
        let mut buffers: Vec<vk::DescriptorBufferInfo> = Vec::new();
        let mut images: Vec<vk::DescriptorImageInfo> = Vec::new();
        let mut texels: Vec<vk::BufferView> = Vec::new();
        // (slot, array, which list, index in it)
        let mut plan: Vec<(u32, HeapSlot, u8, usize)> = Vec::new();
        for &(i, ref e) in slots {
            if let Encoded::Sampler(s) = e {
                images.push(vk::DescriptorImageInfo::default().sampler(*s));
                plan.push((i, HeapSlot::SampledImage, 3, images.len() - 1));
                continue;
            }
            for slot in HeapSlot::ALL {
                match (e, slot) {
                    (Encoded::Buffer(kind, buffer, offset, range), _) if *kind == slot => {
                        buffers.push(vk::DescriptorBufferInfo { buffer: *buffer, offset: *offset, range: *range });
                        plan.push((i, slot, 0, buffers.len() - 1));
                    }
                    (Encoded::Image(kind, view), _) if *kind == slot => {
                        images.push(vk::DescriptorImageInfo::default().image_view(*view).image_layout(vk::ImageLayout::GENERAL));
                        plan.push((i, slot, 1, images.len() - 1));
                    }
                    _ if null => match slot {
                        HeapSlot::StorageBuffer | HeapSlot::UniformBuffer => {
                            buffers.push(vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE });
                            plan.push((i, slot, 0, buffers.len() - 1));
                        }
                        HeapSlot::SampledImage | HeapSlot::StorageImage => {
                            images.push(vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL));
                            plan.push((i, slot, 1, images.len() - 1));
                        }
                        HeapSlot::UniformTexelBuffer | HeapSlot::StorageTexelBuffer => {
                            texels.push(vk::BufferView::null());
                            plan.push((i, slot, 2, texels.len() - 1));
                        }
                    },
                    _ => {}
                }
            }
        }
        let writes: Vec<vk::WriteDescriptorSet<'_>> = plan
            .iter()
            .map(|&(i, slot, list, k)| {
                let w = vk::WriteDescriptorSet::default().dst_array_element(i).descriptor_count(1);
                match list {
                    0 => w
                        .dst_set(self.resources)
                        .dst_binding(slot as u32)
                        .descriptor_type(crate::vk_heap::descriptor_type(slot))
                        .buffer_info(std::slice::from_ref(&buffers[k])),
                    1 => w
                        .dst_set(self.resources)
                        .dst_binding(slot as u32)
                        .descriptor_type(crate::vk_heap::descriptor_type(slot))
                        .image_info(std::slice::from_ref(&images[k])),
                    2 => w
                        .dst_set(self.resources)
                        .dst_binding(slot as u32)
                        .descriptor_type(crate::vk_heap::descriptor_type(slot))
                        .texel_buffer_view(std::slice::from_ref(&texels[k])),
                    _ => w
                        .dst_set(self.samplers)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(&images[k])),
                }
            })
            .collect();
        // SAFETY: the sets are update-after-bind; what they name is alive.
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
    }
}

impl Drop for Bindings {
    fn drop(&mut self) {
        // SAFETY: the owner waited for the card.
        unsafe {
            self.gpu.device.destroy_descriptor_pool(self.pool, None);
            self.gpu.device.destroy_sampler(self.default_sampler, None);
            for &s in self.made_samplers.values() {
                self.gpu.device.destroy_sampler(s, None);
            }
        }
    }
}

/// What a texture view sees of its texture, from its description: the
/// view's dimension, mips and array slices (the shader declares the same
/// dimension; a view of another one is undefined on the card).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    /// `None`: as the image is (a view without a description).
    pub(crate) dim: Option<Dim>,
    pub(crate) mip: u32,
    /// `u32::MAX`: all from `mip`.
    pub(crate) mips: u32,
    pub(crate) layer: u32,
    /// `u32::MAX`: all from `layer`.
    pub(crate) layers: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Dim {
    D1,
    D1Array,
    D2,
    D2Array,
    D2Ms,
    D2MsArray,
    D3,
    Cube,
    CubeArray,
}

impl Shape {
    /// From a shader view's (`D3D12_SHADER_RESOURCE_VIEW_DESC`, union at
    /// word 4) or an unordered view's (`D3D12_UNORDERED_ACCESS_VIEW_DESC`,
    /// union at word 2) description; `None` for dimensions that are not
    /// textures.
    pub(crate) fn of(desc: Option<&[u32; 10]>, unordered: bool) -> Option<Shape> {
        let Some(d) = desc else {
            return Some(Shape { dim: None, mip: 0, mips: u32::MAX, layer: 0, layers: u32::MAX });
        };
        let shape = |dim, mip, mips, layer, layers| Some(Shape { dim: Some(dim), mip, mips, layer, layers });
        if unordered {
            match d[1] {
                2 => shape(Dim::D1, d[2], 1, 0, 1),
                3 => shape(Dim::D1Array, d[2], 1, d[3], d[4]),
                4 => shape(Dim::D2, d[2], 1, 0, 1),
                5 => shape(Dim::D2Array, d[2], 1, d[3], d[4]),
                6 => shape(Dim::D2Ms, 0, 1, 0, 1),
                7 => shape(Dim::D2MsArray, 0, 1, d[2], d[3]),
                8 => shape(Dim::D3, d[2], 1, 0, 1),
                _ => None,
            }
        } else {
            match d[1] {
                2 => shape(Dim::D1, d[4], d[5], 0, 1),
                3 => shape(Dim::D1Array, d[4], d[5], d[6], d[7]),
                4 => shape(Dim::D2, d[4], d[5], 0, 1),
                5 => shape(Dim::D2Array, d[4], d[5], d[6], d[7]),
                6 => shape(Dim::D2Ms, 0, 1, 0, 1),
                7 => shape(Dim::D2MsArray, 0, 1, d[4], d[5]),
                8 => shape(Dim::D3, d[4], d[5], 0, 1),
                9 => shape(Dim::Cube, d[4], d[5], 0, 6),
                10 => shape(Dim::CubeArray, d[4], d[5], d[6], d[7].saturating_mul(6)),
                _ => None,
            }
        }
    }
}

/// A buffer view as the console reads it.
pub(crate) struct BufferView {
    /// Title address of its first element.
    pub(crate) start: u64,
    /// Bytes it covers.
    pub(crate) size: u64,
    /// The structure stride (0: none).
    stride: u32,
    raw: bool,
    format: u32,
}

impl BufferView {
    /// Its `victory_shader::emit::SLOT_STRIDES` word: bytes per element and,
    /// for typed views, whether the format is an integer one.
    fn stride_word(&self) -> u32 {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
        let bytes = if self.stride > 0 {
            self.stride
        } else if self.raw {
            1
        } else {
            crate::resource::element(self.format).map_or(0, |(bytes, _)| bytes as u32)
        };
        let kind = if self.stride == 0 && !self.raw {
            match self.format {
                3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
                4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
                _ => 0,
            }
        } else {
            0
        };
        (bytes & VIEW_STRIDE_BITS) | kind
    }
}

/// The buffer view of `resource` that `desc` describes (shader view words
/// 4-8, unordered view words 2-8: first element, count, stride, flags);
/// `None` if `resource` is not a buffer.
fn buffer_of(resource: usize, desc: Option<&[u32; 10]>, unordered: bool) -> Option<BufferView> {
    let r = crate::resource::describe(resource as crate::object::This)?;
    if r.dimension != 1 {
        return None;
    }
    let (data, len) = crate::resource::buffer_bytes(resource as crate::object::This)?;
    Some(elements(data as u64, len, desc, unordered))
}

/// The view `desc` describes of the buffer of `len` bytes at `data`.
fn elements(data: u64, len: u64, desc: Option<&[u32; 10]>, unordered: bool) -> BufferView {
    let (first, count, stride, flags) = match (desc, unordered) {
        (Some(d), false) => (u64::from(d[4]) | u64::from(d[5]) << 32, d[6], d[7], d[8]),
        (Some(d), true) => (u64::from(d[2]) | u64::from(d[3]) << 32, d[4], d[5], d[8]),
        (None, _) => (0, (len / 4) as u32, 4, 1),
    };
    let format = desc.map_or(0, |d| d[0]);
    let raw = stride == 0 && flags & 1 != 0;
    let element = if stride > 0 {
        u64::from(stride)
    } else if raw {
        4
    } else {
        crate::resource::element(format).map_or(4, |(bytes, _)| bytes)
    };
    BufferView { start: data + first * element, size: u64::from(count) * element, stride, raw, format }
}

/// The texture a view names: its resource object, or the one standing for
/// a texture in placed memory.
fn resource_of(view: &View) -> Option<usize> {
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => Some(*r),
        View::Placed(_, resource, d) if resource[0] != 1 => crate::resource::placed_texture(
            u64::from(d[10]) | u64::from(d[11]) << 32,
            resource,
        )
        .map(|t| t as usize),
        _ => None,
    }
}

/// `view` as a buffer view, if it is one.
pub(crate) fn buffer_view(view: &View) -> Option<BufferView> {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(r, Some(d)) if d[1] == BUFFER => buffer_of(*r, Some(d), false),
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER => buffer_of(*r, Some(d), true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            // A buffer in title memory: its address and width (resource
            // description words 4-5), the view's elements.
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let words: &[u32; 10] = d[..10].try_into().ok()?;
            Some(elements(address, width, Some(words), *unordered))
        }
        _ => None,
    }
}

/// The title address a view names, for shaders that take a descriptor's
/// address as a pointer: a buffer view's first element, an acceleration
/// structure's address.
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = 11;
    match view {
        View::Shader(_, Some(d)) if d[1] == STRUCTURE => Some(u64::from(d[4]) | u64::from(d[5]) << 32),
        _ => buffer_view(view).map(|b| b.start),
    }
}

/// One slot's descriptor.
enum Encoded {
    Null,
    Buffer(HeapSlot, vk::Buffer, u64, u64),
    Image(HeapSlot, vk::ImageView),
    Sampler(vk::Sampler),
}

#[cfg(test)]
mod tests {
    use super::elements;
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};

    /// A buffer view's first element, size and strides-table word: a
    /// structured view, a raw one and typed views of float and signed
    /// integer formats.
    #[test]
    fn buffer_views_give_their_range_and_stride_word() {
        // Shader view words: format, dimension, mapping, -, first (2), count, stride, flags.
        let structured = [0, 1, 0, 0, 3, 0, 10, 48, 0, 0];
        let v = elements(0x1000, 4096, Some(&structured), false);
        assert_eq!((v.start, v.size, v.stride_word()), (0x1000 + 3 * 48, 480, 48));
        let raw = [0, 1, 0, 0, 2, 0, 16, 0, 1, 0];
        let v = elements(0x1000, 4096, Some(&raw), false);
        assert_eq!((v.start, v.size, v.stride_word()), (0x1008, 64, 1));
        // R32G32B32A32_FLOAT (2) and R32_SINT (43), unordered (first at words 2-3).
        let float = [2, 1, 1, 0, 8, 0, 0, 0, 0, 0];
        let v = elements(0, 4096, Some(&float), true);
        assert_eq!((v.start, v.size, v.stride_word()), (16, 128, 16));
        let sint = [43, 1, 0, 0, 4, 0, 0, 0, 0, 0];
        assert_eq!(elements(0, 4096, Some(&sint), true).stride_word(), 4 | VIEW_INTEGER | VIEW_SIGNED);
    }
}
