//! The title's submissions on the host GPU: each `ExecuteCommandLists`
//! becomes one Vulkan command buffer, recorded from what the lists recorded
//! (`crate::record`), submitted and waited for.
//!
//! Title textures are Vulkan images, made at their first use and kept for
//! as long as the title's resource object lives at that address. Every
//! image stays in the `GENERAL` layout, so the title's state transitions
//! become plain memory barriers.
//!
//! What runs so far: render target and depth clears, texture to texture
//! copies, barriers, and compute dispatches (their root arguments: user
//! data as push constants, root views over imported title memory
//! (`vk_import`), the heaps as the Vulkan heap sets (`vk_bind`), the
//! immediate samplers); the presented texture is shown in the window
//! ([`presented`]). Draws are recorded but not run yet.
//! `VICTORY_VK_DISPATCH=0` leaves dispatches out.
//!
//! shortcuts: every submission waits for the card; images are never
//! freed (a resource released and another made at the same address with
//! a different description gets a new image, the old one stays).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::object::This;
use crate::record::Cmd;
use crate::vk_bind::{Bindings, Images};
use crate::vk_gpu::Gpu;
use crate::vk_import::TitleMemory;
use crate::vk_memory::{Allocator, Location, VkImage};
use crate::vk_resource::{self, Desc};
use victory_shader::emit::{SLOT_STRIDES, SLOT_TABLE_STRIDES, USER_VIEW_BIAS};

/// A title texture on the card.
pub(crate) struct Image {
    image: VkImage,
    desc: Desc,
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent3D,
    mips: u32,
    layers: u32,
    aspect: vk::ImageAspectFlags,
    /// Moved to `GENERAL` (by a submission that ran).
    ready: bool,
    /// For a texture the title writes in its memory: the hash of the
    /// memory last uploaded, and the submission it was last looked at.
    content: Option<[u8; 32]>,
    looked: u64,
    /// What wrote it: clears, draws (as a target), copies and uploads.
    writes: [u64; 3],
    /// The last draw that rendered to it, for the log.
    last_draw: String,
    /// What the last draw's descriptor tables point at (the first slot of
    /// each): view heap slot, the view there, and the texture's resource.
    last_sources: Vec<(u32, String, Option<usize>)>,
    /// Found changed when last looked at: looked at again every submission
    /// (video frames, written by the CPU each frame) until it has stayed the
    /// same for [`COOL`] looks; the looks it has stayed the same.
    hot: Option<u32>,
}

impl Image {
    pub(crate) fn handle(&self) -> vk::Image {
        self.image.image
    }
}

struct Exec {
    gpu: &'static Gpu,
    allocator: Arc<Allocator>,
    /// By the title's resource object address.
    images: HashMap<usize, Image>,
    /// Images that could not be made, by address, with why (said once).
    refused: HashMap<usize, (Desc, String)>,
    /// Images replaced (another resource at their object's address) and
    /// their views, destroyed once the submission being recorded is done:
    /// commands recorded before still use them.
    graveyard: Vec<Image>,
    dead_views: Vec<vk::ImageView>,
    /// Texture uploads recorded since the last submission, and their
    /// staging buffers: submitted ahead of the next submission's commands,
    /// in the same batch, instead of one wait each.
    uploads: Option<(crate::vk_gpu::VkCommandContext, Vec<crate::vk_memory::VkBuffer>)>,
    /// Textures that found the card's memory full: their heap slots are
    /// encoded again once [`Exec::evict`] has made room.
    starved: Vec<usize>,
    /// Images freed by [`Exec::evict`] since the start.
    evicted: u64,
    /// Resources whose image was replaced: the heap slots that name them
    /// are encoded again (their descriptors named the old image's views).
    stale: Vec<usize>,
    stats: Stats,
    /// Image views made for descriptors: by image, format, mips.
    views: HashMap<(usize, vk::Format, u32, u32, Option<crate::vk_bind::Shape>), vk::ImageView>,
    /// Title memory imported into Vulkan.
    memory: Option<TitleMemory>,
    /// The title's heaps as the Vulkan heap sets.
    bindings: Option<Bindings>,
    /// Descriptor sets of one submission (root views, the immediate
    /// samplers); reset after each.
    pool: vk::DescriptorPool,
    /// The compute pipelines (shader hashes) the submission being made
    /// dispatched, for the error if it fails.
    ran: Vec<String>,
    /// The submission's last dispatches: hash, groups, the root addresses
    /// bound (by root slot), for the error if it fails.
    last: Vec<String>,
    /// `VK_EXT_mesh_shader`'s commands, with the extension.
    mesh: Option<ash::ext::mesh_shader::Device>,
    /// What ran and what was skipped since the last [`work_report`].
    tally: Tally,
    /// Images draws rendered to since the last [`targets_report`], with the
    /// draws.
    drawn_since: HashMap<usize, u64>,
    /// Zeros, for vertex inputs no vertex buffer feeds (stride 0).
    zeros: Option<crate::vk_memory::VkBuffer>,
    /// Indirect mesh dispatches' group counts (x from title memory, y and
    /// z 1), and the slots this submission used.
    indirect: Option<crate::vk_memory::VkBuffer>,
    indirect_used: u64,
}

/// Why a draw or dispatch did not run.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Skip {
    /// `VICTORY_VK_DRAW=0` / `VICTORY_VK_DISPATCH=0`.
    Disabled,
    /// No pipeline was set on the list.
    NoPipelineSet,
    /// The pipeline's shaders are still being converted (the worker).
    NotMadeYet,
    /// Its shaders did not translate or convert: why.
    NotConverted(String),
    /// In the quarantine (lost the device in an earlier run).
    Quarantined,
    /// A mesh pipeline drawn, or a vertex one mesh-dispatched.
    StageMismatch,
    /// Its tables need a view heap and none is bound.
    NoViewHeap,
    /// No title memory import or heap sets.
    NoHeapSets,
    /// No render target or depth target could be attached.
    NoTargets,
    /// Vulkan refused the pipeline for these target formats.
    PipelineRefused,
    /// The submission's descriptor pool is full.
    PoolFull,
    /// The indirect arguments (or count) are not in imported title memory.
    IndirectArguments,
    /// The index buffer is not in title memory, or misaligned.
    IndexBuffer,
    /// A vertex buffer is not in title memory (and null buffers are off).
    VertexBuffer,
    /// An indirect dispatch with a count in memory.
    CountedDispatch,
}

impl std::fmt::Display for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Skip::NotConverted(why) => write!(f, "not converted: {why}"),
            other => write!(f, "{other:?}"),
        }
    }
}

/// What ran and what was skipped, for the work report.
#[derive(Default)]
struct Tally {
    run: std::collections::BTreeMap<&'static str, u64>,
    skipped: std::collections::BTreeMap<String, u64>,
    /// A few skipped draws and dispatches, each reason once.
    samples: Vec<String>,
    /// Draws run, by their targets' formats and sizes and depth target.
    targets: HashMap<String, u64>,
}

/// The graphics state a list set, as draws use it.
#[derive(Default)]
struct DrawState {
    rtvs: Vec<u64>,
    dsv: u64,
    viewports: Vec<[f32; 6]>,
    scissors: Vec<[i32; 4]>,
    /// `D3D_PRIMITIVE_TOPOLOGY`.
    topology: u32,
    /// Address, bytes, `DXGI_FORMAT`.
    index: (u64, u32, u32),
    blend: Option<[f32; 4]>,
    /// The vertex buffers by slot: address, bytes, stride.
    vertex_buffers: HashMap<u32, (u64, u32, u32)>,
    stencil: u32,
    bounds: Option<(f32, f32)>,
}

/// What a draw draws.
#[derive(Clone, Copy, Debug)]
enum Call {
    Draw {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    Indexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    Mesh {
        x: u32,
        y: u32,
        z: u32,
    },
    /// Groups: the dword at this title address.
    MeshIndirect {
        address: u64,
    },
    /// `ExecuteIndirect`: records of a draw (`kind` 0), indexed draw (1) or
    /// mesh dispatch (10) in title memory, and the count's address.
    Indirect {
        kind: u32,
        address: u64,
        stride: u32,
        max: u32,
        count: Option<u64>,
    },
}

/// The render scope open in a command buffer: its targets.
type Open = (Vec<u64>, u64);

/// A root argument, as the list set it.
#[derive(Clone, Debug, Default)]
struct Root {
    constants: Vec<u32>,
    table: u64,
    address: u64,
}

#[derive(Default)]
struct Stats {
    submissions: u64,
    /// Dispatches run on the card.
    dispatched: u64,
    /// Draws and mesh dispatches run on the card.
    drawn: u64,
    /// Textures brought up from title memory, and their bytes.
    uploads: u64,
    uploaded_bytes: u64,
    /// Looks at texture memory none of which could be read.
    unreadable: u64,
    clears: u64,
    copies: u64,
    /// Recorded but not run: draws, dispatches.
    not_run: u64,
    colors: Vec<[f32; 4]>,
}

fn exec() -> Option<&'static Mutex<Exec>> {
    static EXEC: OnceLock<Option<Mutex<Exec>>> = OnceLock::new();
    EXEC.get_or_init(|| {
        if std::env::var_os("VICTORY_VK_EXECUTE").is_some_and(|v| v == "0") {
            return None;
        }
        Some(Mutex::new(Exec::new(&crate::vk::host()?.gpu)))
    })
    .as_ref()
}

/// The Vulkan description of a title resource; `None` for buffers.
fn texture_desc(resource: This) -> Option<Desc> {
    let d = crate::resource::describe(resource)?;
    if d.dimension == 1 {
        return None;
    }
    let depth = d.flags & vk_resource::FLAG_DEPTH_STENCIL != 0;
    // Typeless depth families are depth formats when the resource is one.
    let format = match (d.format, depth) {
        (39, true) => 40,
        (53, true) => 55,
        (f, _) => f,
    };
    Some(Desc {
        dimension: d.dimension,
        width: d.width,
        height: d.height,
        depth_or_array: d.depth_or_array_size,
        mips: d.mip_levels,
        format,
        samples: d.sample_count,
        flags: d.flags,
    })
}

impl Exec {
    fn new(gpu: &'static Gpu) -> Exec {
        let memory = TitleMemory::new(gpu);
        let allocator = Allocator::new(gpu);
        let bindings =
            crate::vk_heap::layouts(gpu).and_then(|l| Bindings::new(gpu, l, &allocator).ok());
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1 << 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1 << 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1 << 14,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1 << 15)
            .pool_sizes(&sizes);
        // SAFETY: plain creation.
        let pool = unsafe { gpu.device.create_descriptor_pool(&info, None) }.unwrap_or_default();
        Exec {
            gpu,
            allocator,
            images: HashMap::new(),
            refused: HashMap::new(),
            graveyard: Vec::new(),
            dead_views: Vec::new(),
            uploads: None,
            starved: Vec::new(),
            evicted: 0,
            stale: Vec::new(),
            stats: Stats::default(),
            views: HashMap::new(),
            memory,
            bindings,
            pool,
            ran: Vec::new(),
            last: Vec::new(),
            mesh: gpu
                .mesh_shaders
                .then(|| ash::ext::mesh_shader::Device::new(&gpu.instance, &gpu.device)),
            indirect: None,
            indirect_used: 0,
            zeros: None,
            drawn_since: HashMap::new(),
            tally: Tally::default(),
        }
    }

    /// Brings the image of the texture `resource` up to date with the
    /// texture's title memory, if the title writes it there (no render
    /// target or depth flag: what the card renders is not in title memory;
    /// unordered-access textures upload too, as video planes the CPU fills
    /// have that flag, and the card's own writes to them leave their title
    /// memory, and so its hash, as it was) and it changed since the last
    /// upload: the memory
    /// (console tiled layout) is detiled, every mip of every slice, into a
    /// staging buffer and copied into the image, in a submission of its own
    /// that runs before the one being recorded.
    fn upload(&mut self, resource: usize) {
        static OFF: OnceLock<bool> = OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("VICTORY_VK_UPLOAD").is_some_and(|v| v == "0")) {
            return;
        }
        let gpu = self.gpu;
        let submissions = self.stats.submissions;
        let Some(image) = self.images.get_mut(&resource) else {
            return;
        };
        let written = vk_resource::FLAG_RENDER_TARGET | vk_resource::FLAG_DEPTH_STENCIL;
        if image.desc.flags & written != 0 || image.aspect != vk::ImageAspectFlags::COLOR {
            return;
        }
        image.looked = submissions;
        let Some((data, desc)) = crate::resource::texture_memory(resource as This) else {
            return;
        };
        let Some(layout) = crate::resource::texture_layout(&desc) else {
            return;
        };
        let plane = &layout.planes[0].layout;
        if plane.desc.element_bytes != texel_bytes(image.format) || plane.desc.samples != 1 {
            return;
        }
        // A streamed texture may hold its smaller mips only: they lie at the
        // start of its memory, and what lies past them may not be mapped
        // (or be another texture's). The most detailed mip whose memory
        // reads is where the upload begins.
        let mips = image.mips.min(plane.mips.len() as u32);
        let mut tiled = vec![0u8; plane.size as usize];
        let mut first = 0;
        loop {
            if first >= mips {
                self.stats.unreadable += 1;
                return;
            }
            let n = plane.bytes_from(first) as usize;
            if crate::memory::read_into(data, &mut tiled[..n]) {
                break;
            }
            first += 1;
        }
        let read = plane.bytes_from(first) as usize;
        let mut hasher = blake3::Hasher::new();
        hasher.update(&first.to_le_bytes());
        hasher.update(&tiled[..read]);
        let hash = *hasher.finalize().as_bytes();
        if image.content == Some(hash) {
            // Unchanged: a hot image cools after a while.
            if let Some(quiet) = image.hot.as_mut() {
                *quiet += 1;
                if *quiet >= COOL {
                    image.hot = None;
                }
            }
            return;
        }
        // Changed after its first upload: hot from now on. A first upload
        // is hot for a few looks: memory the title fills just after the
        // first draw names it (a video frame written while its texture is
        // already bound) was read as zeros and waited a whole RELOOK
        // (green video frames).
        if image.content.is_some() {
            image.hot = Some(0);
        } else {
            image.hot = Some(COOL.saturating_sub(FRESH_LOOKS));
        }
        // Linear rows of every subresource, one after another.
        let three_d = plane.desc.dimension == victory_formats::texture::Dimension::Tex3d;
        let slices = if three_d { 1 } else { image.layers };
        let bytes = u64::from(plane.desc.element_bytes);
        let block = plane.desc.block;
        let mut linear = Vec::new();
        let mut regions = Vec::new();
        for slice in 0..slices {
            for mip in first..mips {
                let m = &plane.mips[mip as usize];
                let row = u64::from(m.width) * bytes;
                let size = row * u64::from(m.height) * u64::from(m.depth.max(1));
                let at = linear.len();
                linear.resize(at + size as usize, 0);
                if plane
                    .detile(
                        &tiled,
                        mip,
                        slice,
                        &mut linear[at..],
                        row as usize,
                        (row * u64::from(m.height)) as usize,
                    )
                    .is_err()
                {
                    return;
                }
                let texels = |whole: u32| (whole >> mip).max(1);
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(at as u64)
                        .buffer_row_length(m.width * block)
                        .buffer_image_height(m.height * block)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(mip)
                                .base_array_layer(slice)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: texels(image.extent.width),
                            height: texels(image.extent.height),
                            depth: texels(image.extent.depth),
                        }),
                );
            }
        }
        let Ok(staging) = self.allocator.create_buffer(
            linear.len().max(4) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Location::Upload,
        ) else {
            return;
        };
        if staging.write(0, &linear).is_err() {
            return;
        }
        if self.uploads.is_none() {
            let Ok(c) = gpu.create_command_context() else {
                return;
            };
            self.uploads = Some((c, Vec::new()));
        }
        let Some((c, staged)) = self.uploads.as_mut() else {
            return;
        };
        Exec::prepare(&gpu.device, c.buffer, image);
        // SAFETY: recording; the image is in GENERAL, the regions inside it and the staging buffer.
        unsafe {
            gpu.device.cmd_copy_buffer_to_image(
                c.buffer,
                staging.buffer,
                image.handle(),
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        staged.push(staging);
        image.content = Some(hash);
        image.writes[2] += 1;
        self.stats.uploads += 1;
        self.stats.uploaded_bytes += linear.len() as u64;
    }

    /// The uploads recorded since the last submission, ended (with a
    /// barrier making the copies visible to all that follows), and their
    /// staging buffers, kept until the submission is done.
    fn take_uploads(&mut self) -> Option<(crate::vk_gpu::VkCommandContext, Vec<crate::vk_memory::VkBuffer>)> {
        let (mut c, staged) = self.uploads.take()?;
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: recording since creation.
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(c.buffer, &vk::DependencyInfo::default().memory_barriers(&barrier));
            c.end().ok()?;
        }
        Some((c, staged))
    }

    /// Resolves subresource `src_sub` of the multisampled `src` into
    /// `dst_sub` of `dst` (colour images; depth is not resolved).
    fn resolve(
        &mut self,
        buffer: vk::CommandBuffer,
        dst: usize,
        dst_sub: u32,
        src: usize,
        src_sub: u32,
    ) -> bool {
        let device = &self.gpu.device;
        for r in [src, dst] {
            match self.image(r as This) {
                Some(image) => Self::prepare(device, buffer, image),
                None => return false,
            }
        }
        let (Some(s), Some(d)) = (self.images.get(&src), self.images.get(&dst)) else {
            return false;
        };
        if s.aspect != vk::ImageAspectFlags::COLOR
            || d.aspect != vk::ImageAspectFlags::COLOR
            || s.desc.samples <= 1
            || d.desc.samples > 1
        {
            return false;
        }
        let (d_mip, d_layer) = (dst_sub % d.mips, (dst_sub / d.mips) % d.layers);
        let s_layer = (src_sub / s.mips) % s.layers;
        let extent = vk::Extent3D {
            width: s.extent.width.min((d.extent.width >> d_mip).max(1)),
            height: s.extent.height.min((d.extent.height >> d_mip).max(1)),
            depth: 1,
        };
        let layers = |mip, layer| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        };
        let region = vk::ImageResolve::default()
            .src_subresource(layers(0, s_layer))
            .dst_subresource(layers(d_mip, d_layer))
            .extent(extent);
        // SAFETY: recording; both images are in GENERAL.
        unsafe {
            device.cmd_resolve_image(
                buffer,
                s.handle(),
                vk::ImageLayout::GENERAL,
                d.handle(),
                vk::ImageLayout::GENERAL,
                &[region],
            )
        };
        self.stats.copies += 1;
        true
    }

    /// Copies `len` bytes of title memory from `src` to `dst` on the card
    /// (both imported); `false` if either is not, or the ranges overlap in
    /// one import.
    fn copy_memory(&mut self, buffer: vk::CommandBuffer, dst: u64, src: u64, len: u64) -> bool {
        let Some(memory) = self.memory.as_mut() else {
            return false;
        };
        if len == 0 {
            return false;
        }
        let (Some((s, s_off, s_len)), Some((d, d_off, d_len))) =
            (memory.buffer(src, len), memory.buffer(dst, len))
        else {
            return false;
        };
        if s_len < len || d_len < len || (s == d && s_off < d_off + len && d_off < s_off + len) {
            return false;
        }
        let region = vk::BufferCopy {
            src_offset: s_off,
            dst_offset: d_off,
            size: len,
        };
        // SAFETY: recording; both ranges lie in live imports.
        unsafe { self.gpu.device.cmd_copy_buffer(buffer, s, d, &[region]) };
        self.stats.copies += 1;
        true
    }

    /// A copy between subresource `sub` of `texture` and the buffer
    /// footprint at `address` (format, width, height, depth, row pitch):
    /// into the texture at `at` from the footprint (box `area` of it), or
    /// out of it (box `area` of the texture) into the footprint at `at`.
    #[allow(clippy::too_many_arguments)]
    fn copy_footprint(
        &mut self,
        buffer: vk::CommandBuffer,
        to_texture: bool,
        texture: usize,
        sub: u32,
        address: u64,
        footprint: [u32; 5],
        at: [u32; 3],
        area: Option<[u32; 6]>,
    ) -> bool {
        let [format, width, height, depth, pitch] = footprint;
        let Some((bytes, block)) = crate::resource::element(format) else {
            return false;
        };
        let block = block.max(1) as u32;
        let Some(image) = self.image(texture as This) else {
            return false;
        };
        // One aspect: the depth of a depth-stencil image.
        let aspect = if image.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            image.aspect
        };
        if u64::from(texel_bytes(image.format)) != bytes && aspect == vk::ImageAspectFlags::COLOR {
            return false;
        }
        let (mip, layer) = (sub % image.mips, (sub / image.mips) % image.layers);
        let mip_size = vk::Extent3D {
            width: (image.extent.width >> mip).max(1),
            height: (image.extent.height >> mip).max(1),
            depth: (image.extent.depth >> mip).max(1),
        };
        let rows = height.div_ceil(block);
        let size = u64::from(pitch) * u64::from(rows) * u64::from(depth.max(1));
        // Where in the footprint, and the box: the footprint's (into the
        // texture) or the texture's (out of it).
        let (corner, mut extent, image_at) = match (to_texture, area) {
            (true, Some([l, t, f, r, b, k])) => (
                [l, t, f],
                [
                    r.saturating_sub(l),
                    b.saturating_sub(t),
                    k.saturating_sub(f),
                ],
                at,
            ),
            (true, None) => ([0; 3], [width, height, depth.max(1)], at),
            (false, Some([l, t, f, r, b, k])) => (
                at,
                [
                    r.saturating_sub(l),
                    b.saturating_sub(t),
                    k.saturating_sub(f),
                ],
                [l, t, f],
            ),
            (false, None) => (
                at,
                [mip_size.width, mip_size.height, mip_size.depth],
                [0; 3],
            ),
        };
        extent[0] = extent[0].min(mip_size.width.saturating_sub(image_at[0]));
        extent[1] = extent[1].min(mip_size.height.saturating_sub(image_at[1]));
        extent[2] = extent[2].min(mip_size.depth.saturating_sub(image_at[2]));
        if extent.contains(&0) {
            return false;
        }
        let start = u64::from(corner[2]) * u64::from(pitch) * u64::from(rows)
            + u64::from(corner[1] / block) * u64::from(pitch)
            + u64::from(corner[0] / block) * bytes;
        let Some(memory) = self.memory.as_mut() else {
            return false;
        };
        let Some((b, offset, available)) = memory.buffer(address, size) else {
            return false;
        };
        let offset = offset + start;
        if available < size || offset % bytes.max(4) != 0 || !u64::from(pitch).is_multiple_of(bytes)
        {
            return false;
        }
        let image = self.images.get_mut(&texture).expect("made above");
        Self::prepare(&self.gpu.device, buffer, image);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .buffer_row_length((u64::from(pitch) / bytes) as u32 * block)
            .buffer_image_height(rows * block)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: image_at[0] as i32,
                y: image_at[1] as i32,
                z: image_at[2] as i32,
            })
            .image_extent(vk::Extent3D {
                width: extent[0],
                height: extent[1],
                depth: extent[2],
            });
        // SAFETY: recording; the image is in GENERAL, the region inside it and the import.
        unsafe {
            if to_texture {
                self.gpu.device.cmd_copy_buffer_to_image(
                    buffer,
                    b,
                    image.handle(),
                    vk::ImageLayout::GENERAL,
                    &[region],
                );
            } else {
                self.gpu.device.cmd_copy_image_to_buffer(
                    buffer,
                    image.handle(),
                    vk::ImageLayout::GENERAL,
                    b,
                    &[region],
                );
            }
        }
        self.stats.copies += 1;
        true
    }

    /// A slot of the indirect buffer holding the group count at the title
    /// address `address` as x, and 1 as y and z: the copy and the barrier
    /// that makes it the indirect command's are recorded (outside a render
    /// scope); `None` if the address is not imported or the slots of this
    /// submission are used up.
    fn indirect_slot(
        &mut self,
        buffer: vk::CommandBuffer,
        address: u64,
    ) -> Option<(vk::Buffer, u64)> {
        const SLOTS: u64 = 4096;
        if self.indirect.is_none() {
            self.indirect = self
                .allocator
                .create_buffer(
                    SLOTS * 16,
                    vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                    Location::DeviceLocal,
                )
                .ok();
        }
        let scratch = self.indirect.as_ref()?.buffer;
        if self.indirect_used >= SLOTS || !address.is_multiple_of(4) {
            return None;
        }
        let (src, src_offset, _) = self.memory.as_mut()?.buffer(address, 4)?;
        let at = self.indirect_used * 16;
        self.indirect_used += 1;
        let device = &self.gpu.device;
        let ones = [0u8, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
        // SAFETY: recording outside a render scope; inside both buffers.
        unsafe {
            device.cmd_update_buffer(buffer, scratch, at, &ones);
            let earlier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )];
            device.cmd_pipeline_barrier2(
                buffer,
                &vk::DependencyInfo::default().memory_barriers(&earlier),
            );
            device.cmd_copy_buffer(
                buffer,
                src,
                scratch,
                &[vk::BufferCopy {
                    src_offset,
                    dst_offset: at,
                    size: 4,
                }],
            );
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
            device.cmd_pipeline_barrier2(
                buffer,
                &vk::DependencyInfo::default().memory_barriers(&after),
            );
        }
        Some((scratch, at))
    }

    /// Counts a copy into the image of `resource`.
    fn wrote(&mut self, resource: usize) {
        if let Some(i) = self.images.get_mut(&resource) {
            i.writes[2] += 1;
        }
    }

    /// Counts a draw's outcome for the work report ([`work_report`]): run,
    /// by kind, or skipped, by reason, with a few skipped draws described;
    /// `true` if it ran.
    fn note_draw(
        &mut self,
        call: Call,
        pipeline: usize,
        st: &DrawState,
        result: Result<(), Skip>,
    ) -> bool {
        let kind = match call {
            Call::Draw { .. } => "draw",
            Call::Indexed { .. } => "indexed draw",
            Call::Mesh { .. } => "mesh dispatch",
            Call::MeshIndirect { .. } => "mesh dispatch, count in memory",
            Call::Indirect { kind: 0, .. } => "indirect draw",
            Call::Indirect { kind: 1, .. } => "indirect indexed draw",
            Call::Indirect { .. } => "indirect mesh dispatch",
        };
        // The targets' formats and sizes, and the depth target's.
        let image = |h: u64| {
            crate::descriptor::target_view(h)
                .and_then(|t| self.images.get(&(t.resource as usize)))
                .map(|i| format!("{:?} {}x{}", i.format, i.extent.width, i.extent.height))
        };
        let targets: Vec<String> = st
            .rtvs
            .iter()
            .map(|&h| image(h).unwrap_or_else(|| "none".into()))
            .collect();
        let depth = (st.dsv != 0).then(|| image(st.dsv).unwrap_or_else(|| "no image".into()));
        let t = &mut self.tally;
        match result {
            Ok(()) => {
                *t.run.entry(kind).or_default() += 1;
                *t.targets
                    .entry(format!("{targets:?} depth {depth:?}"))
                    .or_default() += 1;
                true
            }
            Err(why) => {
                let reason = why.to_string();
                *t.skipped.entry(format!("{kind}: {reason}")).or_default() += 1;
                if t.samples.len() < 6 && !t.samples.iter().any(|s| s.contains(&reason)) {
                    let stages = crate::vk_title::graphics(pipeline)
                        .map(|g| {
                            format!(
                                "{} {:?}",
                                g.hash,
                                g.stages.iter().map(|s| s.host.stage).collect::<Vec<_>>()
                            )
                        })
                        .unwrap_or_else(|| format!("pipeline {pipeline:#x}"));
                    t.samples.push(format!("{kind} skipped ({reason}): {stages}, targets {targets:?}, depth {depth:?}, viewports {:?}", st.viewports));
                }
                false
            }
        }
    }

    /// As [`Exec::note_draw`], for a dispatch.
    fn note_dispatch(
        &mut self,
        kind: &'static str,
        pipeline: usize,
        result: Result<(), Skip>,
    ) -> bool {
        let t = &mut self.tally;
        match result {
            Ok(()) => {
                *t.run.entry(kind).or_default() += 1;
                true
            }
            Err(why) => {
                let reason = why.to_string();
                *t.skipped.entry(format!("{kind}: {reason}")).or_default() += 1;
                if t.samples.len() < 6 && !t.samples.iter().any(|s| s.contains(&reason)) {
                    let hash = crate::vk_title::compute(pipeline)
                        .map_or_else(|| format!("pipeline {pipeline:#x}"), |c| c.hash.clone());
                    t.samples.push(format!("{kind} skipped ({reason}): {hash}"));
                }
                false
            }
        }
    }

    /// Ends the render scope `open`, if one is.
    fn end_rendering(&self, buffer: vk::CommandBuffer, open: &mut Option<Open>) {
        if open.take().is_some() {
            // SAFETY: recording, inside the scope begun.
            unsafe { self.gpu.device.cmd_end_rendering(buffer) };
        }
    }

    /// The view a draw renders to through the target view `tv`: the view,
    /// its format, and the mip's width and height; `None` if the resource
    /// cannot be one (no image, not made for it, a 3D image).
    fn attachment(
        &mut self,
        buffer: vk::CommandBuffer,
        tv: crate::descriptor::TargetView,
        samples: u32,
    ) -> Option<(vk::ImageView, vk::Format, u32, u32)> {
        let gpu = self.gpu;
        let image = self.image(tv.resource)?;
        let wanted = if tv.depth {
            vk_resource::FLAG_DEPTH_STENCIL
        } else {
            vk_resource::FLAG_RENDER_TARGET
        };
        if image.desc.samples.max(1) != samples {
            return None;
        }
        if image.desc.flags & wanted == 0
            || image.extent.depth > 1
            || tv.depth == (image.aspect == vk::ImageAspectFlags::COLOR)
        {
            return None;
        }
        Self::prepare(&gpu.device, buffer, image);
        image.writes[1] += 1;
        let format = match vk_resource::format(tv.format) {
            Some(f)
                if !tv.depth && tv.format != 0 && texel_bytes(f) == texel_bytes(image.format) =>
            {
                f
            }
            _ => image.format,
        };
        let mip = tv.mip.min(image.mips - 1);
        let layer = tv.layer.min(image.layers - 1);
        let (handle, aspect) = (image.handle(), image.aspect);
        let (width, height) = (
            (image.extent.width >> mip).max(1),
            (image.extent.height >> mip).max(1),
        );
        let key = (
            ash::vk::Handle::as_raw(handle) as usize | 1 << 62,
            format,
            mip,
            layer,
            None,
        );
        if let Some(&v) = self.views.get(&key) {
            return Some((v, format, width, height));
        }
        let info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(mip)
                    .level_count(1)
                    .base_array_layer(layer)
                    .layer_count(1),
            );
        // SAFETY: plain creation over our image.
        let view = unsafe { gpu.device.create_image_view(&info, None) }.ok()?;
        self.views.insert(key, view);
        Some((view, format, width, height))
    }

    /// Records a draw (or mesh dispatch) of the title's graphics `pipeline`
    /// with the root arguments `roots`, the heaps `heaps` and the state
    /// `st`, in a render scope over the targets (`open`, begun or kept);
    /// `false` if it cannot run yet.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        buffer: vk::CommandBuffer,
        pipeline: usize,
        roots: &HashMap<u32, Root>,
        heaps: &[usize],
        st: &DrawState,
        open: &mut Option<Open>,
        call: Call,
    ) -> Result<(), Skip> {
        use victory_shader::RootType;
        static OFF: OnceLock<bool> = OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("VICTORY_VK_DRAW").is_some_and(|v| v == "0")) {
            return Err(Skip::Disabled);
        }
        let Some(g) = crate::vk_title::graphics(pipeline) else {
            return Err(match crate::vk_title::failed(pipeline) {
                Some(why) => Skip::NotConverted(why),
                None if pipeline == 0 => Skip::NoPipelineSet,
                None => Skip::NotMadeYet,
            });
        };
        if skipped(&g.hash) {
            return Err(Skip::Quarantined);
        }
        if g.mesh
            != matches!(
                call,
                Call::Mesh { .. } | Call::MeshIndirect { .. } | Call::Indirect { kind: 10, .. }
            )
        {
            return Err(Skip::StageMismatch);
        }
        let view_heap = heaps
            .iter()
            .filter_map(|&h| crate::descriptor::visible_heap(h))
            .find(|h| !h.samplers);
        if view_heap.is_none()
            && g.stages.iter().any(|s| {
                s.host
                    .user_data
                    .iter()
                    .any(|u| matches!(u.root, RootType::Table))
            })
        {
            return Err(Skip::NoViewHeap);
        }
        let gpu = self.gpu;
        let key = (st.rtvs.clone(), st.dsv);
        // An indirect group count: its dword copied (outside a render scope)
        // to a slot of ours whose y and z are 1.
        let mut indirect = None;
        if let Call::MeshIndirect { address } = call {
            self.end_rendering(buffer, open);
            let Some(at) = self.indirect_slot(buffer, address) else {
                return Err(Skip::IndirectArguments);
            };
            indirect = Some(at);
        }
        if open.as_ref() != Some(&key) {
            self.end_rendering(buffer, open);
        }
        // The targets (made ready outside a render scope), of the
        // pipeline's sample count.
        let samples = g.state.samples.clamp(1, 16).next_power_of_two();
        let mut colors = Vec::new();
        let mut color_views = Vec::new();
        let (mut width, mut height) = (u32::MAX, u32::MAX);
        for &h in &st.rtvs {
            match crate::descriptor::target_view(h)
                .filter(|t| !t.depth)
                .and_then(|t| self.attachment(buffer, t, samples))
            {
                Some((view, format, w, hh)) => {
                    colors.push(format);
                    color_views.push(view);
                    (width, height) = (width.min(w), height.min(hh));
                }
                None => {
                    colors.push(vk::Format::UNDEFINED);
                    color_views.push(vk::ImageView::null());
                }
            }
        }
        let depth = crate::descriptor::target_view(st.dsv)
            .filter(|t| t.depth)
            .and_then(|t| self.attachment(buffer, t, samples));
        if let Some((_, _, w, hh)) = depth {
            (width, height) = (width.min(w), height.min(hh));
        }
        if width == u32::MAX {
            return Err(Skip::NoTargets);
        }
        let depth_format = depth.map_or(vk::Format::UNDEFINED, |d| d.1);
        let Some(vk_pipeline) = g.pipeline(gpu, &colors, depth_format) else {
            return Err(Skip::PipelineRefused);
        };
        let device = &gpu.device;
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        if open.is_none() {
            let attachments: Vec<vk::RenderingAttachmentInfo<'_>> = color_views
                .iter()
                .map(|&v| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(v)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE)
                })
                .collect();
            let depth_attachment = depth.map(|(v, ..)| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            });
            let stencil =
                vk_resource::aspects(depth_format).contains(vk::ImageAspectFlags::STENCIL);
            let mut info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&attachments);
            if let Some(d) = depth_attachment.as_ref() {
                info = info.depth_attachment(d);
                if stencil {
                    info = info.stencil_attachment(d);
                }
            }
            // SAFETY: recording; the views are alive and in GENERAL.
            unsafe { device.cmd_begin_rendering(buffer, &info) };
            *open = Some(key);
        }
        let (Some(mut memory), Some(mut bindings)) = (self.memory.take(), self.bindings.take())
        else {
            return Err(Skip::NoHeapSets);
        };
        bindings.update(heaps, &mut memory, self);
        let hosts: Vec<&victory_shader::emit::HostShader> =
            g.stages.iter().map(|s| &*s.host).collect();
        refresh_tables(&mut bindings, &mut memory, self, &hosts, roots, heaps);
        // Each stage's user data at its place in the push constants.
        let mut push = vec![0u32; g.user_data_dwords as usize];
        let mut biased = Vec::new();
        for stage in &g.stages {
            let words = user_words(
                &stage.host,
                roots,
                heaps,
                view_heap.as_ref(),
                bindings.views(),
            );
            let at = stage.push_offset as usize;
            push[at..at + words.len()].copy_from_slice(&words);
            biased.extend(biased_slots(&stage.host));
        }
        let mut sets = Vec::new();
        let set0_layout = g
            .layout
            .set_layouts
            .first()
            .copied()
            .or_else(|| crate::vk_heap::layouts(gpu).map(|l| l.empty));
        if let Some(layout) = set0_layout {
            let Some(set) = root_set(
                gpu,
                self.pool,
                layout,
                &g.plan,
                &g.root_input(),
                &biased,
                roots,
                &mut memory,
                &bindings,
            ) else {
                self.memory = Some(memory);
                self.bindings = Some(bindings);
                return Err(Skip::PoolFull);
            };
            sets.push(set);
        }
        sets.extend([bindings.resources, bindings.samplers]);
        if let Some(statics) = &g.statics {
            let layouts = [statics.layout];
            // SAFETY: as above; immutable samplers need no writes.
            if let Ok(set) = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
            } {
                sets.push(set[0]);
            }
        }
        // D3D's viewports, flipped: Vulkan's framebuffer y goes down from
        // NDC -1, D3D's from +1.
        let viewports: Vec<vk::Viewport> = if st.viewports.is_empty() {
            vec![vk::Viewport {
                x: 0.0,
                y: height as f32,
                width: width as f32,
                height: -(height as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            }]
        } else {
            st.viewports
                .iter()
                .map(|v| vk::Viewport {
                    x: v[0],
                    y: v[1] + v[3],
                    width: v[2],
                    height: -v[3],
                    min_depth: v[4],
                    max_depth: v[5],
                })
                .collect()
        };
        let scissors: Vec<vk::Rect2D> = (0..viewports.len())
            .map(|i| match st.scissors.get(i) {
                Some(r) => vk::Rect2D {
                    offset: vk::Offset2D {
                        x: r[0].max(0),
                        y: r[1].max(0),
                    },
                    extent: vk::Extent2D {
                        width: (r[2] - r[0].max(0)).max(0) as u32,
                        height: (r[3] - r[1].max(0)).max(0) as u32,
                    },
                },
                None => area,
            })
            .collect();
        // Indirect: the records' title memory (as many as fit) and the count's.
        let mut records = None;
        if let Call::Indirect {
            address,
            stride,
            max,
            count,
            ..
        } = call
        {
            let found = memory
                .buffer(address, u64::from(stride) * u64::from(max))
                .filter(|(_, offset, _)| offset.is_multiple_of(4));
            let counted = count.map(|c| {
                memory
                    .buffer(c, 4)
                    .filter(|(_, offset, _)| offset.is_multiple_of(4))
            });
            match (found, counted) {
                (Some((b, offset, available)), None) => {
                    records = Some((
                        b,
                        offset,
                        (available / u64::from(stride.max(1))).min(u64::from(max)) as u32,
                        stride,
                        None,
                    ))
                }
                (Some((b, offset, available)), Some(Some((cb, coffset, _)))) => {
                    records = Some((
                        b,
                        offset,
                        (available / u64::from(stride.max(1))).min(u64::from(max)) as u32,
                        stride,
                        Some((cb, coffset)),
                    ));
                }
                _ => {
                    self.memory = Some(memory);
                    self.bindings = Some(bindings);
                    return Err(Skip::IndirectArguments);
                }
            }
        }
        let mut index = None;
        if matches!(call, Call::Indexed { .. } | Call::Indirect { kind: 1, .. }) {
            let (address, size, format) = st.index;
            let (kind, bytes) = if format == 57 {
                (vk::IndexType::UINT16, 2)
            } else {
                (vk::IndexType::UINT32, 4)
            };
            match memory.buffer(address, u64::from(size)) {
                Some((b, offset, _)) if offset % bytes == 0 => index = Some((b, offset, kind)),
                _ => {
                    self.memory = Some(memory);
                    self.bindings = Some(bindings);
                    return Err(Skip::IndexBuffer);
                }
            }
        }
        // The vertex buffers the pipeline's bindings read, over title memory.
        let mut vertex: Vec<(u32, vk::Buffer, u64, u64, u64)> = Vec::new();
        if !g.mesh {
            for b in &g.vertex_bindings {
                if b.binding == crate::vk_title::ZERO_BINDING {
                    if self.zeros.is_none() {
                        self.zeros = self
                            .allocator
                            .create_buffer(
                                64,
                                vk::BufferUsageFlags::VERTEX_BUFFER,
                                Location::Upload,
                            )
                            .ok()
                            .filter(|z| z.write(0, &[0; 64]).is_ok());
                    }
                    if let Some(z) = &self.zeros {
                        vertex.push((b.binding, z.buffer, 0, 64, 0));
                    }
                    continue;
                }
                let found =
                    st.vertex_buffers
                        .get(&b.binding)
                        .and_then(|&(address, size, stride)| {
                            memory.buffer(address, u64::from(size)).map(
                                |(buf, offset, available)| {
                                    (
                                        buf,
                                        offset,
                                        u64::from(size).min(available),
                                        u64::from(stride),
                                    )
                                },
                            )
                        });
                match found {
                    Some((buf, offset, size, stride)) if size > 0 => {
                        vertex.push((b.binding, buf, offset, size, stride))
                    }
                    _ if gpu.null_descriptors => {
                        vertex.push((b.binding, vk::Buffer::null(), 0, vk::WHOLE_SIZE, 0))
                    }
                    _ => {
                        self.memory = Some(memory);
                        self.bindings = Some(bindings);
                        return Err(Skip::VertexBuffer);
                    }
                }
            }
        }
        // SAFETY: recording in a render scope; the pipeline, layout and sets match.
        unsafe {
            device.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, vk_pipeline);
            for &(binding, buf, offset, size, stride) in &vertex {
                device.cmd_bind_vertex_buffers2(
                    buffer,
                    binding,
                    &[buf],
                    &[offset],
                    Some(&[size]),
                    Some(&[stride]),
                );
            }
            device.cmd_bind_descriptor_sets(
                buffer,
                vk::PipelineBindPoint::GRAPHICS,
                g.layout.pipeline_layout,
                0,
                &sets,
                &[],
            );
            if let Some(range) = g.layout.push {
                let words = push.len().min((range.size / 4) as usize);
                if words > 0 {
                    let bytes = std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), words * 4);
                    device.cmd_push_constants(
                        buffer,
                        g.layout.pipeline_layout,
                        range.stage_flags,
                        0,
                        bytes,
                    );
                }
            }
            device.cmd_set_viewport_with_count(buffer, &viewports);
            device.cmd_set_scissor_with_count(buffer, &scissors);
            device.cmd_set_stencil_reference(
                buffer,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                st.stencil & 0xFF,
            );
            device.cmd_set_blend_constants(buffer, &st.blend.unwrap_or([1.0; 4]));
            // Only a pipeline with the depth bounds test has them dynamic.
            if depth.is_some() && g.state.depth[13] != 0 {
                let (min, max) = st.bounds.unwrap_or((0.0, 1.0));
                device.cmd_set_depth_bounds(buffer, min.clamp(0.0, 1.0), max.clamp(0.0, 1.0));
            }
            if !g.mesh {
                device.cmd_set_primitive_topology(buffer, topology(st.topology));
            }
            match call {
                Call::Draw {
                    vertices,
                    instances,
                    first,
                    first_instance,
                } => device.cmd_draw(buffer, vertices, instances, first, first_instance),
                Call::Indexed {
                    indices,
                    instances,
                    first,
                    base,
                    first_instance,
                } => {
                    if let Some((b, offset, kind)) = index {
                        device.cmd_bind_index_buffer(buffer, b, offset, kind);
                        device.cmd_draw_indexed(
                            buffer,
                            indices,
                            instances,
                            first,
                            base,
                            first_instance,
                        );
                    }
                }
                Call::Mesh { x, y, z } => {
                    if let Some(mesh) = &self.mesh {
                        // Within the smallest limits the extension allows
                        // (2^22 groups in all, 2^16 - 1 a dimension).
                        let (x, y, z) = (x.min(65535), y.min(65535), z.min(65535));
                        let z = z.min((1 << 22) / (x.max(1) * y.max(1)).min(1 << 22));
                        let y = y.min((1 << 22) / x.max(1));
                        mesh.cmd_draw_mesh_tasks(buffer, x, y, z);
                    }
                }
                Call::MeshIndirect { .. } => {
                    if let (Some(mesh), Some((b, offset))) = (&self.mesh, indirect) {
                        mesh.cmd_draw_mesh_tasks_indirect(buffer, b, offset, 1, 12);
                    }
                }
                Call::Indirect { kind, .. } => {
                    if let Some((b, offset, max, stride, count)) = records {
                        match (kind, count) {
                            (0, None) => device.cmd_draw_indirect(buffer, b, offset, max, stride),
                            (0, Some((cb, co))) => device
                                .cmd_draw_indirect_count(buffer, b, offset, cb, co, max, stride),
                            (1, None) => {
                                if let Some((ib, io, kind)) = index {
                                    device.cmd_bind_index_buffer(buffer, ib, io, kind);
                                    device
                                        .cmd_draw_indexed_indirect(buffer, b, offset, max, stride);
                                }
                            }
                            (1, Some((cb, co))) => {
                                if let Some((ib, io, kind)) = index {
                                    device.cmd_bind_index_buffer(buffer, ib, io, kind);
                                    device.cmd_draw_indexed_indirect_count(
                                        buffer, b, offset, cb, co, max, stride,
                                    );
                                }
                            }
                            (_, None) => {
                                if let Some(mesh) = &self.mesh {
                                    mesh.cmd_draw_mesh_tasks_indirect(
                                        buffer, b, offset, max, stride,
                                    );
                                }
                            }
                            (_, Some((cb, co))) => {
                                if let Some(mesh) = &self.mesh {
                                    mesh.cmd_draw_mesh_tasks_indirect_count(
                                        buffer, b, offset, cb, co, max, stride,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        self.memory = Some(memory);
        self.bindings = Some(bindings);
        self.stats.drawn += 1;
        // What the draw read, for the log: the root views not found, the
        // vertex buffers (slot, title address, whether imported) and the
        // first 32 bytes of the first one, the first user data dwords.
        let missing = LAST_MISSING.with(|l| l.borrow().clone());
        let buffers: Vec<String> = g
            .vertex_bindings
            .iter()
            .map(|b| match st.vertex_buffers.get(&b.binding) {
                Some(&(address, size, stride)) => {
                    let found = vertex
                        .iter()
                        .any(|v| v.0 == b.binding && v.1 != vk::Buffer::null());
                    format!(
                        "slot {} at {address:#x} ({size} bytes, stride {stride}) imported {found}",
                        b.binding
                    )
                }
                None => format!("slot {} unset", b.binding),
            })
            .collect();
        let first_bytes = g
            .vertex_bindings
            .iter()
            .find_map(|b| st.vertex_buffers.get(&b.binding))
            .map(|&(address, _, _)| {
                let mut bytes = [0u8; 32];
                crate::memory::read_into(address as *const u8, &mut bytes).then_some(bytes)
            });
        // Where each stage's user data dwords come from (dword: root
        // parameter, kind, dword in it), and what the list set for each
        // root parameter (constants, table, address).
        let user_sources: Vec<String> = g
            .stages
            .iter()
            .map(|stage| {
                let mut uses: Vec<String> = stage
                    .host
                    .user_data
                    .iter()
                    .map(|u| {
                        format!(
                            "{}<-p{}:{:?}[{}]",
                            stage.push_offset + u.index,
                            u.slot,
                            u.root,
                            u.dword
                        )
                    })
                    .collect();
                uses.sort();
                format!("{:?}: {}", stage.host.stage, uses.join(" "))
            })
            .collect();
        let mut set: Vec<String> = roots
            .iter()
            .map(|(slot, r)| {
                format!(
                    "p{slot}: constants {:x?} table {:#x} address {:#x}",
                    &r.constants[..r.constants.len().min(8)],
                    r.table,
                    r.address
                )
            })
            .collect();
        set.sort();
        // The first slot each view table of the draw points at, and what lies there.
        let mut sources: Vec<(u32, String, Option<usize>)> = Vec::new();
        if let Some(heap) = view_heap.as_ref() {
            for u in g.stages.iter().flat_map(|s| s.host.user_data.iter()) {
                if !matches!(u.root, victory_shader::RootType::Table) {
                    continue;
                }
                let Some(table) = roots.get(&u32::from(u.slot)).map(|r| r.table) else {
                    continue;
                };
                if !(heap.start..heap.start + u64::from(heap.count) * 32).contains(&table) {
                    continue;
                }
                let slot = ((table - heap.start) / 32) as u32;
                if sources.iter().any(|s| s.0 == slot) {
                    continue;
                }
                let view = crate::descriptor::view(table);
                let resource = match view {
                    Some(
                        crate::descriptor::View::Shader(r, _)
                        | crate::descriptor::View::Unordered(r, _, _),
                    ) => Some(r),
                    Some(crate::descriptor::View::Placed(_, r, d)) if r[0] != 1 => {
                        crate::resource::placed_texture(
                            u64::from(d[10]) | u64::from(d[11]) << 32,
                            &r,
                        )
                        .map(|t| t as usize)
                    }
                    _ => None,
                };
                let summary = match &view {
                    None => "nothing".to_owned(),
                    Some(crate::descriptor::View::Shader(r, d)) => format!(
                        "shader view of {r:#x} (format {:?}, dimension {:?})",
                        d.map(|d| d[0]),
                        d.map(|d| d[1])
                    ),
                    Some(crate::descriptor::View::Unordered(r, _, d)) => {
                        format!("unordered view of {r:#x} (format {:?})", d.map(|d| d[0]))
                    }
                    Some(crate::descriptor::View::Constant(a, n)) => {
                        format!("constants at {a:#x} ({n} bytes)")
                    }
                    Some(crate::descriptor::View::Placed(u, r, _)) => {
                        format!("placed view (unordered {u}, resource dimension {})", r[0])
                    }
                    Some(other) => format!("{:?}", std::mem::discriminant(other)),
                };
                sources.push((slot, summary, resource));
            }
        }
        let said = format!(
            "{} {call:?} viewports {:?} scissors {:?} area {width}x{height}; vertex buffers {buffers:?} first bytes {first_bytes:?}; root views missing {missing:x?}; user data {:x?}; sources {user_sources:?}; roots set {set:?}",
            g.hash,
            st.viewports,
            st.scissors,
            &push[..push.len().min(24)]
        );
        for &h in &st.rtvs {
            if let Some(t) = crate::descriptor::target_view(h) {
                if let Some(i) = self.images.get_mut(&(t.resource as usize)) {
                    i.last_draw.clone_from(&said);
                    i.last_sources.clone_from(&sources);
                }
                *self.drawn_since.entry(t.resource as usize).or_default() += 1;
            }
        }
        if !self.ran.contains(&g.hash) && self.ran.len() < 32 {
            self.ran.push(g.hash.clone());
        }
        Ok(())
    }

    /// Records a dispatch of the title's compute `pipeline` with the root
    /// arguments `roots` and the heaps `heaps`; `false` if it cannot run yet
    /// (no Vulkan pipeline, no imported memory or heap sets).
    fn dispatch(
        &mut self,
        buffer: vk::CommandBuffer,
        pipeline: usize,
        roots: &HashMap<u32, Root>,
        heaps: &[usize],
        groups: [u32; 3],
        indirect: Option<(u64, u32, u32)>,
    ) -> Result<(), Skip> {
        use victory_shader::RootType;
        static OFF: OnceLock<bool> = OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("VICTORY_VK_DISPATCH").is_some_and(|v| v == "0")) {
            return Err(Skip::Disabled);
        }
        let Some(compute) = crate::vk_title::compute(pipeline) else {
            return Err(match crate::vk_title::failed(pipeline) {
                Some(why) => Skip::NotConverted(why),
                None if pipeline == 0 => Skip::NoPipelineSet,
                None => Skip::NotMadeYet,
            });
        };
        if skipped(&compute.hash) {
            return Err(Skip::Quarantined);
        }
        // Without its view heap a table offset would be an address: never run.
        let view_heap = heaps
            .iter()
            .filter_map(|&h| crate::descriptor::visible_heap(h))
            .find(|h| !h.samplers);
        if view_heap.is_none()
            && compute
                .host
                .user_data
                .iter()
                .any(|u| matches!(u.root, RootType::Table))
        {
            return Err(Skip::NoViewHeap);
        }
        let (Some(mut memory), Some(mut bindings)) = (self.memory.take(), self.bindings.take())
        else {
            return Err(Skip::NoHeapSets);
        };
        bindings.update(heaps, &mut memory, self);
        refresh_tables(
            &mut bindings,
            &mut memory,
            self,
            &[&*compute.host],
            roots,
            heaps,
        );
        let gpu = self.gpu;
        let device = &gpu.device;
        let host = &compute.host;
        let user = user_words(host, roots, heaps, view_heap.as_ref(), bindings.views());
        let biased = biased_slots(host);
        // Set 0: the root views, over imported title memory.
        let set0_layout = compute
            .pipeline
            .layout
            .set_layouts
            .first()
            .copied()
            .or_else(|| crate::vk_heap::layouts(gpu).map(|l| l.empty));
        let mut sets = Vec::new();
        if let Some(layout) = set0_layout {
            let input = crate::vk_root::HostRootInput {
                user_data_dwords: host.user_data_dwords(),
                root_cbvs: &host.root_cbvs,
                root_srvs: &host.root_srvs,
                root_uavs: &host.root_uavs,
            };
            let Some(set) = root_set(
                gpu,
                self.pool,
                layout,
                &compute.pipeline.plan,
                &input,
                &biased,
                roots,
                &mut memory,
                &bindings,
            ) else {
                self.memory = Some(memory);
                self.bindings = Some(bindings);
                return Err(Skip::PoolFull);
            };
            sets.push(set);
        }
        sets.extend([bindings.resources, bindings.samplers]);
        if let Some(statics) = &compute.pipeline.statics {
            let layouts = [statics.layout];
            // SAFETY: as above; immutable samplers need no writes.
            if let Ok(set) = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
            } {
                sets.push(set[0]);
            }
        }
        // Indirect: the records' title memory, and how many fit in it.
        let records = match indirect {
            Some((address, stride, max)) => {
                let want = u64::from(stride) * u64::from(max);
                match memory.buffer(address, want) {
                    Some((b, offset, available)) if offset.is_multiple_of(4) && stride >= 12 => {
                        Some((
                            b,
                            offset,
                            (available / u64::from(stride)).min(u64::from(max)) as u32,
                            stride,
                        ))
                    }
                    _ => {
                        self.memory = Some(memory);
                        self.bindings = Some(bindings);
                        return Err(Skip::IndirectArguments);
                    }
                }
            }
            None => None,
        };
        // SAFETY: recording; the pipeline, layout and sets match; the
        // records lie in a live import.
        unsafe {
            // (An indirect dispatch binds everything with an empty one.)
            let direct = if records.is_some() { [0; 3] } else { groups };
            gpu.record_compute_dispatch(buffer, &compute.pipeline, &sets, &user, direct);
            if let Some((b, offset, count, stride)) = records {
                for i in 0..count {
                    device.cmd_dispatch_indirect(
                        buffer,
                        b,
                        offset + u64::from(i) * u64::from(stride),
                    );
                }
            }
        }
        self.memory = Some(memory);
        self.bindings = Some(bindings);
        self.stats.dispatched += 1;
        let mut bound: Vec<(u32, u64)> = roots
            .iter()
            .filter(|(_, r)| r.address != 0)
            .map(|(&s, r)| (s, r.address))
            .collect();
        bound.sort();
        if self.last.len() >= 4 {
            self.last.remove(0);
        }
        self.last.push(format!(
            "{} groups {groups:?} roots {:?}",
            compute.hash,
            bound
                .iter()
                .map(|(s, a)| format!("{s}:{a:#x}"))
                .collect::<Vec<_>>()
        ));
        if !self.ran.contains(&compute.hash) && self.ran.len() < 32 {
            self.ran.push(compute.hash.clone());
        }
        Ok(())
    }

    /// The image of `resource`, made if it has none; `None` for buffers and
    /// textures that cannot be made.
    fn image(&mut self, resource: This) -> Option<&mut Image> {
        let key = resource as usize;
        let desc = texture_desc(resource)?;
        if self.images.get(&key).is_some_and(|i| i.desc != desc)
            && let Some(old) = self.images.remove(&key)
        {
            // Another resource at the same address: the old image goes,
            // with its views, once the submission is done, and the heap
            // slots that named it are encoded again.
            let raw = ash::vk::Handle::as_raw(old.handle()) as usize;
            let mask = !(3usize << 62);
            let dead: Vec<_> = self
                .views
                .keys()
                .filter(|k| k.0 & mask == raw & mask)
                .copied()
                .collect();
            for k in dead {
                if let Some(v) = self.views.remove(&k) {
                    self.dead_views.push(v);
                }
            }
            self.graveyard.push(old);
            self.stale.push(key);
        }
        if !self.images.contains_key(&key) {
            match self.refused.get(&key) {
                Some((d, _)) if *d == desc => return None,
                Some(_) => {
                    self.refused.remove(&key);
                }
                None => {}
            }
            let made = vk_resource::image_spec(&desc)
                .map_err(|e| format!("{e:?}"))
                .and_then(|spec| {
                    let mut info = spec.create_info();
                    // Copies and the present read and write every image.
                    info.usage |=
                        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
                    self.allocator
                        .create_image(&info, Location::DeviceLocal)
                        .map(|image| (image, spec))
                        .map_err(|e| format!("{e:?}"))
                });
            match made {
                Ok((image, spec)) => {
                    self.images.insert(
                        key,
                        Image {
                            image,
                            desc,
                            format: spec.format,
                            extent: spec.extent,
                            mips: spec.mips,
                            layers: spec.layers,
                            aspect: vk_resource::aspects(spec.format),
                            ready: false,
                            content: None,
                            looked: 0,
                            writes: [0; 3],
                            last_draw: String::new(),
                            last_sources: Vec::new(),
                            hot: None,
                        },
                    );
                    self.upload(key);
                }
                Err(why) if why.contains("OUT_OF_DEVICE_MEMORY") => {
                    // Not for good: tried again once unused images are freed.
                    if !self.starved.contains(&key) {
                        self.starved.push(key);
                        if self.starved.len().is_power_of_two() {
                            tracing::warn!(
                                ?desc,
                                waiting = self.starved.len(),
                                "the card's memory is full: textures wait for room"
                            );
                        }
                    }
                    return None;
                }
                Err(why) => {
                    tracing::warn!(?desc, why, "a title texture has no Vulkan image");
                    self.refused.insert(key, (desc, why));
                    return None;
                }
            }
        }
        self.images.get_mut(&key)
    }

    /// Frees the images of textures in placed memory that no view heap slot
    /// names: the title has moved on from them (streamed out, or the
    /// memory given to another texture). One named again later is made and
    /// uploaded again. Call only once the last submission is done.
    fn evict(&mut self) {
        // The images of resources the title released (`VICTORY_VK_FREE_RELEASED=0`:
        // kept for the run, as before).
        static KEEP: OnceLock<bool> = OnceLock::new();
        let keep = *KEEP.get_or_init(|| {
            std::env::var_os("VICTORY_VK_FREE_RELEASED").is_some_and(|v| v == "0")
        });
        let released = crate::resource::take_released();
        let mut gone: std::collections::HashSet<usize> = std::collections::HashSet::new();
        if !keep {
            for key in released {
                self.refused.remove(&key);
                if self.images.contains_key(&key) {
                    gone.insert(key);
                }
            }
        }
        // Only images that hold nothing but their memory's texels: one the
        // GPU writes (a target, unordered access: video decoded by compute)
        // holds what is nowhere else, and is kept.
        let gpu_written = vk_resource::FLAG_RENDER_TARGET
            | vk_resource::FLAG_DEPTH_STENCIL
            | vk_resource::FLAG_UNORDERED;
        if let Some(bindings) = self.bindings.as_ref() {
            gone.extend(
                self.images
                    .iter()
                    .filter(|(_, i)| {
                        i.desc.flags & gpu_written == 0 && i.writes[0] == 0 && i.writes[1] == 0
                    })
                    .map(|(&k, _)| k)
                    .filter(|&k| !bindings.named(k) && crate::resource::is_placed_texture(k)),
            );
        }
        // Short of room (a texture found memory full, or over 60% of the
        // card taken): the reloadable images no draw has read for longest go too,
        // their slots made null until a draw's table window reaches them
        // again (then made and uploaded anew).
        let (taken, card) = self.allocator.on_card();
        let pressed = !self.starved.is_empty() || (card > 0 && taken > card / 5 * 3);
        if pressed && let Some(mut bindings) = self.bindings.take() {
            let now = self.stats.submissions;
            let mut idle: Vec<(u64, usize, u64)> = self
                .images
                .iter()
                .filter(|(k, i)| {
                    i.desc.flags & gpu_written == 0
                        && i.writes[0] == 0
                        && i.writes[1] == 0
                        && i.aspect == vk::ImageAspectFlags::COLOR
                        && !gone.contains(k)
                })
                .map(|(&k, i)| (bindings.last_used(k), k, i.image.allocation.size))
                .filter(|&(used, _, _)| used + 4 < now)
                .collect();
            idle.sort_unstable();
            // Down to half the card, and at least a quarter of the idle ones
            // when memory ran out.
            let target = card / 2;
            let mut freed = 0u64;
            let least = if self.starved.is_empty() { 0 } else { idle.len() / 4 };
            for (n, &(_, k, size)) in idle.iter().enumerate() {
                if n >= least && taken.saturating_sub(freed) <= target {
                    break;
                }
                bindings.forget(k);
                gone.insert(k);
                freed += size;
            }
            self.bindings = Some(bindings);
        }
        if gone.is_empty() {
            return;
        }
        let mask = !(3usize << 62);
        let mut handles = std::collections::HashSet::new();
        for key in gone {
            if let Some(old) = self.images.remove(&key) {
                handles.insert(ash::vk::Handle::as_raw(old.handle()) as usize & mask);
                self.graveyard.push(old);
                self.evicted += 1;
            }
        }
        // Their views, in one pass.
        let dead: Vec<_> = self
            .views
            .keys()
            .filter(|k| handles.contains(&(k.0 & mask)))
            .copied()
            .collect();
        for k in dead {
            if let Some(v) = self.views.remove(&k) {
                self.dead_views.push(v);
            }
        }
    }

    /// Moves `image` to `GENERAL` if it is new.
    fn prepare(device: &ash::Device, commands: vk::CommandBuffer, image: &mut Image) {
        if image.ready {
            return;
        }
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.handle())
            .subresource_range(whole(image));
        let barriers = [barrier];
        let range = whole(image);
        // SAFETY: recording; the image is ours, in GENERAL after the barrier
        // and made with transfer-destination use.
        unsafe {
            device.cmd_pipeline_barrier2(
                commands,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            // A new image starts as zeros, not as whatever its memory last
            // held (another image's, once images are freed): what the title
            // never writes reads black, as on the console's fresh memory.
            if image.aspect == vk::ImageAspectFlags::COLOR {
                if !is_compressed(image.format) {
                    device.cmd_clear_color_image(
                        commands,
                        image.handle(),
                        vk::ImageLayout::GENERAL,
                        &vk::ClearColorValue::default(),
                        &[range],
                    );
                }
            } else {
                device.cmd_clear_depth_stencil_image(
                    commands,
                    image.handle(),
                    vk::ImageLayout::GENERAL,
                    &vk::ClearDepthStencilValue::default(),
                    &[range],
                );
            }
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            device.cmd_pipeline_barrier2(
                commands,
                &vk::DependencyInfo::default().memory_barriers(&after),
            );
        }
        image.ready = true;
    }

    /// Looks again at the title memory of textures not looked at for
    /// [`RELOOK`] submissions, up to [`RELOOK_BYTES`] of it per submission.
    fn relook(&mut self) {
        let due = self.stats.submissions.saturating_sub(RELOOK);
        let written = vk_resource::FLAG_RENDER_TARGET | vk_resource::FLAG_DEPTH_STENCIL;
        let now = self.stats.submissions;
        // Hot images every submission, first; the others when due.
        let mut stale: Vec<(bool, u64, usize)> = self
            .images
            .iter()
            .filter(|(_, i)| i.desc.flags & written == 0 && i.aspect == vk::ImageAspectFlags::COLOR)
            .filter(|(_, i)| i.looked <= due || (i.hot.is_some() && i.looked < now))
            .map(|(&k, i)| (i.hot.is_none(), i.looked, k))
            .collect();
        stale.sort_unstable();
        let mut budget = RELOOK_BYTES;
        for (cold, _, key) in stale {
            let Some(bytes) = crate::resource::texture_memory(key as This)
                .and_then(|(_, d)| crate::resource::texture_layout(&d))
                .map(|t| t.planes[0].layout.size)
            else {
                if let Some(i) = self.images.get_mut(&key) {
                    i.looked = self.stats.submissions;
                }
                continue;
            };
            // (Hot images are not held back by the budget.)
            if cold && bytes > budget && budget < RELOOK_BYTES {
                break;
            }
            budget = budget.saturating_sub(bytes);
            self.upload(key);
        }
    }

    fn run(&mut self, cmds: &[Cmd]) -> Result<(), vk::Result> {
        self.relook();
        // A slice of the view heap looked at again, every submission.
        if let (Some(mut memory), Some(mut bindings)) = (self.memory.take(), self.bindings.take()) {
            bindings.now = self.stats.submissions;
            bindings.sweep(SWEEP_SLOTS, &mut memory, self);
            self.memory = Some(memory);
            self.bindings = Some(bindings);
        }
        let gpu = self.gpu;
        let device = &gpu.device;
        let mut commands = gpu.create_command_context()?;
        let buffer = commands.buffer;
        let mut work = false;
        let mut compute_pipeline = 0usize;
        let mut graphics_pipeline = 0usize;
        let mut roots: HashMap<u32, Root> = HashMap::new();
        let mut graphics_roots: HashMap<u32, Root> = HashMap::new();
        let mut heaps: Vec<usize> = Vec::new();
        let mut st = DrawState::default();
        let mut open: Option<Open> = None;
        for cmd in cmds {
            // Work outside draws ends the render scope.
            if matches!(
                cmd,
                Cmd::ClearRtv { .. }
                    | Cmd::ClearDsv { .. }
                    | Cmd::CopyResource { .. }
                    | Cmd::CopyTexture { .. }
                    | Cmd::CopyMemory { .. }
                    | Cmd::CopyFootprint { .. }
                    | Cmd::Resolve { .. }
                    | Cmd::Barrier
                    | Cmd::Dispatch { .. }
                    | Cmd::Indirect { kind: 2, .. }
            ) {
                self.end_rendering(buffer, &mut open);
            }
            // Clears, copies and resolves are transfers on the card: D3D
            // orders a clear and the draws to the target after it without
            // a barrier (both are render target work there), Vulkan does
            // not. Each is ordered against the work before it here, and
            // the work after it below.
            let transfer = matches!(
                cmd,
                Cmd::ClearRtv { .. }
                    | Cmd::ClearDsv { .. }
                    | Cmd::CopyResource { .. }
                    | Cmd::CopyTexture { .. }
                    | Cmd::CopyMemory { .. }
                    | Cmd::CopyFootprint { .. }
                    | Cmd::Resolve { .. }
            );
            if transfer {
                full_barrier(device, buffer);
            }
            match cmd {
                Cmd::ClearRtv { handle, color } => {
                    let Some(view) = crate::descriptor::target_view(*handle) else {
                        continue;
                    };
                    let Some(image) = self.image(view.resource) else {
                        continue;
                    };
                    Self::prepare(device, buffer, image);
                    image.writes[0] += 1;
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(view.mip.min(image.mips - 1))
                        .level_count(1)
                        .base_array_layer(view.layer.min(image.layers - 1))
                        .layer_count(1);
                    if image.aspect != vk::ImageAspectFlags::COLOR {
                        continue;
                    }
                    // SAFETY: recording; the image is in GENERAL.
                    unsafe {
                        device.cmd_clear_color_image(
                            buffer,
                            image.handle(),
                            vk::ImageLayout::GENERAL,
                            &vk::ClearColorValue { float32: *color },
                            &[range],
                        );
                    }
                    self.stats.clears += 1;
                    if self.stats.colors.len() < 8 && !self.stats.colors.contains(color) {
                        self.stats.colors.push(*color);
                    }
                    work = true;
                }
                Cmd::ClearDsv {
                    handle,
                    flags,
                    depth,
                    stencil,
                } => {
                    let Some(view) = crate::descriptor::target_view(*handle) else {
                        continue;
                    };
                    let Some(image) = self.image(view.resource) else {
                        continue;
                    };
                    Self::prepare(device, buffer, image);
                    image.writes[0] += 1;
                    let mut aspect = vk::ImageAspectFlags::empty();
                    if flags & 1 != 0 && image.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                        aspect |= vk::ImageAspectFlags::DEPTH;
                    }
                    if flags & 2 != 0 && image.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                        aspect |= vk::ImageAspectFlags::STENCIL;
                    }
                    if aspect.is_empty() {
                        continue;
                    }
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(aspect)
                        .base_mip_level(view.mip.min(image.mips - 1))
                        .level_count(1)
                        .base_array_layer(view.layer.min(image.layers - 1))
                        .layer_count(1);
                    // SAFETY: recording; the image is in GENERAL.
                    unsafe {
                        device.cmd_clear_depth_stencil_image(
                            buffer,
                            image.handle(),
                            vk::ImageLayout::GENERAL,
                            &vk::ClearDepthStencilValue {
                                depth: *depth,
                                stencil: u32::from(*stencil),
                            },
                            &[range],
                        );
                    }
                    self.stats.clears += 1;
                    work = true;
                }
                Cmd::CopyResource { dst, src } => {
                    if self.copy(buffer, *dst, 0, *src, 0, [0; 3], None, true) {
                        self.wrote(*dst);
                        work = true;
                    }
                }
                Cmd::CopyTexture {
                    dst,
                    dst_sub,
                    src,
                    src_sub,
                    at,
                    area,
                } => {
                    if self.copy(buffer, *dst, *dst_sub, *src, *src_sub, *at, *area, false) {
                        self.wrote(*dst);
                        work = true;
                    }
                }
                Cmd::Resolve {
                    dst,
                    dst_sub,
                    src,
                    src_sub,
                } => {
                    if self.resolve(buffer, *dst, *dst_sub, *src, *src_sub) {
                        self.wrote(*dst);
                        work = true;
                    }
                }
                Cmd::CopyMemory { dst, src, len } => {
                    if self.copy_memory(buffer, *dst, *src, *len) {
                        work = true;
                    }
                }
                Cmd::CopyFootprint {
                    to_texture,
                    texture,
                    sub,
                    address,
                    footprint,
                    at,
                    area,
                } => {
                    if self.copy_footprint(
                        buffer,
                        *to_texture,
                        *texture,
                        *sub,
                        *address,
                        *footprint,
                        *at,
                        *area,
                    ) {
                        if *to_texture {
                            self.wrote(*texture);
                        }
                        work = true;
                    }
                }
                Cmd::Barrier => full_barrier(device, buffer),
                Cmd::Pipeline(p) => {
                    if crate::vk_title::graphics(*p).is_some()
                        || (crate::vk_title::compute(*p).is_none()
                            && crate::pipeline::graphics_state(*p).is_some())
                    {
                        graphics_pipeline = *p;
                    } else {
                        compute_pipeline = *p;
                    }
                }
                Cmd::Constants {
                    compute: false,
                    slot,
                    offset,
                    values,
                } => {
                    let c = &mut graphics_roots.entry(*slot).or_default().constants;
                    let end = *offset as usize + values.len();
                    if c.len() < end {
                        c.resize(end, 0);
                    }
                    c[*offset as usize..end].copy_from_slice(values);
                }
                Cmd::Table {
                    compute: false,
                    slot,
                    handle,
                } => graphics_roots.entry(*slot).or_default().table = *handle,
                Cmd::View {
                    compute: false,
                    slot,
                    address,
                } => graphics_roots.entry(*slot).or_default().address = *address,
                Cmd::Targets { rtvs, dsv } => {
                    st.rtvs.clone_from(rtvs);
                    st.dsv = *dsv;
                }
                Cmd::Viewports(v) => st.viewports.clone_from(v),
                Cmd::Scissors(r) => st.scissors.clone_from(r),
                Cmd::Topology(t) => st.topology = *t,
                Cmd::BlendFactor(f) => st.blend = Some(*f),
                Cmd::StencilRef(v) => st.stencil = *v,
                Cmd::DepthBounds(min, max) => st.bounds = Some((*min, *max)),
                Cmd::IndexBuffer {
                    address,
                    size,
                    format,
                } => st.index = (*address, *size, *format),
                Cmd::VertexBuffers { start, views } => {
                    for (i, v) in views.iter().enumerate() {
                        st.vertex_buffers.insert(start + i as u32, *v);
                    }
                }
                Cmd::Heaps(h) => heaps.clone_from(h),
                Cmd::Constants {
                    compute: true,
                    slot,
                    offset,
                    values,
                } => {
                    let c = &mut roots.entry(*slot).or_default().constants;
                    let end = *offset as usize + values.len();
                    if c.len() < end {
                        c.resize(end, 0);
                    }
                    c[*offset as usize..end].copy_from_slice(values);
                }
                Cmd::Table {
                    compute: true,
                    slot,
                    handle,
                } => roots.entry(*slot).or_default().table = *handle,
                Cmd::View {
                    compute: true,
                    slot,
                    address,
                } => roots.entry(*slot).or_default().address = *address,
                Cmd::Dispatch { x, y, z } => {
                    let result =
                        self.dispatch(buffer, compute_pipeline, &roots, &heaps, [*x, *y, *z], None);
                    if self.note_dispatch("dispatch", compute_pipeline, result) {
                        work = true;
                    } else {
                        self.stats.not_run += 1;
                    }
                }
                Cmd::Indirect {
                    kind: 2,
                    address,
                    stride,
                    max,
                    count,
                } => {
                    // shortcut: a counted dispatch would run every record up
                    // to the most; the count is the card's to know. Left out.
                    let result = if count.is_some() {
                        Err(Skip::CountedDispatch)
                    } else {
                        self.dispatch(
                            buffer,
                            compute_pipeline,
                            &roots,
                            &heaps,
                            [0; 3],
                            Some((*address, *stride, *max)),
                        )
                    };
                    if self.note_dispatch("indirect dispatch", compute_pipeline, result) {
                        work = true;
                    } else {
                        self.stats.not_run += 1;
                    }
                }
                Cmd::Indirect {
                    kind,
                    address,
                    stride,
                    max,
                    count,
                } => {
                    let call = Call::Indirect {
                        kind: *kind,
                        address: *address,
                        stride: *stride,
                        max: *max,
                        count: *count,
                    };
                    let result = self.draw(
                        buffer,
                        graphics_pipeline,
                        &graphics_roots,
                        &heaps,
                        &st,
                        &mut open,
                        call,
                    );
                    if self.note_draw(call, graphics_pipeline, &st, result) {
                        work = true;
                    } else {
                        self.stats.not_run += 1;
                    }
                }
                Cmd::Draw { .. }
                | Cmd::DrawIndexed { .. }
                | Cmd::DispatchMesh { .. }
                | Cmd::DispatchMeshIndirect { .. } => {
                    let call = match *cmd {
                        Cmd::Draw {
                            vertices,
                            instances,
                            first,
                            first_instance,
                        } => Call::Draw {
                            vertices,
                            instances,
                            first,
                            first_instance,
                        },
                        Cmd::DrawIndexed {
                            indices,
                            instances,
                            first,
                            base,
                            first_instance,
                        } => Call::Indexed {
                            indices,
                            instances,
                            first,
                            base,
                            first_instance,
                        },
                        Cmd::DispatchMesh { x, y, z } => Call::Mesh { x, y, z },
                        Cmd::DispatchMeshIndirect { address } => Call::MeshIndirect { address },
                        _ => unreachable!(),
                    };
                    let result = self.draw(
                        buffer,
                        graphics_pipeline,
                        &graphics_roots,
                        &heaps,
                        &st,
                        &mut open,
                        call,
                    );
                    if self.note_draw(call, graphics_pipeline, &st, result) {
                        work = true;
                    } else {
                        self.stats.not_run += 1;
                    }
                }
            }
            if transfer {
                full_barrier(device, buffer);
            }
        }
        self.end_rendering(buffer, &mut open);
        // SAFETY: recording since creation.
        unsafe { commands.end()? };
        // Uploads first, then the work, in one batch and one wait.
        let uploads = self.take_uploads();
        let mut batch: Vec<vk::CommandBuffer> = uploads.iter().map(|(c, _)| c.buffer).collect();
        if work {
            batch.push(buffer);
        }
        gpu.submit_command_buffers(&batch)?;
        drop(uploads);
        // Every few submissions, and whenever memory ran out: images of
        // textures in placed memory that no heap slot names any more go.
        if !self.starved.is_empty() || self.stats.submissions.is_multiple_of(8) {
            self.evict();
            let starved = std::mem::take(&mut self.starved);
            self.stale.extend(starved);
        }
        // The card is done with what the submission used (it was waited for).
        for v in self.dead_views.drain(..) {
            // SAFETY: made on this device; nothing recorded uses it any more.
            unsafe { gpu.device.destroy_image_view(v, None) };
        }
        self.graveyard.clear();
        self.indirect_used = 0;
        // SAFETY: the submission was waited for: nothing uses the sets.
        unsafe { device.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())? };
        self.stats.submissions += 1;
        if self.stats.submissions.is_power_of_two() {
            tracing::info!(
                submissions = self.stats.submissions,
                images = self.images.len(),
                clears = self.stats.clears,
                copies = self.stats.copies,
                dispatched = self.stats.dispatched,
                drawn = self.stats.drawn,
                uploads = self.stats.uploads,
                unreadable_textures = self.stats.unreadable,
                slots_refreshed = self.bindings.as_ref().map_or(0, |b| b.refreshed),
                uploaded_mib = self.stats.uploaded_bytes >> 20,
                not_run = self.stats.not_run,
                imported_mib = self.memory.as_ref().map_or(0, |m| m.imported_bytes() >> 20),
                clear_colors = ?self.stats.colors,
                "Vulkan submissions (draws and dispatches are recorded, not run yet)"
            );
        }
        Ok(())
    }

    /// Records a copy between two textures: subresource to subresource, or
    /// (`whole`) every subresource. `false` if nothing was recorded.
    #[allow(clippy::too_many_arguments)]
    fn copy(
        &mut self,
        buffer: vk::CommandBuffer,
        dst: usize,
        dst_sub: u32,
        src: usize,
        src_sub: u32,
        at: [u32; 3],
        area: Option<[u32; 6]>,
        whole_resource: bool,
    ) -> bool {
        let device = &self.gpu.device;
        let (dst_ptr, src_ptr) = (dst as This, src as This);
        // Both images exist and are ready before either is borrowed for the copy.
        for r in [src_ptr, dst_ptr] {
            match self.image(r) {
                Some(image) => Self::prepare(device, buffer, image),
                None => return false,
            }
        }
        let (Some(s), Some(d)) = (self.images.get(&src), self.images.get(&dst)) else {
            return false;
        };
        if s.aspect != d.aspect {
            return false;
        }
        let mut regions = Vec::new();
        let subs: Vec<(u32, u32)> = if whole_resource {
            let n = (s.mips * s.layers).min(d.mips * d.layers);
            (0..n).map(|i| (i, i)).collect()
        } else {
            vec![(src_sub, dst_sub)]
        };
        for (ss, ds) in subs {
            let (s_mip, s_layer) = (ss % s.mips, (ss / s.mips) % s.layers);
            let (d_mip, d_layer) = (ds % d.mips, (ds / d.mips) % d.layers);
            let size = |e: vk::Extent3D, mip: u32| vk::Extent3D {
                width: (e.width >> mip).max(1),
                height: (e.height >> mip).max(1),
                depth: (e.depth >> mip).max(1),
            };
            let s_size = size(s.extent, s_mip);
            let d_size = size(d.extent, d_mip);
            let (offset, mut extent) = match area {
                Some([l, t, f, r, b, k]) => (
                    vk::Offset3D {
                        x: l as i32,
                        y: t as i32,
                        z: f as i32,
                    },
                    vk::Extent3D {
                        width: r.saturating_sub(l),
                        height: b.saturating_sub(t),
                        depth: k.saturating_sub(f),
                    },
                ),
                None => (vk::Offset3D::default(), s_size),
            };
            // Kept inside both images.
            extent.width = extent.width.min(d_size.width.saturating_sub(at[0]));
            extent.height = extent.height.min(d_size.height.saturating_sub(at[1]));
            extent.depth = extent.depth.min(d_size.depth.saturating_sub(at[2]));
            if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                continue;
            }
            let layers = |mip: u32, layer: u32| vk::ImageSubresourceLayers {
                aspect_mask: s.aspect,
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            };
            regions.push(
                vk::ImageCopy::default()
                    .src_subresource(layers(s_mip, s_layer))
                    .src_offset(offset)
                    .dst_subresource(layers(d_mip, d_layer))
                    .dst_offset(vk::Offset3D {
                        x: at[0] as i32,
                        y: at[1] as i32,
                        z: at[2] as i32,
                    })
                    .extent(extent),
            );
        }
        if regions.is_empty() {
            return false;
        }
        // SAFETY: recording; both images are in GENERAL.
        unsafe {
            device.cmd_copy_image(
                buffer,
                s.handle(),
                vk::ImageLayout::GENERAL,
                d.handle(),
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        self.stats.copies += 1;
        true
    }
}

fn whole(image: &Image) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(image.aspect)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS)
}

/// The quarantine: compute pipelines (by shader hash) whose submission lost
/// the device in an earlier run, one per line, left out from then on.
/// `VICTORY_VK_QUARANTINE` names the file (default `vulkan-quarantine.txt`
/// in the working directory); delete it to try them all again.
fn quarantine_file() -> std::path::PathBuf {
    std::env::var_os("VICTORY_VK_QUARANTINE")
        .map_or_else(|| "vulkan-quarantine.txt".into(), Into::into)
}

/// `VICTORY_VK_DISPATCH_SKIP=<hash>,...` and the quarantine: compute
/// pipelines (by shader hash, as the log names them) whose dispatches are
/// left out.
fn skipped(hash: &str) -> bool {
    static SKIP: OnceLock<Vec<String>> = OnceLock::new();
    SKIP.get_or_init(|| {
        let quarantined = std::fs::read_to_string(quarantine_file()).unwrap_or_default();
        let skip: Vec<String> = std::env::var("VICTORY_VK_DISPATCH_SKIP")
            .unwrap_or_default()
            .split(',')
            .chain(quarantined.lines())
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        if !skip.is_empty() {
            tracing::info!(pipelines = skip.len(), file = %quarantine_file().display(), "compute pipelines left out (quarantined or skipped)");
        }
        skip
    })
    .iter()
    .any(|h| hash.starts_with(h.as_str()))
}

/// Adds the compute pipelines of a submission that lost the device to the
/// quarantine, when they are few enough to blame.
fn quarantine(hashes: &[String]) {
    if hashes.is_empty() || hashes.len() > 4 {
        return;
    }
    use std::io::Write;
    let added = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(quarantine_file())
        .and_then(|mut f| hashes.iter().try_for_each(|h| writeln!(f, "{h}")));
    match added {
        Ok(()) => {
            tracing::error!(?hashes, file = %quarantine_file().display(), "quarantined: the next run leaves these compute pipelines out")
        }
        Err(e) => tracing::warn!("the quarantine could not be written ({e})"),
    }
}

/// Set once the device is lost: nothing more is recorded.
static LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The commands of `lists`, in order, taken now (the title may reset its
/// lists before a held submission runs).
pub(crate) fn commands_of(lists: &[This]) -> Vec<Cmd> {
    lists
        .iter()
        .flat_map(|&l| crate::list::commands(l))
        .collect()
}

/// Runs a submission's commands ([`commands_of`]).
pub(crate) fn run_commands(cmds: Vec<Cmd>) {
    let Some(exec) = exec() else { return };
    if cmds.is_empty() {
        return;
    }
    if LOST.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut exec = exec.lock().unwrap_or_else(|e| e.into_inner());
    exec.ran.clear();
    exec.last.clear();
    if let Err(e) = exec.run(&cmds) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        let ran = exec.ran.clone();
        let submission = exec.stats.submissions;
        ONCE.call_once(|| {
            tracing::error!(
                submission,
                compute_pipelines = ?ran,
                "a Vulkan submission failed ({e:?}); the compute pipelines it dispatched (by shader hash; VICTORY_VK_DISPATCH_SKIP leaves some out, VICTORY_VK_DISPATCH=0 all)"
            )
        });
        if e == vk::Result::ERROR_DEVICE_LOST
            && !LOST.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            tracing::error!(last_dispatches = ?exec.last, "what the failing submission's last dispatches were given");
            match exec.gpu.fault_report() {
                Some((description, addresses)) => {
                    let memory = exec.memory.as_ref();
                    let faults: Vec<String> = addresses
                        .iter()
                        .map(|&(kind, at, precision)| {
                            let title = memory.and_then(|m| m.title_address_of(at));
                            format!(
                                "{kind:?} at {at:#x} (+-{precision:#x}) = {}",
                                title.map_or("no title memory import".to_owned(), |t| format!(
                                    "title {t:#x}"
                                ))
                            )
                        })
                        .collect();
                    tracing::error!(description, ?faults, "the device's fault report");
                }
                None => tracing::error!(
                    "no fault report from the device (VK_EXT_device_fault not offered)"
                ),
            }
            if let Some(memory) = exec.memory.as_ref() {
                let windows: Vec<String> = memory
                    .windows()
                    .iter()
                    .map(|(b, l, d)| format!("title {b:#x}+{l:#x} at card {d:#x}"))
                    .collect();
                tracing::error!(imports = ?windows, "title memory imported at the time");
            }
            quarantine(&exec.ran);
        }
    }
}

/// What the window should show for a present of `resource`: its image, if
/// the title's work has made one, with its size and format.
pub(crate) fn presented(resource: This) -> Option<(vk::Image, vk::Extent2D, vk::Format)> {
    presented_from(&exec()?.lock().unwrap_or_else(|e| e.into_inner()), resource)
}

/// What has written the image of `resource` so far: clears, draws (as a
/// target), copies and uploads, and the last draw; `None` without an image.
pub(crate) fn writes_to(resource: This) -> Option<([u64; 3], String)> {
    exec()?
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .images
        .get(&(resource as usize))
        .map(|i| (i.writes, i.last_draw.clone()))
}

/// What the image of `resource` holds now, read back: how many of its
/// pixels (first mip, first slice) are not all zero, and the centre
/// pixel's bytes; `None` without a colour image of four bytes a texel.
pub(crate) fn probe(resource: This) -> Option<(u64, [u8; 4])> {
    let exec = exec()?.lock().unwrap_or_else(|e| e.into_inner());
    let (nonzero, _, centre) = probe_image(&exec, resource as usize)?;
    Some((nonzero, centre.get(..4)?.try_into().ok()?))
}

/// The first mip and slice of the colour image of `key`, read back: texels
/// that are not all zero, all texels, and the centre texel's bytes; `None`
/// for images that cannot be read so (compressed, multisampled, depth).
fn probe_image(exec: &Exec, key: usize) -> Option<(u64, u64, Vec<u8>)> {
    // `VICTORY_VK_PROBE=0`: no read backs (each waits for the card).
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("VICTORY_VK_PROBE").is_some_and(|v| v == "0")) {
        return None;
    }
    let gpu = exec.gpu;
    let image = exec
        .images
        .get(&key)
        .filter(|i| i.ready && i.aspect == vk::ImageAspectFlags::COLOR && i.desc.samples <= 1)?;
    let texel = texel_bytes(image.format) as usize;
    if texel == 0 || is_compressed(image.format) {
        return None;
    }
    let (handle, width, height) = (image.handle(), image.extent.width, image.extent.height);
    let bytes = u64::from(width) * u64::from(height) * texel as u64;
    let out = exec
        .allocator
        .create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            Location::Readback,
        )
        .ok()?;
    let mut c = gpu.create_command_context().ok()?;
    let region = vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });
    // SAFETY: recording; the image is in GENERAL, the buffer holds it.
    unsafe {
        gpu.device.cmd_copy_image_to_buffer(
            c.buffer,
            handle,
            vk::ImageLayout::GENERAL,
            out.buffer,
            &[region],
        );
        c.end().ok()?;
    }
    gpu.submit_command_buffers(&[c.buffer]).ok()?;
    let mut pixels = vec![0u8; bytes as usize];
    out.read(0, &mut pixels).ok()?;
    let nonzero = pixels
        .chunks_exact(texel)
        .filter(|p| p.iter().any(|&b| b != 0))
        .count() as u64;
    let centre = ((height / 2) as usize * width as usize + (width / 2) as usize) * texel;
    Some((
        nonzero,
        u64::from(width) * u64::from(height),
        pixels[centre..centre + texel].to_vec(),
    ))
}

/// Whether `format` is block compressed.
fn is_compressed(format: vk::Format) -> bool {
    (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw())
        .contains(&format.as_raw())
}

/// What ran since the last call, by kind; what was skipped, by kind and
/// reason, with a few described; the targets draws rendered to (formats,
/// sizes, depth), most used first.
pub(crate) fn work_report() -> Vec<String> {
    let Some(exec) = exec() else {
        return Vec::new();
    };
    let mut exec = exec.lock().unwrap_or_else(|e| e.into_inner());
    let t = std::mem::take(&mut exec.tally);
    // The card's memory the images hold, by kind (MiB, images).
    let mut kinds: std::collections::BTreeMap<&'static str, (u64, u64)> =
        std::collections::BTreeMap::new();
    for (&k, i) in &exec.images {
        let kind = if i.desc.flags & (vk_resource::FLAG_RENDER_TARGET | vk_resource::FLAG_DEPTH_STENCIL) != 0 {
            "targets"
        } else if i.desc.flags & vk_resource::FLAG_UNORDERED != 0 {
            "unordered access"
        } else if crate::resource::is_placed_texture(k) {
            "placed textures"
        } else {
            "textures"
        };
        let e = kinds.entry(kind).or_default();
        e.0 += i.image.allocation.size;
        e.1 += 1;
    }
    let memory: Vec<String> = kinds
        .iter()
        .map(|(k, (bytes, n))| format!("{k} {} MiB in {n}", bytes >> 20))
        .collect();
    let mut lines = vec![
        format!("run: {:?}", t.run),
        format!("image memory: {}", memory.join(", ")),
        format!(
            "device memory (on the card?, MiB allocated, MiB used): {:?}; title memory imported {} MiB",
            exec.allocator.usage(),
            exec.memory.as_ref().map_or(0, |m| m.imported_bytes() >> 20)
        ),
        format!("skipped: {:?}", t.skipped),
        format!(
            "images: {} (textures in placed memory: {} seen, {} freed unused since the start), refused {}, waiting for memory {}",
            exec.images.len(),
            crate::resource::placed_textures(),
            exec.evicted,
            exec.refused.len(),
            exec.starved.len()
        ),
    ];
    let mut targets: Vec<(String, u64)> = t.targets.into_iter().collect();
    targets.sort_by_key(|x| std::cmp::Reverse(x.1));
    lines.extend(
        targets
            .into_iter()
            .take(8)
            .map(|(what, n)| format!("{n} draws to {what}")),
    );
    lines.extend(t.samples);
    lines
}

/// The images draws rendered to since the last call, most drawn first (at
/// most 16): size, format, draws, the last draw's pipeline, and what the
/// image holds (texels not all zero of all, the centre texel), for the log.
pub(crate) fn targets_report() -> Vec<String> {
    let Some(exec) = exec() else {
        return Vec::new();
    };
    let mut exec = exec.lock().unwrap_or_else(|e| e.into_inner());
    let mut drawn: Vec<(usize, u64)> = std::mem::take(&mut exec.drawn_since).into_iter().collect();
    drawn.sort_by_key(|d| std::cmp::Reverse(d.1));
    drawn
        .into_iter()
        .take(16)
        .filter_map(|(key, draws)| {
            let i = exec.images.get(&key)?;
            let pipeline = i.last_draw.split(' ').next().unwrap_or("").to_owned();
            let line = format!(
                "{:#x} {}x{} {:?}: {draws} draws, last {pipeline}",
                key, i.extent.width, i.extent.height, i.format
            );
            let mut line = match probe_image(&exec, key) {
                Some((nonzero, all, centre)) => {
                    format!("{line}; {nonzero} of {all} texels not zero, centre {centre:?}")
                }
                None => line,
            };
            // What the last draw read: each table's first slot, and the
            // texture there (its image, and what that holds).
            for (slot, summary, resource) in &i.last_sources {
                line.push_str(&format!("; reads slot {slot}: {summary}"));
                if let Some(r) = resource {
                    match exec.images.get(r) {
                        Some(t) => {
                            line.push_str(&format!(
                                " = image {}x{} {:?} uploads looked {}",
                                t.extent.width,
                                t.extent.height,
                                t.format,
                                t.content.is_some()
                            ));
                            if let Some((nonzero, all, _)) = probe_image(&exec, *r) {
                                line.push_str(&format!(", {nonzero} of {all} texels not zero"));
                            }
                        }
                        None => line.push_str(&format!(
                            " = no image{}",
                            exec.refused
                                .get(r)
                                .map_or(String::new(), |(_, why)| format!(" ({why})"))
                        )),
                    }
                }
            }
            Some(line)
        })
        .collect()
}

fn presented_from(exec: &Exec, resource: This) -> Option<(vk::Image, vk::Extent2D, vk::Format)> {
    let image = exec
        .images
        .get(&(resource as usize))
        .filter(|i| i.ready && i.aspect == vk::ImageAspectFlags::COLOR && i.desc.samples <= 1)?;
    Some((
        image.handle(),
        vk::Extent2D {
            width: image.extent.width,
            height: image.extent.height,
        },
        image.format,
    ))
}

/// View heap slots looked at again per submission (the whole heap of a
/// million slots every 16 submissions).
const SWEEP_SLOTS: u32 = 1 << 16;

/// Slots from a descriptor table's start looked at before a draw or
/// dispatch that reads the table (the tables' lengths are not known here).
const TABLE_WINDOW: u32 = 64;

/// Brings up to date the heap slots the descriptor tables of `hosts` point
/// at (from `roots`): see [`Bindings::refresh`].
fn refresh_tables(
    bindings: &mut Bindings,
    memory: &mut TitleMemory,
    images: &mut dyn Images,
    hosts: &[&victory_shader::emit::HostShader],
    roots: &HashMap<u32, Root>,
    heaps: &[usize],
) {
    let mut seen: Vec<u64> = Vec::new();
    for u in hosts.iter().flat_map(|h| h.user_data.iter()) {
        if !matches!(u.root, victory_shader::RootType::Table) {
            continue;
        }
        let Some(table) = roots
            .get(&u32::from(u.slot))
            .map(|r| r.table)
            .filter(|&t| t != 0)
        else {
            continue;
        };
        if seen.contains(&table) {
            continue;
        }
        seen.push(table);
        let Some(heap) = heaps
            .iter()
            .filter_map(|&h| crate::descriptor::visible_heap(h))
            .find(|h| {
                let step = if h.samplers { 16 } else { 32 };
                (h.start..h.start + u64::from(h.count) * step).contains(&table)
            })
        else {
            continue;
        };
        let step = if heap.samplers { 16 } else { 32 };
        bindings.refresh(
            heap.samplers,
            ((table - heap.start) / step) as u32,
            TABLE_WINDOW,
            memory,
            images,
        );
    }
}

/// The user data of `host`: each dword from the root argument that fills it.
fn user_words(
    host: &victory_shader::emit::HostShader,
    roots: &HashMap<u32, Root>,
    heaps: &[usize],
    view_heap: Option<&crate::descriptor::VisibleHeap>,
    views: u32,
) -> Vec<u32> {
    use victory_shader::RootType;
    let mut user = vec![0u32; host.user_data_dwords() as usize];
    for u in &host.user_data {
        let Some(at) = user.get_mut(u.index as usize) else {
            continue;
        };
        let root = roots.get(&u32::from(u.slot));
        *at = match u.root {
            RootType::Constants => root
                .and_then(|r| r.constants.get(u.dword as usize))
                .copied()
                .unwrap_or(0),
            // A table outside the bound heaps reads slot 0, never past the arrays.
            RootType::Table => root.map_or(0, |r| {
                let bound = heaps
                    .iter()
                    .filter_map(|&h| crate::descriptor::visible_heap(h))
                    .find(|h| {
                        let step = if h.samplers { 16 } else { 32 };
                        (h.start..h.start + u64::from(h.count) * step).contains(&r.table)
                    });
                bound.map_or(0, |h| (r.table - h.start) as u32)
            }),
            RootType::Descriptor => root.map_or(0, |r| (r.address >> (32 * u.dword.min(1))) as u32),
            RootType::Other(kind) => host_word(kind, root, u.dword, view_heap, views),
            _ => 0,
        };
    }
    user
}

/// Root views `host` reads through a view that begins on 16 bytes, adding
/// the difference (`USER_VIEW_BIAS`).
fn biased_slots(host: &victory_shader::emit::HostShader) -> Vec<u8> {
    host.user_data
        .iter()
        .filter(|u| u.root == victory_shader::RootType::Other(USER_VIEW_BIAS))
        .map(|u| u.slot)
        .collect()
}

std::thread_local! {
    /// The root views the last [`root_set`] could not find in title memory:
    /// root parameter and address (for the log).
    static LAST_MISSING: std::cell::RefCell<Vec<(u32, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Set 0 of a pipeline of `plan` (`layout`): the root views `input` names,
/// over imported title memory, from `roots`; `None` if the pool is full.
#[allow(clippy::too_many_arguments)]
fn root_set(
    gpu: &Gpu,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    plan: &crate::vk_root::Plan,
    input: &crate::vk_root::HostRootInput<'_>,
    biased: &[u8],
    roots: &HashMap<u32, Root>,
    memory: &mut TitleMemory,
    bindings: &Bindings,
) -> Option<vk::DescriptorSet> {
    let device = &gpu.device;
    LAST_MISSING.with(|l| l.borrow_mut().clear());
    let layouts = [layout];
    // SAFETY: the pool is ours; reset after the submission.
    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )
    }
    .ok()?[0];
    let (_, root_bindings) = crate::vk_root::host_root(
        input,
        victory_shader::emit::USER_DATA_SPACE,
        victory_shader::emit::ROOT_CBV_SPACE,
        crate::vk_root::Visibility::All,
    );
    let mapped = crate::vk_root::map_bindings(plan, &root_bindings);
    let mut infos = Vec::new();
    // SAFETY: a plain query.
    let limits = unsafe {
        gpu.instance
            .get_physical_device_properties(gpu.physical_device)
    }
    .limits;
    let align = |uniform: bool| {
        if uniform {
            limits.min_uniform_buffer_offset_alignment
        } else {
            limits.min_storage_buffer_offset_alignment
        }
        .max(1)
    };
    let null = vk::DescriptorBufferInfo {
        buffer: vk::Buffer::null(),
        offset: 0,
        range: vk::WHOLE_SIZE,
    };
    for m in &mapped {
        let crate::vk_root::Place::Descriptor { set: 0, binding } = m.place else {
            continue;
        };
        let uniform = m.class == crate::vk_root::RangeKind::Cbv;
        let srv = m.class == crate::vk_root::RangeKind::Srv;
        // Ours, not the title's: the strides table.
        if srv
            && (m.register == u32::from(SLOT_STRIDES)
                || m.register == u32::from(SLOT_TABLE_STRIDES))
        {
            match bindings.strides() {
                Some((buffer, range)) => infos.push((
                    binding,
                    false,
                    vk::DescriptorBufferInfo {
                        buffer,
                        offset: 0,
                        range,
                    },
                )),
                None if gpu.null_descriptors => infos.push((binding, false, null)),
                None => {}
            }
            continue;
        }
        let address = roots.get(&m.register).map_or(0, |r| r.address);
        let bias = if !uniform && biased.contains(&(m.register as u8)) {
            address & 15
        } else {
            0
        };
        let info = match memory.buffer(address - bias, 16) {
            Some((b, offset, available)) if offset % align(uniform) == 0 => {
                vk::DescriptorBufferInfo {
                    buffer: b,
                    offset,
                    range: available.min(if uniform {
                        65536
                    } else {
                        u64::from(limits.max_storage_buffer_range)
                    }),
                }
            }
            Some(_) => {
                once_misaligned(address, uniform);
                if gpu.null_descriptors { null } else { continue }
            }
            None => {
                // Not title memory (or no address): the view reads zeros.
                LAST_MISSING.with(|l| l.borrow_mut().push((m.register, address)));
                if gpu.null_descriptors { null } else { continue }
            }
        };
        infos.push((binding, uniform, info));
    }
    let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
        .iter()
        .map(|(binding, uniform, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(*binding)
                .descriptor_type(if *uniform {
                    vk::DescriptorType::UNIFORM_BUFFER
                } else {
                    vk::DescriptorType::STORAGE_BUFFER
                })
                .buffer_info(std::slice::from_ref(info))
        })
        .collect();
    // SAFETY: a fresh set; the buffers are alive.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Some(set)
}

/// Submissions between two looks at a texture's title memory (streamed
/// pages, movie frames and glyph atlases change it).
const RELOOK: u64 = 32;
/// Looks a hot image stays the same before it is looked at only when due.
const COOL: u32 = 64;
/// Looks every submission a texture gets after its first upload before it
/// cools ([`COOL`]).
const FRESH_LOOKS: u32 = 8;

/// Bytes of texture memory looked at again per submission, at most (one
/// texture larger than that alone).
const RELOOK_BYTES: u64 = 64 << 20;

/// Orders all the work recorded before against all the work after: every
/// write before is done and visible to every access after.
fn full_barrier(device: &ash::Device, buffer: vk::CommandBuffer) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: recording, outside a render scope.
    unsafe {
        device.cmd_pipeline_barrier2(
            buffer,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        )
    };
}

/// `D3D_PRIMITIVE_TOPOLOGY` as a Vulkan topology.
fn topology(d3d: u32) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as T;
    match d3d {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        5 => T::TRIANGLE_STRIP,
        10 => T::LINE_LIST_WITH_ADJACENCY,
        11 => T::LINE_STRIP_WITH_ADJACENCY,
        12 => T::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        33..=64 => T::PATCH_LIST,
        _ => T::TRIANGLE_LIST,
    }
}

/// A user-data dword the host computes (`RootType::Other(kind)`), from the
/// root argument of its slot.
fn host_word(
    kind: u32,
    root: Option<&Root>,
    dword: u32,
    view_heap: Option<&crate::descriptor::VisibleHeap>,
    views: u32,
) -> u32 {
    use victory_shader::emit::{
        USER_DISPATCH_THREADS_X, USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS,
    };
    let half = |v: u64, high: bool| if high { (v >> 32) as u32 } else { v as u32 };
    match kind {
        // shortcut: no copies of title memory by address yet; the copies'
        // base is the last slot of the arrays, null unless the heap fills
        // them all (accesses read zeros).
        USER_MEMORY_BASE => views.saturating_sub(1),
        // All of every group.
        USER_DISPATCH_THREADS_X => 0,
        USER_VIEW_BIAS => root.map_or(0, |r| (r.address & 15) as u32),
        k if k == USER_ROOT_ADDRESS || k == USER_ROOT_ADDRESS + 1 => {
            root.map_or(0, |r| half(r.address, k != USER_ROOT_ADDRESS))
        }
        k if k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1 => {
            let Some(r) = root else { return 0 };
            if r.table == 0 || view_heap.is_none() {
                return 0;
            }
            let address = crate::descriptor::view(r.table + u64::from(dword) * 4)
                .and_then(|v| crate::vk_bind::view_address(&v))
                .unwrap_or(0);
            half(address, k != USER_VIEW_ADDRESS)
        }
        _ => {
            static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if !said.contains(&kind) {
                said.push(kind);
                tracing::warn!(
                    kind = format_args!("{kind:#x}"),
                    "a shader reads a host value the Vulkan path does not know: 0"
                );
            }
            0
        }
    }
}

/// Says (a few times) that a root view's address is not aligned for a
/// Vulkan buffer descriptor.
fn once_misaligned(address: u64, uniform: bool) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            uniform,
            "a root view is not aligned for Vulkan: bound null"
        );
    }
}

/// Bytes per texel (per block for compressed formats) of `format`, for
/// telling size classes apart; 0 if not known.
fn texel_bytes(format: vk::Format) -> u32 {
    use vk::Format as F;
    match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_SFLOAT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::D16_UNORM
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::B4G4R4A4_UNORM_PACK16 => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_SINT
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R32_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::D32_SFLOAT
        | F::D24_UNORM_S8_UINT => 4,
        F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R32G32_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::D32_SFLOAT_S8_UINT
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => 8,
        F::R32G32B32_SFLOAT | F::R32G32B32_UINT | F::R32G32B32_SINT => 12,
        F::R32G32B32A32_SFLOAT
        | F::R32G32B32A32_UINT
        | F::R32G32B32A32_SINT
        | F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => 16,
        _ => 0,
    }
}

impl Images for Exec {
    fn take_stale(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.stale)
    }

    fn view_of(
        &mut self,
        resource: usize,
        format: u32,
        shape: crate::vk_bind::Shape,
        storage: bool,
    ) -> Option<vk::ImageView> {
        use crate::vk_bind::Dim;
        use vk::ImageViewType as T;
        let gpu = self.gpu;
        let (handle, own_format, all_mips, depth, layers, own_aspect, ready, flags, desc) = {
            let i = self.image(resource as This)?;
            (
                i.handle(),
                i.format,
                i.mips,
                i.extent.depth,
                i.layers,
                i.aspect,
                i.ready,
                i.desc.flags,
                i.desc,
            )
        };
        // The view's dimension, as the shader declares it, must fit the
        // image: one that does not is a null descriptor (reads zeros).
        let (one_d, three_d, multisampled) =
            (desc.dimension == 2, desc.dimension == 4, desc.samples > 1);
        let cube = desc.dimension == 3 && layers >= 6 && !multisampled;
        let view_type = match shape.dim {
            None if three_d => T::TYPE_3D,
            None if one_d => {
                if layers > 1 {
                    T::TYPE_1D_ARRAY
                } else {
                    T::TYPE_1D
                }
            }
            None => {
                if layers > 1 {
                    T::TYPE_2D_ARRAY
                } else {
                    T::TYPE_2D
                }
            }
            Some(Dim::D1) if one_d => T::TYPE_1D,
            Some(Dim::D1Array) if one_d => T::TYPE_1D_ARRAY,
            Some(Dim::D2) if !one_d && !three_d && !multisampled => T::TYPE_2D,
            Some(Dim::D2Array) if !one_d && !three_d && !multisampled => T::TYPE_2D_ARRAY,
            Some(Dim::D2Ms) if multisampled => T::TYPE_2D,
            Some(Dim::D2MsArray) if multisampled => T::TYPE_2D_ARRAY,
            Some(Dim::D3) if three_d => T::TYPE_3D,
            Some(Dim::Cube) if cube && !storage => T::CUBE,
            Some(Dim::CubeArray) if cube && !storage => T::CUBE_ARRAY,
            _ => return None,
        };
        let layer = if three_d { 0 } else { shape.layer };
        if layer >= layers {
            return None;
        }
        let layer_count = match view_type {
            T::TYPE_3D => 1,
            T::TYPE_1D | T::TYPE_2D => 1,
            T::CUBE => 6,
            T::CUBE_ARRAY => (shape.layers.min(layers - layer).max(6) / 6) * 6,
            _ => shape.layers.min(layers - layer).max(1),
        };
        if layer + layer_count > layers {
            return None;
        }
        let (mip, mips) = (shape.mip, shape.mips);
        // A view's format must be of the image's size class: another is the
        // image's own.
        // Depth and stencil images are viewed in their own format.
        let format = match vk_resource::format(format) {
            Some(f)
                if format != 0
                    && own_aspect == vk::ImageAspectFlags::COLOR
                    && texel_bytes(f) == texel_bytes(own_format) =>
            {
                f
            }
            _ => own_format,
        };
        // Storage needs the unordered-access flag (the image's usage) and a
        // format that can be a storage image; sampling, no deny-shader flag.
        if storage {
            if flags & vk_resource::FLAG_UNORDERED == 0 {
                return None;
            }
            // SAFETY: a plain query.
            let features = unsafe {
                gpu.instance
                    .get_physical_device_format_properties(gpu.physical_device, format)
            }
            .optimal_tiling_features;
            if !features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                return None;
            }
        } else if flags & vk_resource::FLAG_DENY_SHADER != 0 {
            return None;
        }
        let mip = mip.min(all_mips - 1);
        let mips = mips.min(all_mips - mip).max(1);
        let mips = if multisampled { 1 } else { mips };
        let shape = crate::vk_bind::Shape {
            dim: shape.dim,
            mip,
            mips,
            layer,
            layers: layer_count,
        };
        let key = (
            ash::vk::Handle::as_raw(handle) as usize | usize::from(storage) << 63,
            format,
            mip,
            mips,
            Some(shape),
        );
        if let Some(&v) = self.views.get(&key) {
            return Some(v);
        }
        let _ = depth;
        // Depth and stencil images are read through their depth.
        let aspect = if own_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            own_aspect
        };
        let info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(view_type)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(mip)
                    .level_count(mips)
                    .base_array_layer(layer)
                    .layer_count(layer_count),
            );
        let needs_prepare = !ready;
        // SAFETY: plain creation over our image.
        let view = unsafe { gpu.device.create_image_view(&info, None) }.ok()?;
        if needs_prepare {
            // A texture read before anything wrote it: moved to GENERAL (and
            // zeroed) with the uploads, ahead of the submission's commands.
            if self.uploads.is_none()
                && let Ok(c) = gpu.create_command_context()
            {
                self.uploads = Some((c, Vec::new()));
            }
            if let (Some((c, _)), Some(image)) = (self.uploads.as_ref(), self.images.get_mut(&resource)) {
                Exec::prepare(&gpu.device, c.buffer, image);
            }
        }
        self.views.insert(key, view);
        Some(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A console program that writes 7 through a descriptor table, its
    /// table's UAV a buffer of title memory in a shader-visible heap, run as
    /// a recorded dispatch: the translator, dxil-spirv, the heap's slot
    /// encoded from the title's view, the table's offset in the user data,
    /// the buffer imported, and the card's 7s read in title memory.
    #[test]
    fn a_recorded_dispatch_writes_title_memory_through_the_heap() {
        use victory_shader::emit::spirv::Api;
        use victory_shader::native::{ComputeIo, NativeProgram, RootParam, StageIo};
        use victory_shader::{
            Container, HwStage, ResourceType, RootType, UsedResource, io, ir, resource, structure,
        };

        let Some(gpu) = Gpu::headless() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let Ok(api) = Api::load() else {
            eprintln!("no dxil-spirv; skipped");
            return;
        };
        let mut exec = Exec::new(gpu);
        if exec.memory.is_none() || exec.bindings.is_none() {
            eprintln!("no host import or heap sets; skipped");
            return;
        }
        // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0; v_mov_b32 v1, 7;
        // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen; s_endpgm
        let words = [
            0xBE81_0380u32,
            0xF408_0200,
            0xFA00_0000,
            0x7E02_0287,
            0x3406_0082,
            0xE070_1000,
            0x8002_0103,
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let mut container = b"DXBC".to_vec();
        container.extend([0u8; 16]);
        container.extend(1u32.to_le_bytes());
        container.extend(32u32.to_le_bytes());
        container.extend(0u32.to_le_bytes());
        let c = Container::parse(&container).unwrap();
        let shader = std::sync::Arc::new(
            victory_shader::emit::emit(&c, &native, &p, &st, &io, &res).unwrap(),
        );
        // SAFETY: a plain query.
        let limits = unsafe {
            gpu.instance
                .get_physical_device_properties(gpu.physical_device)
        }
        .limits;
        let made = gpu
            .create_compute_from_host_shader(
                &api,
                &shader,
                false,
                limits.max_push_constants_size,
                crate::vk_heap::layouts(gpu),
            )
            .unwrap_or_else(|e| panic!("{e}"));
        // View heap indices are clamped to the arrays' last (null) element.
        let views = crate::vk_heap::layouts(gpu).unwrap().views;
        assert_eq!(victory_shader::emit::view_heap_limit(), views - 1);
        let pipeline = 0x5eed_0001usize;
        crate::vk_title::register(
            pipeline,
            crate::vk_title::Compute {
                pipeline: made,
                host: shader.clone(),
                hash: "test".into(),
            },
        );

        // The UAV: 64 words of title memory, raw, in slot 3 of a visible heap.
        let buffer = crate::resource::test_buffer(4096);
        let heap = crate::descriptor::test_visible_heap(16);
        let heap_start = crate::descriptor::visible_heap(heap as usize)
            .unwrap()
            .start;
        let slot = heap_start + 3 * 32;
        // R32_TYPELESS, buffer, first 0, 64 elements, stride 0, no counter, raw.
        let desc: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(std::ptr::null(), buffer, std::ptr::null(), &desc, slot);

        exec.run(&[
            Cmd::Heaps(vec![heap as usize]),
            Cmd::Pipeline(pipeline),
            Cmd::Table {
                compute: true,
                slot: 0,
                handle: slot,
            },
            Cmd::Dispatch { x: 1, y: 1, z: 1 },
        ])
        .unwrap();
        assert_eq!(exec.stats.dispatched, 1);
        let (data, _) = crate::resource::buffer_bytes(buffer).unwrap();
        // SAFETY: the buffer's first 64 words; the card is done (waited for).
        let written: Vec<u32> = (0..64)
            .map(|i| unsafe { (data as *const u32).add(i).read_volatile() })
            .collect();
        assert_eq!(written, vec![7; 64]);

        // The descriptor copied as plain memory into slot 5 (no call says
        // so), after the heap was taken in: the table there still reaches
        // the buffer.
        // SAFETY: both slots lie in the heap; the buffer's 64 words.
        unsafe {
            std::ptr::copy_nonoverlapping(slot as *const u8, (heap_start + 5 * 32) as *mut u8, 32);
            std::ptr::write_bytes(data, 0, 256);
        }
        exec.run(&[
            Cmd::Heaps(vec![heap as usize]),
            Cmd::Pipeline(pipeline),
            Cmd::Table {
                compute: true,
                slot: 0,
                handle: heap_start + 5 * 32,
            },
            Cmd::Dispatch { x: 1, y: 1, z: 1 },
        ])
        .unwrap();
        // SAFETY: as above.
        let written: Vec<u32> = (0..64)
            .map(|i| unsafe { (data as *const u32).add(i).read_volatile() })
            .collect();
        assert_eq!(written, vec![7; 64]);

        // The same as an indirect dispatch (ExecuteIndirect): its arguments,
        // one group each way, in title memory.
        let args = crate::resource::test_buffer(4096);
        let args_at = crate::resource::buffer_bytes(args).unwrap().0;
        // SAFETY: inside both buffers.
        unsafe {
            std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr().cast::<u8>(), args_at, 12);
            std::ptr::write_bytes(data, 0, 256);
        }
        exec.run(&[
            Cmd::Heaps(vec![heap as usize]),
            Cmd::Pipeline(pipeline),
            Cmd::Table {
                compute: true,
                slot: 0,
                handle: heap_start + 5 * 32,
            },
            Cmd::Indirect {
                kind: 2,
                address: args_at as u64,
                stride: 12,
                max: 1,
                count: None,
            },
        ])
        .unwrap();
        // SAFETY: as above.
        let written: Vec<u32> = (0..64)
            .map(|i| unsafe { (data as *const u32).add(i).read_volatile() })
            .collect();
        assert_eq!(written, vec![7; 64]);

        // Copied into slot 9, which no table points at: the sweep sees it.
        // SAFETY: both slots lie in the heap.
        unsafe {
            std::ptr::copy_nonoverlapping(slot as *const u8, (heap_start + 9 * 32) as *mut u8, 32)
        };
        let (mut memory, mut bindings) =
            (exec.memory.take().unwrap(), exec.bindings.take().unwrap());
        let before = bindings.refreshed;
        bindings.sweep(SWEEP_SLOTS, &mut memory, &mut exec);
        assert_eq!(bindings.refreshed, before + 1);
        exec.memory = Some(memory);
        exec.bindings = Some(bindings);
    }

    /// The translated program of `stage` with `io` that only ends (`s_endpgm`).
    fn empty_program(
        stage: victory_shader::HwStage,
        io: victory_shader::native::StageIo,
    ) -> std::sync::Arc<victory_shader::emit::HostShader> {
        use victory_shader::native::NativeProgram;
        use victory_shader::{Container, ir, resource, structure};
        let native = NativeProgram {
            stage,
            wave64: false,
            vgprs: 1,
            layout: vec![],
            used: vec![],
            io,
            code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = victory_shader::io::raise(&p, &native).unwrap();
        let mut container = b"DXBC".to_vec();
        container.extend([0u8; 16]);
        container.extend(1u32.to_le_bytes());
        container.extend(32u32.to_le_bytes());
        container.extend(0u32.to_le_bytes());
        let c = Container::parse(&container).unwrap();
        std::sync::Arc::new(victory_shader::emit::emit(&c, &native, &p, &st, &io, &res).unwrap())
    }

    /// A graphics pipeline of console vertex and pixel programs, made as
    /// the title's are, draws into a title render target: the render scope,
    /// the pipeline for the target's format, the root sets, the draw.
    #[test]
    fn a_recorded_draw_runs_in_a_render_scope() {
        use victory_shader::HwStage;
        use victory_shader::emit::spirv::Api;
        use victory_shader::native::StageIo;
        let Some(gpu) = Gpu::headless() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let Ok(api) = Api::load() else {
            eprintln!("no dxil-spirv; skipped");
            return;
        };
        let mut exec = Exec::new(gpu);
        if exec.memory.is_none() || exec.bindings.is_none() {
            eprintln!("no host import or heap sets; skipped");
            return;
        }
        let vs = empty_program(
            HwStage::Vs,
            StageIo::Vs {
                inputs: vec![],
                outputs: vec![],
            },
        );
        let ps = empty_program(
            HwStage::Ps,
            StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
        );
        let state = crate::pipeline::GraphicsState {
            targets: vec![28],
            depth: [0; 14],
            ..Default::default()
        };
        // SAFETY: a plain query.
        let limits = unsafe {
            gpu.instance
                .get_physical_device_properties(gpu.physical_device)
        }
        .limits;
        let made = crate::vk_title::make_graphics(
            gpu,
            &api,
            &[vs, ps],
            std::sync::Arc::new(state),
            crate::vk_heap::layouts(gpu),
            limits.max_push_constants_size,
            "test-graphics",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let pipeline = 0x5eed_0002usize;
        crate::vk_title::register_graphics(pipeline, made);

        let texture = crate::resource::test_texture(4, 4, 28, vk_resource::FLAG_RENDER_TARGET);
        let mut slot = vec![0u8; 128];
        crate::descriptor::create_rtv(
            std::ptr::null(),
            texture,
            std::ptr::null(),
            slot.as_mut_ptr() as u64,
        );
        let handle = slot.as_ptr() as u64;
        let draw = Cmd::Draw {
            vertices: 3,
            instances: 1,
            first: 0,
            first_instance: 0,
        };
        exec.run(&[
            Cmd::ClearRtv {
                handle,
                color: [0.0, 0.0, 1.0, 1.0],
            },
            Cmd::Targets {
                rtvs: vec![handle],
                dsv: 0,
            },
            Cmd::Pipeline(pipeline),
            Cmd::Viewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            Cmd::Scissors(vec![[0, 0, 4, 4]]),
            Cmd::Topology(4),
            Cmd::BlendFactor([0.5; 4]),
            Cmd::StencilRef(3),
            Cmd::DepthBounds(0.0, 1.0),
            draw.clone(),
            draw,
            Cmd::Barrier,
        ])
        .unwrap();
        assert_eq!((exec.stats.drawn, exec.stats.not_run), (2, 0));
    }

    /// A texture the title wrote in its memory, in the console's tiled
    /// layout, reaches its Vulkan image detiled; writing the memory again
    /// is seen at the next look, an unchanged memory is not uploaded again.
    #[test]
    fn title_texture_memory_is_detiled_into_the_image() {
        let Some(gpu) = Gpu::headless() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut exec = Exec::new(gpu);
        // 64x64 R8G8B8A8_UNORM, sampled only (standard 4 KiB swizzle).
        let texture = crate::resource::test_texture(64, 64, 28, 0);
        let (data, desc) = crate::resource::texture_memory(texture).unwrap();
        let layout = crate::resource::texture_layout(&desc).unwrap();
        let plane = &layout.planes[0].layout;
        let picture = |seed: u8| -> Vec<u8> {
            (0..64 * 64 * 4)
                .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
                .collect()
        };
        let write = |linear: &[u8]| {
            // SAFETY: the texture's committed memory is its layout's size.
            let tiled =
                unsafe { std::slice::from_raw_parts_mut(data.cast_mut(), plane.size as usize) };
            plane
                .tile(tiled, 0, 0, linear, 64 * 4, 64 * 64 * 4)
                .unwrap();
        };
        let read = |exec: &mut Exec| -> Vec<u8> {
            // The uploads recorded so far, submitted (as a run does).
            if let Some((c, _staged)) = exec.take_uploads() {
                gpu.submit_command_buffers(&[c.buffer]).unwrap();
            }
            let image = exec.images.get(&(texture as usize)).unwrap();
            let out = exec
                .allocator
                .create_buffer(
                    64 * 64 * 4,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    Location::Readback,
                )
                .unwrap();
            let mut commands = gpu.create_command_context().unwrap();
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: 64,
                    height: 64,
                    depth: 1,
                });
            // SAFETY: recording; the image is in GENERAL and done.
            unsafe {
                gpu.device.cmd_copy_image_to_buffer(
                    commands.buffer,
                    image.handle(),
                    vk::ImageLayout::GENERAL,
                    out.buffer,
                    &[region],
                );
                commands.end().unwrap();
            }
            gpu.submit_command_buffers(&[commands.buffer]).unwrap();
            let mut pixels = vec![0u8; 64 * 64 * 4];
            out.read(0, &mut pixels).unwrap();
            pixels
        };
        write(&picture(1));
        assert!(exec.image(texture).is_some());
        assert_eq!(exec.stats.uploads, 1);
        assert_eq!(read(&mut exec), picture(1));
        // Unchanged: looked at, not uploaded.
        exec.stats.submissions += RELOOK;
        exec.relook();
        assert_eq!(exec.stats.uploads, 1);
        // Changed: uploaded at the next look.
        write(&picture(9));
        exec.stats.submissions += RELOOK;
        exec.relook();
        assert_eq!(exec.stats.uploads, 2);
        assert_eq!(read(&mut exec), picture(9));
    }

    /// Buffer copies and copies between buffer footprints and a texture
    /// run on the card over title memory: bytes to a second buffer, those
    /// into a render target's 8x8 box at (4, 4), the box out into a third.
    #[test]
    fn footprint_and_buffer_copies_run_over_title_memory() {
        let Some(gpu) = Gpu::headless() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut exec = Exec::new(gpu);
        if exec.memory.is_none() {
            eprintln!("no host import; skipped");
            return;
        }
        let (a, b, c) = (
            crate::resource::test_buffer(1 << 16),
            crate::resource::test_buffer(1 << 16),
            crate::resource::test_buffer(1 << 16),
        );
        let at = |r| crate::resource::buffer_bytes(r).unwrap().0 as u64;
        let picture: Vec<u8> = (0..8 * 256).map(|i| (i % 251) as u8).collect();
        // SAFETY: inside the 64 KiB buffer.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), at(a) as *mut u8, picture.len()) };
        let texture = crate::resource::test_texture(16, 16, 28, vk_resource::FLAG_RENDER_TARGET);
        // R8G8B8A8_UNORM, 8x8, rows of 256 bytes.
        let footprint = [28, 8, 8, 1, 256];
        exec.run(&[
            Cmd::CopyMemory {
                dst: at(b),
                src: at(a),
                len: picture.len() as u64,
            },
            Cmd::Barrier,
            Cmd::CopyFootprint {
                to_texture: true,
                texture: texture as usize,
                sub: 0,
                address: at(b),
                footprint,
                at: [4, 4, 0],
                area: None,
            },
            Cmd::Barrier,
            Cmd::CopyFootprint {
                to_texture: false,
                texture: texture as usize,
                sub: 0,
                address: at(c),
                footprint,
                at: [0; 3],
                area: Some([4, 4, 0, 12, 12, 1]),
            },
        ])
        .unwrap();
        assert_eq!(exec.stats.copies, 3);
        for row in 0..8 {
            // SAFETY: inside the buffer; the card is done (waited for).
            let got = unsafe { std::slice::from_raw_parts((at(c) + row * 256) as *const u8, 32) };
            let start = (row * 256) as usize;
            assert_eq!(got, &picture[start..start + 32], "row {row}");
        }
    }

    /// Texture views take the dimension, mips and slices of the title's
    /// view description; one that does not fit the image is null.
    #[test]
    fn texture_views_follow_their_description() {
        use crate::vk_bind::{Dim, Shape};
        let Some(gpu) = Gpu::headless() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut exec = Exec::new(gpu);
        let texture =
            crate::resource::test_texture(16, 16, 28, vk_resource::FLAG_UNORDERED) as usize;
        // Shader view, Texture2D, mip 0, all mips.
        let d2 = Shape::of(Some(&[28, 4, 0x1688, 0, 0, u32::MAX, 0, 0, 0, 0]), false).unwrap();
        assert_eq!(d2.dim, Some(Dim::D2));
        assert!(exec.view_of(texture, 28, d2, false).is_some());
        // The same as a storage view (RWTexture2D, mip 0).
        let rw = Shape::of(Some(&[28, 4, 0, 0, 0, 0, 0, 0, 0, 0]), true).unwrap();
        assert!(exec.view_of(texture, 28, rw, true).is_some());
        // Texture3D and TextureCube of a plain 2D texture: null.
        let d3 = Shape::of(Some(&[28, 8, 0x1688, 0, 0, 1, 0, 0, 0, 0]), false).unwrap();
        let cube = Shape::of(Some(&[28, 9, 0x1688, 0, 0, 1, 0, 0, 0, 0]), false).unwrap();
        assert!(exec.view_of(texture, 28, d3, false).is_none());
        assert!(exec.view_of(texture, 28, cube, false).is_none());
        // A buffer dimension is no texture view.
        assert!(Shape::of(Some(&[28, 1, 0, 0, 0, 0, 0, 0, 0, 0]), false).is_none());
    }

    /// A title render target, cleared through a recorded
    /// `ClearRenderTargetView` on a real device, reads back the colour.
    #[test]
    fn a_recorded_clear_reaches_the_title_texture() {
        let Some(gpu) = Gpu::headless() else {
            eprintln!("no Vulkan device; skipped");
            return;
        };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut exec = Exec::new(gpu);
        // R8G8B8A8_UNORM, a render target.
        let texture = crate::resource::test_texture(4, 4, 28, vk_resource::FLAG_RENDER_TARGET);
        let mut slot = vec![0u8; 128];
        crate::descriptor::create_rtv(
            std::ptr::null(),
            texture,
            std::ptr::null(),
            slot.as_mut_ptr() as u64,
        );
        let handle = slot.as_ptr() as u64;
        assert_eq!(
            crate::descriptor::target_view(handle).map(|v| v.resource),
            Some(texture)
        );

        exec.run(&[
            Cmd::ClearRtv {
                handle,
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Cmd::Draw {
                vertices: 3,
                instances: 1,
                first: 0,
                first_instance: 0,
            },
        ])
        .unwrap();
        assert_eq!((exec.stats.clears, exec.stats.not_run), (1, 1));

        // Read the image back.
        let image = exec.images.get(&(texture as usize)).unwrap();
        let out = exec
            .allocator
            .create_buffer(64, vk::BufferUsageFlags::TRANSFER_DST, Location::Readback)
            .unwrap();
        let mut commands = gpu.create_command_context().unwrap();
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            });
        // SAFETY: recording; the image is in GENERAL and done (the run waited).
        unsafe {
            gpu.device.cmd_copy_image_to_buffer(
                commands.buffer,
                image.handle(),
                vk::ImageLayout::GENERAL,
                out.buffer,
                &[region],
            );
            commands.end().unwrap();
        }
        gpu.submit_command_buffers(&[commands.buffer]).unwrap();
        let mut pixels = [0u8; 64];
        out.read(0, &mut pixels).unwrap();
        assert_eq!(&pixels[..4], &[255, 0, 0, 255]);
        assert_eq!(&pixels[60..], &[255, 0, 0, 255]);
        assert!(presented_from(&exec, texture).is_some());
    }
}
