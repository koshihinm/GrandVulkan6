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
//! copies, barriers; the presented texture is shown in the window
//! ([`presented`]). Draws and dispatches are recorded but not run yet:
//! they need title memory on the card and the heaps' descriptors.
//!
//! shortcuts: every submission waits for the card; images are never
//! freed (a resource released and another made at the same address with
//! a different description gets a new image, the old one stays).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::object::This;
use crate::record::Cmd;
use crate::vk_gpu::Gpu;
use crate::vk_memory::{Allocator, Location, VkImage};
use crate::vk_resource::{self, Desc};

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
    refused: HashMap<usize, String>,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    submissions: u64,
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
        Exec { gpu, allocator: Allocator::new(gpu), images: HashMap::new(), refused: HashMap::new(), stats: Stats::default() }
    }

    /// The image of `resource`, made if it has none; `None` for buffers and
    /// textures that cannot be made.
    fn image(&mut self, resource: This) -> Option<&mut Image> {
        let key = resource as usize;
        let desc = texture_desc(resource)?;
        if self.images.get(&key).is_some_and(|i| i.desc != desc) {
            // Another resource at the same address: the old image goes.
            // shortcut: dropped while the queue is idle (every submission
            // is waited for).
            self.images.remove(&key);
        }
        if !self.images.contains_key(&key) {
            if self.refused.contains_key(&key) {
                return None;
            }
            let made = vk_resource::image_spec(&desc)
                .map_err(|e| format!("{e:?}"))
                .and_then(|spec| {
                    let mut info = spec.create_info();
                    // Copies and the present read and write every image.
                    info.usage |= vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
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
                        },
                    );
                }
                Err(why) => {
                    tracing::warn!(?desc, why, "a title texture has no Vulkan image");
                    self.refused.insert(key, why);
                    return None;
                }
            }
        }
        self.images.get_mut(&key)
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
        // SAFETY: recording; the image is ours.
        unsafe {
            device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        }
        image.ready = true;
    }

    fn run(&mut self, cmds: &[Cmd]) -> Result<(), vk::Result> {
        let gpu = self.gpu;
        let device = &gpu.device;
        let mut commands = gpu.create_command_context()?;
        let buffer = commands.buffer;
        let mut work = false;
        for cmd in cmds {
            match cmd {
                Cmd::ClearRtv { handle, color } => {
                    let Some(view) = crate::descriptor::target_view(*handle) else { continue };
                    let Some(image) = self.image(view.resource) else { continue };
                    Self::prepare(device, buffer, image);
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
                Cmd::ClearDsv { handle, flags, depth, stencil } => {
                    let Some(view) = crate::descriptor::target_view(*handle) else { continue };
                    let Some(image) = self.image(view.resource) else { continue };
                    Self::prepare(device, buffer, image);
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
                            &vk::ClearDepthStencilValue { depth: *depth, stencil: u32::from(*stencil) },
                            &[range],
                        );
                    }
                    self.stats.clears += 1;
                    work = true;
                }
                Cmd::CopyResource { dst, src } => {
                    if self.copy(buffer, *dst, 0, *src, 0, [0; 3], None, true) {
                        work = true;
                    }
                }
                Cmd::CopyTexture { dst, dst_sub, src, src_sub, at, area } => {
                    if self.copy(buffer, *dst, *dst_sub, *src, *src_sub, *at, *area, false) {
                        work = true;
                    }
                }
                Cmd::Barrier => {
                    let barrier = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                    // SAFETY: recording.
                    unsafe {
                        device.cmd_pipeline_barrier2(buffer, &vk::DependencyInfo::default().memory_barriers(&barrier));
                    }
                }
                Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::Dispatch { .. } | Cmd::DispatchMesh { .. } => {
                    self.stats.not_run += 1;
                }
                _ => {}
            }
        }
        // SAFETY: recording since creation.
        unsafe { commands.end()? };
        if work {
            gpu.submit_command_buffers(&[buffer])?;
        }
        self.stats.submissions += 1;
        if self.stats.submissions.is_power_of_two() {
            tracing::info!(
                submissions = self.stats.submissions,
                images = self.images.len(),
                clears = self.stats.clears,
                copies = self.stats.copies,
                not_run = self.stats.not_run,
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
        let (Some(s), Some(d)) = (self.images.get(&src), self.images.get(&dst)) else { return false };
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
                    vk::Offset3D { x: l as i32, y: t as i32, z: f as i32 },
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
                    .dst_offset(vk::Offset3D { x: at[0] as i32, y: at[1] as i32, z: at[2] as i32 })
                    .extent(extent),
            );
        }
        if regions.is_empty() {
            return false;
        }
        // SAFETY: recording; both images are in GENERAL.
        unsafe {
            device.cmd_copy_image(buffer, s.handle(), vk::ImageLayout::GENERAL, d.handle(), vk::ImageLayout::GENERAL, &regions);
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

/// Runs the commands of `lists`, in order, as one submission.
pub(crate) fn execute(lists: &[This]) {
    let Some(exec) = exec() else { return };
    let cmds: Vec<Cmd> = lists.iter().flat_map(|&l| crate::list::commands(l)).collect();
    if cmds.is_empty() {
        return;
    }
    let mut exec = exec.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(e) = exec.run(&cmds) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::error!("a Vulkan submission failed ({e:?})"));
    }
}

/// What the window should show for a present of `resource`: its image, if
/// the title's work has made one, with its size and format.
pub(crate) fn presented(resource: This) -> Option<(vk::Image, vk::Extent2D, vk::Format)> {
    presented_from(&exec()?.lock().unwrap_or_else(|e| e.into_inner()), resource)
}

fn presented_from(exec: &Exec, resource: This) -> Option<(vk::Image, vk::Extent2D, vk::Format)> {
    let image = exec.images.get(&(resource as usize)).filter(|i| i.ready && i.aspect == vk::ImageAspectFlags::COLOR)?;
    Some((image.handle(), vk::Extent2D { width: image.extent.width, height: image.extent.height }, image.format))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        crate::descriptor::create_rtv(std::ptr::null(), texture, std::ptr::null(), slot.as_mut_ptr() as u64);
        let handle = slot.as_ptr() as u64;
        assert_eq!(crate::descriptor::target_view(handle).map(|v| v.resource), Some(texture));

        exec.run(&[Cmd::ClearRtv { handle, color: [1.0, 0.0, 0.0, 1.0] }, Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 }])
            .unwrap();
        assert_eq!((exec.stats.clears, exec.stats.not_run), (1, 1));

        // Read the image back.
        let image = exec.images.get(&(texture as usize)).unwrap();
        let out = exec.allocator.create_buffer(64, vk::BufferUsageFlags::TRANSFER_DST, Location::Readback).unwrap();
        let mut commands = gpu.create_command_context().unwrap();
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: 4, height: 4, depth: 1 });
        // SAFETY: recording; the image is in GENERAL and done (the run waited).
        unsafe {
            gpu.device.cmd_copy_image_to_buffer(commands.buffer, image.handle(), vk::ImageLayout::GENERAL, out.buffer, &[region]);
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
