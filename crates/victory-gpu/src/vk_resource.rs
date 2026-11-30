//! D3D12 resource descriptions and states in Vulkan terms: formats, image
//! and buffer create parameters, and the layout, stage and access a
//! resource state means. Pure mappings, no device calls.
//!
//! shortcuts:
//! * A typeless format maps to one member of its family (UNORM or float).
//!   Images are created with `MUTABLE_FORMAT` so views can still use the
//!   others; the family's sibling formats must be size-compatible, which
//!   D3D12 guarantees.
//! * Multisampling, sampler feedback and tiled (reserved) resources are
//!   not mapped; [`image_spec`] refuses them.

use ash::vk;

/// A D3D12 resource description reduced to what Vulkan needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Desc {
    /// `D3D12_RESOURCE_DIMENSION`: 1 buffer, 2 1D, 3 2D, 4 3D.
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    pub mips: u16,
    /// `DXGI_FORMAT`.
    pub format: u32,
    pub samples: u32,
    /// `D3D12_RESOURCE_FLAGS`.
    pub flags: u32,
}

pub const FLAG_RENDER_TARGET: u32 = 1;
pub const FLAG_DEPTH_STENCIL: u32 = 2;
pub const FLAG_UNORDERED: u32 = 4;
pub const FLAG_DENY_SHADER: u32 = 8;

/// The Vulkan format for a `DXGI_FORMAT`, if there is one.
pub fn format(dxgi: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match dxgi {
        1 | 2 => F::R32G32B32A32_SFLOAT,
        3 => F::R32G32B32A32_UINT,
        4 => F::R32G32B32A32_SINT,
        5 | 6 => F::R32G32B32_SFLOAT,
        7 => F::R32G32B32_UINT,
        8 => F::R32G32B32_SINT,
        9 | 10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        12 => F::R16G16B16A16_UINT,
        13 => F::R16G16B16A16_SNORM,
        14 => F::R16G16B16A16_SINT,
        15 | 16 => F::R32G32_SFLOAT,
        17 => F::R32G32_UINT,
        18 => F::R32G32_SINT,
        19 | 20 => F::D32_SFLOAT_S8_UINT,
        23 | 24 => F::A2B10G10R10_UNORM_PACK32,
        25 => F::A2B10G10R10_UINT_PACK32,
        26 => F::B10G11R11_UFLOAT_PACK32,
        27 | 28 => F::R8G8B8A8_UNORM,
        29 => F::R8G8B8A8_SRGB,
        30 => F::R8G8B8A8_UINT,
        31 => F::R8G8B8A8_SNORM,
        32 => F::R8G8B8A8_SINT,
        33 | 34 => F::R16G16_SFLOAT,
        35 => F::R16G16_UNORM,
        36 => F::R16G16_UINT,
        37 => F::R16G16_SNORM,
        38 => F::R16G16_SINT,
        39 | 41 => F::R32_SFLOAT,
        40 => F::D32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        44 | 45 => F::D24_UNORM_S8_UINT,
        48 | 49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        53 | 54 => F::R16_SFLOAT,
        55 => F::D16_UNORM,
        56 => F::R16_UNORM,
        57 => F::R16_UINT,
        58 => F::R16_SNORM,
        59 => F::R16_SINT,
        60 | 61 => F::R8_UNORM,
        62 => F::R8_UINT,
        63 => F::R8_SNORM,
        64 => F::R8_SINT,
        65 => F::R8_UNORM,
        67 => F::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => F::BC1_RGBA_UNORM_BLOCK,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => F::BC2_UNORM_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        76 | 77 => F::BC3_UNORM_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        79 | 80 => F::BC4_UNORM_BLOCK,
        81 => F::BC4_SNORM_BLOCK,
        82 | 83 => F::BC5_UNORM_BLOCK,
        84 => F::BC5_SNORM_BLOCK,
        85 => F::R5G6B5_UNORM_PACK16,
        86 => F::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => F::B8G8R8A8_UNORM,
        91 | 93 => F::B8G8R8A8_SRGB,
        94 | 95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        97 | 98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        115 => F::B4G4R4A4_UNORM_PACK16,
        // The console's own: 10-bit float colour with 2-bit alpha (no host
        // format; the nearest 32-bit float one), 16-bit depth with stencil
        // (made as 32-bit float depth with stencil) and its views.
        116 | 117 => F::B10G11R11_UFLOAT_PACK32,
        118 => F::D24_UNORM_S8_UINT,
        119 => F::R16_UNORM,
        120 => F::R8_UINT,
        _ => return None,
    })
}

/// The depth format an image of (typeless) `format` with the depth-stencil
/// flag is made in: 32-bit as 32-bit float depth, 16-bit as 16-bit depth,
/// 24-bit depth with stencil as 32-bit float depth with stencil (what
/// every card has; AMD's have no 24-bit depth).
pub fn depth_format(format: vk::Format) -> vk::Format {
    use vk::Format as F;
    match format {
        F::R32_SFLOAT | F::R32_UINT | F::R32_SINT | F::D32_SFLOAT => F::D32_SFLOAT,
        F::R16_SFLOAT | F::R16_UNORM | F::R16_UINT | F::R16_SINT | F::D16_UNORM => F::D16_UNORM,
        F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT | F::R32G32_SFLOAT | F::R32G32_UINT => F::D32_SFLOAT_S8_UINT,
        other => other,
    }
}

/// The aspects an image of `format` has.
pub fn aspects(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum SpecError {
    /// Not a texture description.
    NotTexture,
    UnknownFormat(u32),
    Multisampled(u32),
}

/// Image creation parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpec {
    pub image_type: vk::ImageType,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
    pub samples: vk::SampleCountFlags,
}

/// Image parameters for a texture description.
pub fn image_spec(d: &Desc) -> Result<ImageSpec, SpecError> {
    let image_type = match d.dimension {
        2 => vk::ImageType::TYPE_1D,
        3 => vk::ImageType::TYPE_2D,
        4 => vk::ImageType::TYPE_3D,
        _ => return Err(SpecError::NotTexture),
    };
    // Multisampled: 2D, one mip, a sample count Vulkan has.
    if !matches!(d.samples, 0 | 1 | 2 | 4 | 8 | 16) || (d.samples > 1 && d.dimension != 3) {
        return Err(SpecError::Multisampled(d.samples));
    }
    let samples = vk::SampleCountFlags::from_raw(d.samples.max(1));
    let format = format(d.format).ok_or(SpecError::UnknownFormat(d.format))?;
    let format = if d.flags & FLAG_DEPTH_STENCIL != 0 { depth_format(format) } else { format };
    let three_d = d.dimension == 4;
    let layers = if three_d {
        1
    } else {
        u32::from(d.depth_or_array).max(1)
    };
    let depth = if three_d {
        u32::from(d.depth_or_array).max(1)
    } else {
        1
    };
    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if d.flags & FLAG_DENY_SHADER == 0 {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if d.flags & FLAG_RENDER_TARGET != 0 {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if d.flags & FLAG_DEPTH_STENCIL != 0 {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    // (Multisampled storage images are not asked of the device.)
    if d.flags & FLAG_UNORDERED != 0 && d.samples <= 1 {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
    if d.dimension == 3 && layers >= 6 && d.samples <= 1 {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if three_d {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    Ok(ImageSpec {
        image_type,
        format,
        extent: vk::Extent3D {
            width: d.width.min(u64::from(u32::MAX)) as u32,
            height: if d.dimension == 2 { 1 } else { d.height.max(1) },
            depth,
        },
        mips: if d.samples > 1 { 1 } else { u32::from(d.mips).max(1) },
        layers,
        usage,
        flags,
        samples,
    })
}

impl ImageSpec {
    pub fn create_info(&self) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .flags(self.flags)
            .image_type(self.image_type)
            .format(self.format)
            .extent(self.extent)
            .mip_levels(self.mips)
            .array_layers(self.layers)
            .samples(self.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(self.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }
}

/// Buffer usage for a buffer description. Every buffer can be copied,
/// read as a storage buffer and used for vertices, indices, constants and
/// indirect arguments: D3D12 decides that by state, not at creation.
pub fn buffer_usage(d: &Desc) -> vk::BufferUsageFlags {
    let mut usage = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER;
    if d.flags & FLAG_DENY_SHADER != 0 {
        usage &= !(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER);
    }
    usage
}

// `D3D12_RESOURCE_STATES`.
pub const STATE_COMMON: u32 = 0;
pub const STATE_VERTEX_CONSTANT: u32 = 0x1;
pub const STATE_INDEX: u32 = 0x2;
pub const STATE_RENDER_TARGET: u32 = 0x4;
pub const STATE_UNORDERED: u32 = 0x8;
pub const STATE_DEPTH_WRITE: u32 = 0x10;
pub const STATE_DEPTH_READ: u32 = 0x20;
pub const STATE_NON_PIXEL_SRV: u32 = 0x40;
pub const STATE_PIXEL_SRV: u32 = 0x80;
pub const STATE_STREAM_OUT: u32 = 0x100;
pub const STATE_INDIRECT: u32 = 0x200;
pub const STATE_COPY_DEST: u32 = 0x400;
pub const STATE_COPY_SOURCE: u32 = 0x800;
pub const STATE_RESOLVE_DEST: u32 = 0x1000;
pub const STATE_RESOLVE_SOURCE: u32 = 0x2000;

/// What a resource state means to Vulkan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    pub layout: vk::ImageLayout,
    pub stages: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

/// The layout, stages and access of a D3D12 state (a combination of read
/// states, or one write state). `COMMON` (0) is "nothing pending, any
/// engine": general layout, all stages, no access, so a barrier from or to
/// it is a full execution dependency.
pub fn state_use(state: u32, depth: bool) -> Use {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if state == STATE_COMMON {
        return Use {
            layout: L::GENERAL,
            stages: S::ALL_COMMANDS,
            access: A::NONE,
        };
    }
    let mut stages = S::NONE;
    let mut access = A::NONE;
    let mut layout = None;
    let mut want = |l: L| {
        // Several read states together settle on the layout that serves
        // them all: read-only optimal if every one is a read, else general.
        layout = match layout {
            None => Some(l),
            Some(old) if old == l => Some(old),
            Some(_) => Some(L::GENERAL),
        };
    };
    if state & STATE_VERTEX_CONSTANT != 0 {
        stages |= S::VERTEX_INPUT | S::ALL_GRAPHICS | S::COMPUTE_SHADER;
        access |= A::VERTEX_ATTRIBUTE_READ | A::UNIFORM_READ;
        want(L::GENERAL);
    }
    if state & STATE_INDEX != 0 {
        stages |= S::INDEX_INPUT;
        access |= A::INDEX_READ;
        want(L::GENERAL);
    }
    if state & STATE_RENDER_TARGET != 0 {
        stages |= S::COLOR_ATTACHMENT_OUTPUT;
        access |= A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE;
        want(L::COLOR_ATTACHMENT_OPTIMAL);
    }
    if state & STATE_UNORDERED != 0 {
        stages |= S::ALL_GRAPHICS | S::COMPUTE_SHADER;
        access |= A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE;
        want(L::GENERAL);
    }
    if state & STATE_DEPTH_WRITE != 0 {
        stages |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        access |= A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        want(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    }
    if state & STATE_DEPTH_READ != 0 {
        stages |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        access |= A::DEPTH_STENCIL_ATTACHMENT_READ;
        want(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    }
    if state & (STATE_NON_PIXEL_SRV | STATE_PIXEL_SRV) != 0 {
        if state & STATE_NON_PIXEL_SRV != 0 {
            stages |= S::VERTEX_SHADER | S::COMPUTE_SHADER;
        }
        if state & STATE_PIXEL_SRV != 0 {
            stages |= S::FRAGMENT_SHADER;
        }
        access |= A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::UNIFORM_READ;
        want(if depth {
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            L::SHADER_READ_ONLY_OPTIMAL
        });
    }
    if state & STATE_STREAM_OUT != 0 {
        stages |= S::ALL_GRAPHICS;
        access |= A::SHADER_STORAGE_WRITE;
        want(L::GENERAL);
    }
    if state & STATE_INDIRECT != 0 {
        stages |= S::DRAW_INDIRECT;
        access |= A::INDIRECT_COMMAND_READ;
        want(L::GENERAL);
    }
    if state & (STATE_COPY_DEST | STATE_RESOLVE_DEST) != 0 {
        stages |= S::ALL_TRANSFER;
        access |= A::TRANSFER_WRITE;
        want(L::TRANSFER_DST_OPTIMAL);
    }
    if state & (STATE_COPY_SOURCE | STATE_RESOLVE_SOURCE) != 0 {
        stages |= S::ALL_TRANSFER;
        access |= A::TRANSFER_READ;
        want(L::TRANSFER_SRC_OPTIMAL);
    }
    Use {
        layout: layout.unwrap_or(L::GENERAL),
        stages,
        access,
    }
}

/// An image barrier for a state transition of the whole resource.
pub fn image_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    before: u32,
    after: u32,
    depth: bool,
    initial: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    let from = state_use(before, depth);
    let to = state_use(after, depth);
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(from.stages)
        .src_access_mask(from.access)
        .dst_stage_mask(to.stages)
        .dst_access_mask(to.access)
        // A resource never used has no contents to keep.
        .old_layout(if initial {
            vk::ImageLayout::UNDEFINED
        } else {
            from.layout
        })
        .new_layout(to.layout)
        .image(image)
        .subresource_range(range)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(format: u32, flags: u32) -> Desc {
        Desc {
            dimension: 3,
            width: 256,
            height: 128,
            depth_or_array: 1,
            mips: 9,
            format,
            samples: 1,
            flags,
        }
    }

    #[test]
    fn common_formats() {
        assert_eq!(format(28), Some(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(format(87), Some(vk::Format::B8G8R8A8_UNORM));
        assert_eq!(format(40), Some(vk::Format::D32_SFLOAT));
        assert_eq!(format(98), Some(vk::Format::BC7_UNORM_BLOCK));
        assert_eq!(format(0), None);
        assert_eq!(aspects(vk::Format::D24_UNORM_S8_UINT).as_raw(), 6);
    }

    #[test]
    fn render_target_texture() {
        let s = image_spec(&tex(28, FLAG_RENDER_TARGET | FLAG_UNORDERED)).unwrap();
        assert_eq!(s.image_type, vk::ImageType::TYPE_2D);
        assert_eq!(s.mips, 9);
        assert!(s.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(s.usage.contains(vk::ImageUsageFlags::STORAGE));
        assert!(s.usage.contains(vk::ImageUsageFlags::SAMPLED));
        let d = image_spec(&tex(40, FLAG_DEPTH_STENCIL | FLAG_DENY_SHADER)).unwrap();
        assert!(!d.usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(
            d.usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );
    }

    #[test]
    fn dimensions_and_refusals() {
        let mut d = tex(28, 0);
        d.dimension = 4;
        d.depth_or_array = 16;
        let s = image_spec(&d).unwrap();
        assert_eq!((s.extent.depth, s.layers), (16, 1));
        d.dimension = 3;
        d.depth_or_array = 6;
        let s = image_spec(&d).unwrap();
        assert_eq!((s.extent.depth, s.layers), (1, 6));
        assert!(s.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE));
        d.dimension = 1;
        assert_eq!(image_spec(&d), Err(SpecError::NotTexture));
        d.dimension = 3;
        d.samples = 4;
        let s = image_spec(&d).unwrap();
        assert_eq!((s.samples, s.mips), (vk::SampleCountFlags::TYPE_4, 1));
        d.samples = 3;
        assert_eq!(image_spec(&d), Err(SpecError::Multisampled(3)));
        d.samples = 1;
        d.format = 0;
        assert_eq!(image_spec(&d), Err(SpecError::UnknownFormat(0)));
    }

    #[test]
    fn states() {
        use vk::ImageLayout as L;
        assert_eq!(
            state_use(STATE_RENDER_TARGET, false).layout,
            L::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            state_use(STATE_PIXEL_SRV, false).layout,
            L::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            state_use(STATE_PIXEL_SRV, true).layout,
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            state_use(STATE_COPY_DEST, false).layout,
            L::TRANSFER_DST_OPTIMAL
        );
        // GENERIC_READ on a texture: a mix of read states, one layout.
        let generic = state_use(0xac3, false);
        assert_eq!(generic.layout, L::GENERAL);
        assert!(
            generic
                .access
                .contains(vk::AccessFlags2::SHADER_SAMPLED_READ)
        );
        assert_eq!(state_use(STATE_COMMON, false).layout, L::GENERAL);
        let b = image_barrier(
            vk::Image::null(),
            vk::ImageSubresourceRange::default(),
            STATE_COMMON,
            STATE_RENDER_TARGET,
            false,
            true,
        );
        assert_eq!(b.old_layout, L::UNDEFINED);
        assert_eq!(b.new_layout, L::COLOR_ATTACHMENT_OPTIMAL);
    }

    #[test]
    fn buffers() {
        let b = Desc {
            dimension: 1,
            width: 64,
            height: 1,
            depth_or_array: 1,
            mips: 1,
            format: 0,
            samples: 1,
            flags: FLAG_UNORDERED,
        };
        let u = buffer_usage(&b);
        assert!(u.contains(vk::BufferUsageFlags::STORAGE_BUFFER));
        assert!(u.contains(vk::BufferUsageFlags::INDIRECT_BUFFER));
    }
}
