//! Graphics pipelines for dynamic rendering (Vulkan 1.3): no render passes
//! or framebuffers, the attachments are named when a draw scope begins.
//!
//! A [`GraphicsDesc`] is the part of a D3D12 pipeline state that Vulkan
//! bakes into a pipeline: shaders, vertex input, topology, rasterizer,
//! depth/stencil, blend and the attachment formats. Viewport and scissor
//! are dynamic state, as they are set on the command list in D3D12.
//!
//! shortcut: one blend setting for all attachments, no multisampling, no
//! tessellation, no geometry or mesh stages. Stage-to-stage interface
//! locations are the shaders' business (the SPIR-V conversion decides them).

use std::fmt;

use ash::{Device, vk};

use crate::pipeline::GraphicsState;
use crate::vk_gpu::Gpu;

#[derive(Debug)]
pub enum GraphicsError {
    Vulkan(vk::Result),
    /// No attachment at all: nothing for the pipeline to render to.
    NoAttachments,
}

impl fmt::Display for GraphicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan(e) => write!(f, "vulkan: {e}"),
            Self::NoAttachments => write!(f, "pipeline has no colour or depth attachment"),
        }
    }
}

impl std::error::Error for GraphicsError {}

impl From<vk::Result> for GraphicsError {
    fn from(e: vk::Result) -> Self {
        Self::Vulkan(e)
    }
}

/// Source-over alpha blending, or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Off,
    Alpha,
}

/// Everything a graphics pipeline is made from.
#[derive(Clone, Debug)]
pub struct GraphicsDesc<'a> {
    pub vertex_spirv: &'a [u32],
    pub fragment_spirv: &'a [u32],
    pub layout: vk::PipelineLayout,
    pub vertex_bindings: &'a [vk::VertexInputBindingDescription],
    pub vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    pub topology: vk::PrimitiveTopology,
    pub cull: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub blend: Blend,
    pub color_formats: &'a [vk::Format],
    /// `UNDEFINED` for none.
    pub depth_format: vk::Format,
}

impl GraphicsDesc<'_> {
    /// Triangle lists, no culling, no depth, no blending, one colour target.
    pub fn simple<'a>(
        vertex_spirv: &'a [u32],
        fragment_spirv: &'a [u32],
        layout: vk::PipelineLayout,
        color_formats: &'a [vk::Format],
    ) -> GraphicsDesc<'a> {
        GraphicsDesc {
            vertex_spirv,
            fragment_spirv,
            layout,
            vertex_bindings: &[],
            vertex_attributes: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::LESS_OR_EQUAL,
            blend: Blend::Off,
            color_formats,
            depth_format: vk::Format::UNDEFINED,
        }
    }
}

/// A graphics pipeline. The layout is the caller's.
pub struct VkGraphics {
    device: Device,
    pub pipeline: vk::Pipeline,
}

impl Drop for VkGraphics {
    fn drop(&mut self) {
        // SAFETY: made on this device; the owner has waited for the GPU.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

impl Gpu {
    pub fn create_graphics(&self, desc: &GraphicsDesc<'_>) -> Result<VkGraphics, GraphicsError> {
        if desc.color_formats.is_empty() && desc.depth_format == vk::Format::UNDEFINED {
            return Err(GraphicsError::NoAttachments);
        }
        let vertex = self.create_shader_module(desc.vertex_spirv)?;
        let fragment = self.create_shader_module(desc.fragment_spirv)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex.handle)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment.handle)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(desc.vertex_bindings)
            .vertex_attribute_descriptions(desc.vertex_attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(desc.topology)
            .primitive_restart_enable(false);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(desc.cull)
            .front_face(desc.front_face)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(desc.depth_test)
            .depth_write_enable(desc.depth_write)
            .depth_compare_op(desc.depth_compare);
        let attachment = match desc.blend {
            Blend::Off => vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            Blend::Alpha => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        };
        let attachments = vec![attachment; desc.color_formats.len()];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(desc.color_formats)
            .depth_attachment_format(desc.depth_format);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(desc.layout)
            .push_next(&mut rendering);
        // SAFETY: `info` and what it points to outlive the call.
        let made = unsafe {
            self.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        match made {
            Ok(mut handles) => Ok(VkGraphics {
                device: self.device.clone(),
                pipeline: handles.remove(0),
            }),
            Err((partial, error)) => {
                // SAFETY: handles the call made and nothing else holds.
                unsafe {
                    for handle in partial {
                        self.device.destroy_pipeline(handle, None);
                    }
                }
                Err(error.into())
            }
        }
    }
}

/// `D3D12_BLEND` as a Vulkan blend factor.
fn blend_factor(d3d: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match d3d {
        1 => B::ZERO,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

/// `D3D12_BLEND_OP` as a Vulkan blend op.
fn blend_op(d3d: u32) -> vk::BlendOp {
    match d3d {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

/// `D3D12_COMPARISON_FUNC` as a Vulkan compare op (0, none: always).
pub(crate) fn compare_op(d3d: u32) -> vk::CompareOp {
    match d3d {
        1..=8 => vk::CompareOp::from_raw(d3d as i32 - 1),
        _ => vk::CompareOp::ALWAYS,
    }
}

/// `D3D12_STENCIL_OP` as a Vulkan stencil op.
fn stencil_op(d3d: u32) -> vk::StencilOp {
    match d3d {
        1..=8 => vk::StencilOp::from_raw(d3d as i32 - 1),
        _ => vk::StencilOp::KEEP,
    }
}

/// The blend attachment of render target `rt` of `state`.
fn blend_attachment(state: &GraphicsState, rt: usize) -> vk::PipelineColorBlendAttachmentState {
    let rt = if state.blend[1] != 0 { rt } else { 0 };
    let w = &state.blend[2 + rt * 10..2 + rt * 10 + 10];
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(w[0] != 0)
        .src_color_blend_factor(blend_factor(w[2]))
        .dst_color_blend_factor(blend_factor(w[3]))
        .color_blend_op(blend_op(w[4]))
        .src_alpha_blend_factor(blend_factor(w[5]))
        .dst_alpha_blend_factor(blend_factor(w[6]))
        .alpha_blend_op(blend_op(w[7]))
        .color_write_mask(vk::ColorComponentFlags::from_raw(w[9] & 0xF))
}

impl Gpu {
    /// A pipeline for the title's graphics `state`, of the shader `stages`
    /// (`main` each), rendering to `colors` (`UNDEFINED`: no target there)
    /// and `depth` (`UNDEFINED`: none). Viewports, scissors, the stencil
    /// reference and blend constants are dynamic, and the topology too
    /// (within the state's topology type) without a mesh stage, and so are
    /// the vertex bindings' strides.
    pub(crate) fn create_title_graphics(
        &self,
        stages: &[(vk::ShaderStageFlags, vk::ShaderModule)],
        layout: vk::PipelineLayout,
        state: &GraphicsState,
        vertex: (&[vk::VertexInputBindingDescription], &[vk::VertexInputAttributeDescription]),
        colors: &[vk::Format],
        depth: vk::Format,
    ) -> Result<vk::Pipeline, vk::Result> {
        let infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> = stages
            .iter()
            .map(|&(stage, module)| vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main"))
            .collect();
        let mesh = stages.iter().any(|(s, _)| s.contains(vk::ShaderStageFlags::MESH_EXT));
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(vertex.0)
            .vertex_attribute_descriptions(vertex.1);
        // (The console sets bits above the type: 19 is triangles.)
        let topology = match state.topology & 0xF {
            1 => vk::PrimitiveTopology::POINT_LIST,
            2 => vk::PrimitiveTopology::LINE_LIST,
            4 => vk::PrimitiveTopology::PATCH_LIST,
            _ => vk::PrimitiveTopology::TRIANGLE_LIST,
        };
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        let r = &state.raster;
        let bias = r[3] != 0 || f32::from_bits(r[5]) != 0.0;
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(if r[0] == 2 { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
            .cull_mode(match r[1] {
                2 => vk::CullModeFlags::FRONT,
                3 => vk::CullModeFlags::BACK,
                _ => vk::CullModeFlags::NONE,
            })
            .front_face(if r[2] != 0 { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
            .depth_clamp_enable(r[6] == 0)
            .depth_bias_enable(bias)
            .depth_bias_constant_factor(r[3] as i32 as f32)
            .depth_bias_clamp(f32::from_bits(r[4]))
            .depth_bias_slope_factor(f32::from_bits(r[5]))
            .line_width(1.0);
        let samples = vk::SampleCountFlags::from_raw(state.samples.clamp(1, 64).next_power_of_two());
        let masks = [state.sample_mask];
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples)
            .sample_mask(&masks)
            .alpha_to_coverage_enable(state.blend[0] != 0);
        let d = &state.depth;
        let face = |at: usize| {
            vk::StencilOpState::default()
                .fail_op(stencil_op(d[at]))
                .depth_fail_op(stencil_op(d[at + 1]))
                .pass_op(stencil_op(d[at + 2]))
                .compare_op(compare_op(d[at + 3]))
                .compare_mask(d[4] & 0xFF)
                .write_mask((d[4] >> 8) & 0xFF)
        };
        let has_depth = depth != vk::Format::UNDEFINED;
        let has_stencil = matches!(depth, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT);
        let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(has_depth && d[0] != 0)
            .depth_write_enable(has_depth && d[0] != 0 && d[1] != 0)
            .depth_compare_op(compare_op(d[2]))
            .stencil_test_enable(has_stencil && d[3] != 0)
            .front(face(5))
            .back(face(9))
            .depth_bounds_test_enable(has_depth && d[13] != 0)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);
        let attachments: Vec<vk::PipelineColorBlendAttachmentState> = (0..colors.len()).map(|rt| blend_attachment(state, rt)).collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let mut dynamic_states = vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::BLEND_CONSTANTS,
        ];
        if !mesh {
            dynamic_states.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
        }
        // Strides come with the vertex buffers the list binds.
        if !mesh && !vertex.0.is_empty() {
            dynamic_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        if has_depth && d[13] != 0 {
            dynamic_states.push(vk::DynamicState::DEPTH_BOUNDS);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let stencil = if has_stencil { depth } else { vk::Format::UNDEFINED };
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(colors)
            .depth_attachment_format(depth)
            .stencil_attachment_format(stencil);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&infos)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_state)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        if !mesh {
            info = info.vertex_input_state(&vertex_input).input_assembly_state(&input_assembly);
        }
        // SAFETY: `info` and what it points to outlive the call.
        match unsafe { self.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) } {
            Ok(mut handles) => Ok(handles.remove(0)),
            Err((partial, error)) => {
                // SAFETY: handles the call made and nothing else holds.
                unsafe {
                    for handle in partial {
                        self.device.destroy_pipeline(handle, None);
                    }
                }
                Err(error)
            }
        }
    }
}
