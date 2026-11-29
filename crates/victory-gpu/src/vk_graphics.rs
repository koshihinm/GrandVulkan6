#![cfg(feature = "vulkan-backend")]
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

use crate::vk_host::VkHost;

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

impl VkHost {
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
