//! Runs the Vulkan backend's own code on a real device with no window:
//! memory allocation, a staged buffer round trip, and a compute dispatch
//! through the layout code. Skips (prints why and passes) when the machine
//! has no Vulkan device.
//!
//! cargo test -p victory-gpu --test vk_headless -- --nocapture

use std::sync::Arc;

use ash::vk;
use victory_gpu::vk_gpu::Gpu;
use victory_gpu::vk_graphics::GraphicsDesc;
use victory_gpu::vk_layout::DEFAULT_MAX_UNBOUNDED;
use victory_gpu::vk_memory::{Allocator, Location, VkBuffer};
use victory_gpu::vk_root::{self, Param, ParamKind, Visibility};

/// A device with no surface or swap chain, on the first device found.
fn headless() -> Option<Gpu> {
    Gpu::headless()
}

/// What the GPU holds in `src`, brought back through a readback buffer.
fn read_back(host: &Gpu, memory: &Arc<Allocator>, src: &VkBuffer, len: usize) -> Vec<u8> {
    let back = memory
        .create_buffer(
            len as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            Location::Readback,
        )
        .unwrap();
    let mut commands = host.create_command_context().unwrap();
    let region = vk::BufferCopy::default().size(len as u64);
    // SAFETY: the context is recording and the buffers outlive the wait.
    unsafe {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        host.device.cmd_pipeline_barrier(
            commands.buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
        host.device
            .cmd_copy_buffer(commands.buffer, src.buffer, back.buffer, &[region]);
        commands.end().unwrap();
    }
    host.submit_command_buffers(&[commands.buffer]).unwrap();
    let mut out = vec![0u8; len];
    back.read(0, &mut out).unwrap();
    out
}

#[test]
fn staged_buffer_round_trip_and_many_small_buffers() {
    let Some(host) = headless() else {
        println!("no Vulkan device: skipped");
        return;
    };
    let memory = Allocator::new(&host);

    let data: Vec<u8> = (0..4096u32).map(|i| (i * 7 + 3) as u8).collect();
    let gpu = memory
        .upload_buffer(&host, &data, vk::BufferUsageFlags::TRANSFER_SRC)
        .unwrap();
    assert_eq!(read_back(&host, &memory, &gpu, data.len()), data);

    // Many small mapped buffers share blocks, never overlap, and can be
    // given back and made again.
    let mut buffers = Vec::new();
    for n in 0..500u32 {
        let buffer = memory
            .create_buffer(
                256 + u64::from(n % 7) * 64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                Location::Upload,
            )
            .unwrap();
        buffer.write(0, &[n as u8; 256]).unwrap();
        buffers.push(buffer);
    }
    for (n, buffer) in buffers.iter().enumerate() {
        let mut got = [0u8; 256];
        buffer.read(0, &mut got).unwrap();
        assert!(
            got.iter().all(|&b| b == n as u8),
            "buffer {n} was overwritten"
        );
    }
    buffers.truncate(100);
    let again = memory
        .create_buffer(
            1 << 20,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Location::Upload,
        )
        .unwrap();
    again.write(0, &[9u8; 16]).unwrap();
    // Out of range accesses are refused, not performed.
    assert!(again.write(1 << 20, &[0u8; 1]).is_err());
}

/// `data[i] = i * 2 + 1` over a storage buffer at set 0, binding 0:
/// a SPIR-V 1.0 compute module written word by word.
fn compute_module() -> Vec<u32> {
    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut words = vec![((operands.len() as u32 + 1) << 16) | op];
        words.extend_from_slice(operands);
        words
    }
    fn string(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    // Ids: 1 void, 2 fn type, 3 uint, 4 uvec3, 5 ptr Input uvec3, 6 global id,
    // 7 runtime array, 8 block, 9 ptr Uniform block, 10 buffer, 11 ptr Uniform
    // uint, 12 ptr Input uint, 13..15 constants 0, 1, 2, 16 main, 17 label,
    // 18..22 values.
    let mut entry = vec![5, 16];
    entry.extend(string("main"));
    entry.push(6);
    let mut m = vec![0x0723_0203, 0x0001_0000, 0, 23, 0];
    for part in [
        inst(17, &[1]),                  // OpCapability Shader
        inst(14, &[0, 1]),               // OpMemoryModel Logical GLSL450
        inst(15, &entry),                // OpEntryPoint GLCompute %main "main" %gid
        inst(16, &[16, 17, 64, 1, 1]),   // OpExecutionMode %main LocalSize 64 1 1
        inst(71, &[6, 11, 28]),          // OpDecorate %gid BuiltIn GlobalInvocationId
        inst(71, &[7, 6, 4]),            // OpDecorate %arr ArrayStride 4
        inst(71, &[8, 3]),               // OpDecorate %block BufferBlock
        inst(72, &[8, 0, 35, 0]),        // OpMemberDecorate %block 0 Offset 0
        inst(71, &[10, 34, 0]),          // OpDecorate %buf DescriptorSet 0
        inst(71, &[10, 33, 0]),          // OpDecorate %buf Binding 0
        inst(19, &[1]),                  // %void = OpTypeVoid
        inst(33, &[2, 1]),               // %fn = OpTypeFunction %void
        inst(21, &[3, 32, 0]),           // %uint = OpTypeInt 32 0
        inst(23, &[4, 3, 3]),            // %uvec3 = OpTypeVector %uint 3
        inst(32, &[5, 1, 4]),            // OpTypePointer Input %uvec3
        inst(59, &[5, 6, 1]),            // %gid = OpVariable Input
        inst(29, &[7, 3]),               // %arr = OpTypeRuntimeArray %uint
        inst(30, &[8, 7]),               // %block = OpTypeStruct %arr
        inst(32, &[9, 2, 8]),            // OpTypePointer Uniform %block
        inst(59, &[9, 10, 2]),           // %buf = OpVariable Uniform
        inst(32, &[11, 2, 3]),           // OpTypePointer Uniform %uint
        inst(32, &[12, 1, 3]),           // OpTypePointer Input %uint
        inst(43, &[3, 13, 0]),           // %c0 = OpConstant %uint 0
        inst(43, &[3, 14, 1]),           // %c1
        inst(43, &[3, 15, 2]),           // %c2
        inst(54, &[1, 16, 0, 2]),        // %main = OpFunction
        inst(248, &[17]),                // OpLabel
        inst(65, &[12, 18, 6, 13]),      // %xptr = OpAccessChain %gid 0
        inst(61, &[3, 19, 18]),          // %x = OpLoad
        inst(132, &[3, 20, 19, 15]),     // %m = OpIMul %x %c2
        inst(128, &[3, 21, 20, 14]),     // %v = OpIAdd %m %c1
        inst(65, &[11, 22, 10, 13, 19]), // %dst = OpAccessChain %buf 0 %x
        inst(62, &[22, 21]),             // OpStore %dst %v
        inst(253, &[]),                  // OpReturn
        inst(56, &[]),                   // OpFunctionEnd
    ] {
        m.extend(part);
    }
    m
}

#[test]
fn compute_dispatch_through_the_layout_code() {
    let Some(host) = headless() else {
        println!("no Vulkan device: skipped");
        return;
    };
    let memory = Allocator::new(&host);
    let device = &host.device;

    // One root UAV at u0 in space 1: set 0, binding 0.
    let params = [Param {
        kind: ParamKind::Uav {
            register: 0,
            space: 1,
        },
        visibility: Visibility::All,
    }];
    let plan = vk_root::plan(&params).unwrap();
    // SAFETY: a plain query.
    let limits = unsafe {
        host.instance
            .get_physical_device_properties(host.physical_device)
            .limits
    };
    let layout = host
        .create_layout_from_plan(
            &plan,
            &|_| vk::DescriptorType::STORAGE_BUFFER,
            false,
            DEFAULT_MAX_UNBOUNDED,
            limits.max_push_constants_size,
            None,
            None,
        )
        .unwrap();
    assert_eq!(layout.set_layouts.len(), 1);

    let module = host.create_shader_module(&compute_module()).unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module.handle)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout.pipeline_layout);
    // SAFETY: `info` and what it points to outlive the call.
    let pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)
            .unwrap()[0]
    };

    const N: usize = 256;
    let output = memory
        .create_buffer(
            (N * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            Location::DeviceLocal,
        )
        .unwrap();

    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    // SAFETY: valid descriptions, live handles; everything is destroyed
    // below after the work has been waited for.
    unsafe {
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .unwrap();
        let set = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layout.set_layouts),
            )
            .unwrap()[0];
        let buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(output.buffer)
            .range(vk::WHOLE_SIZE)];
        device.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buffer_info)],
            &[],
        );

        let mut commands = host.create_command_context().unwrap();
        device.cmd_bind_pipeline(commands.buffer, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(
            commands.buffer,
            vk::PipelineBindPoint::COMPUTE,
            layout.pipeline_layout,
            0,
            &[set],
            &[],
        );
        device.cmd_dispatch(commands.buffer, (N / 64) as u32, 1, 1);
        commands.end().unwrap();
        host.submit_command_buffers(&[commands.buffer]).unwrap();

        let bytes = read_back(&host, &memory, &output, N * 4);
        let got: Vec<u32> = bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want: Vec<u32> = (0..N as u32).map(|i| i * 2 + 1).collect();
        assert_eq!(got, want);

        device.destroy_pipeline(pipeline, None);
        device.destroy_descriptor_pool(pool, None);
    }
}

/// Words of a SPIR-V 1.0 module from instruction pieces.
fn spirv_inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut words = vec![((operands.len() as u32 + 1) << 16) | op];
    words.extend_from_slice(operands);
    words
}

fn spirv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A vertex shader that draws one triangle covering the whole target,
/// from the vertex index alone: (-1,-1), (3,-1), (-1,3).
fn fullscreen_vertex() -> Vec<u32> {
    let f = f32::to_bits;
    // 1 void, 2 fn, 3 float, 4 uint, 5 vec4, 6 ptr Output vec4, 7 ptr Input
    // uint, 8 position, 9 vertex index, 10 uint 1, 11 float 4, 12 float 1,
    // 13 float 0, 14 main, 15 label, 16.. values.
    let mut entry = vec![0, 14];
    entry.extend(spirv_string("main"));
    entry.extend([8, 9]);
    let mut m = vec![0x0723_0203, 0x0001_0000, 0, 30, 0];
    for part in [
        spirv_inst(17, &[1]),
        spirv_inst(14, &[0, 1]),
        spirv_inst(15, &entry),
        spirv_inst(71, &[8, 11, 0]),  // Position
        spirv_inst(71, &[9, 11, 42]), // VertexIndex
        spirv_inst(19, &[1]),
        spirv_inst(33, &[2, 1]),
        spirv_inst(22, &[3, 32]),
        spirv_inst(21, &[4, 32, 0]),
        spirv_inst(23, &[5, 3, 4]),
        spirv_inst(32, &[6, 3, 5]),
        spirv_inst(32, &[7, 1, 4]),
        spirv_inst(59, &[6, 8, 3]),
        spirv_inst(59, &[7, 9, 1]),
        spirv_inst(43, &[4, 10, 1]),
        spirv_inst(43, &[3, 11, f(4.0)]),
        spirv_inst(43, &[3, 12, f(1.0)]),
        spirv_inst(43, &[3, 13, f(0.0)]),
        spirv_inst(54, &[1, 14, 0, 2]),
        spirv_inst(248, &[15]),
        spirv_inst(61, &[4, 16, 9]),       // i
        spirv_inst(199, &[4, 17, 16, 10]), // i & 1
        spirv_inst(194, &[4, 18, 16, 10]), // i >> 1
        spirv_inst(112, &[3, 19, 17]),     // float
        spirv_inst(112, &[3, 20, 18]),
        spirv_inst(133, &[3, 21, 19, 11]), // * 4
        spirv_inst(133, &[3, 22, 20, 11]),
        spirv_inst(131, &[3, 23, 21, 12]), // - 1
        spirv_inst(131, &[3, 24, 22, 12]),
        spirv_inst(80, &[5, 25, 23, 24, 13, 12]),
        spirv_inst(62, &[8, 25]),
        spirv_inst(253, &[]),
        spirv_inst(56, &[]),
    ] {
        m.extend(part);
    }
    m
}

/// A fragment shader writing one constant colour to location 0.
fn constant_fragment(rgba: [f32; 4]) -> Vec<u32> {
    // 1 void, 2 fn, 3 float, 4 vec4, 5 ptr Output vec4, 6 out colour,
    // 7..10 components, 11 colour, 12 main, 13 label.
    let mut entry = vec![4, 12];
    entry.extend(spirv_string("main"));
    entry.push(6);
    let mut m = vec![0x0723_0203, 0x0001_0000, 0, 20, 0];
    for part in [
        spirv_inst(17, &[1]),
        spirv_inst(14, &[0, 1]),
        spirv_inst(15, &entry),
        spirv_inst(16, &[12, 7]),    // OriginUpperLeft
        spirv_inst(71, &[6, 30, 0]), // Location 0
        spirv_inst(19, &[1]),
        spirv_inst(33, &[2, 1]),
        spirv_inst(22, &[3, 32]),
        spirv_inst(23, &[4, 3, 4]),
        spirv_inst(32, &[5, 3, 4]),
        spirv_inst(59, &[5, 6, 3]),
        spirv_inst(43, &[3, 7, rgba[0].to_bits()]),
        spirv_inst(43, &[3, 8, rgba[1].to_bits()]),
        spirv_inst(43, &[3, 9, rgba[2].to_bits()]),
        spirv_inst(43, &[3, 10, rgba[3].to_bits()]),
        spirv_inst(44, &[4, 11, 7, 8, 9, 10]),
        spirv_inst(54, &[1, 12, 0, 2]),
        spirv_inst(248, &[13]),
        spirv_inst(62, &[6, 11]),
        spirv_inst(253, &[]),
        spirv_inst(56, &[]),
    ] {
        m.extend(part);
    }
    m
}

#[test]
fn a_triangle_is_drawn_with_dynamic_rendering_and_read_back() {
    let Some(host) = headless() else {
        println!("no Vulkan device: skipped");
        return;
    };
    let memory = Allocator::new(&host);
    let device = &host.device;
    const W: u32 = 64;
    const H: u32 = 48;
    let format = vk::Format::R8G8B8A8_UNORM;

    let layout_info = vk::PipelineLayoutCreateInfo::default();
    // SAFETY: a plain creation; destroyed below.
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None).unwrap() };
    let vs = fullscreen_vertex();
    let fs = constant_fragment([1.0, 0.5, 0.25, 1.0]);
    let formats = [format];
    let pipeline = host
        .create_graphics(&GraphicsDesc::simple(&vs, &fs, layout, &formats))
        .unwrap();

    let image = memory
        .create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: W,
                    height: H,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            Location::DeviceLocal,
        )
        .unwrap();
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(range);
    // SAFETY: valid description; destroyed below.
    let view = unsafe { device.create_image_view(&view_info, None).unwrap() };
    let readback = memory
        .create_buffer(
            u64::from(W * H * 4),
            vk::BufferUsageFlags::TRANSFER_DST,
            Location::Readback,
        )
        .unwrap();

    let barrier = |old, new, src_stage, src_access, dst_stage, dst_access| {
        vk::ImageMemoryBarrier2::default()
            .old_layout(old)
            .new_layout(new)
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .image(image.image)
            .subresource_range(range)
    };
    let mut commands = host.create_command_context().unwrap();
    // SAFETY: the context is recording; every handle lives until the wait.
    unsafe {
        let to_draw = [barrier(
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        )];
        device.cmd_pipeline_barrier2(
            commands.buffer,
            &vk::DependencyInfo::default().image_memory_barriers(&to_draw),
        );
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: W,
                height: H,
            },
        };
        device.cmd_begin_rendering(
            commands.buffer,
            &vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&attachments),
        );
        device.cmd_bind_pipeline(
            commands.buffer,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline.pipeline,
        );
        // Draw only the left half: the scissor is honoured.
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        device.cmd_set_viewport(commands.buffer, 0, &[viewport]);
        device.cmd_set_scissor(
            commands.buffer,
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: W / 2,
                    height: H,
                },
            }],
        );
        device.cmd_draw(commands.buffer, 3, 1, 0, 0);
        device.cmd_end_rendering(commands.buffer);

        let to_copy = [barrier(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        )];
        device.cmd_pipeline_barrier2(
            commands.buffer,
            &vk::DependencyInfo::default().image_memory_barriers(&to_copy),
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            });
        device.cmd_copy_image_to_buffer(
            commands.buffer,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[region],
        );
        commands.end().unwrap();
    }
    host.submit_command_buffers(&[commands.buffer]).unwrap();

    let mut pixels = vec![0u8; (W * H * 4) as usize];
    readback.read(0, &mut pixels).unwrap();
    let at = |x: u32, y: u32| {
        let i = ((y * W + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    // Inside the scissor: the shader's colour (1, 0.5, 0.25).
    for (x, y) in [(2, 2), (10, 20), (W / 2 - 1, H - 1)] {
        let p = at(x, y);
        assert_eq!(p[0], 255, "red at {x},{y}");
        assert!((126..=129).contains(&p[1]), "green at {x},{y}: {}", p[1]);
        assert!((63..=65).contains(&p[2]), "blue at {x},{y}: {}", p[2]);
        assert_eq!(p[3], 255);
    }
    // Outside it: the clear colour, untouched.
    for (x, y) in [(W / 2, 0), (W - 1, H - 1)] {
        assert_eq!(at(x, y), [0, 0, 0, 255], "clear at {x},{y}");
    }

    // SAFETY: the work was waited for.
    unsafe {
        device.destroy_image_view(view, None);
        device.destroy_pipeline_layout(layout, None);
    }
}

/// A colour and a depth target, two pipelines, the pixels and depths read
/// back: the first draw (left half, depth write on) passes against the
/// cleared 1.0 and writes 0.0; the second (whole target, depth write off,
/// LESS) is rejected where the first wrote and passes elsewhere.
#[test]
fn a_triangle_is_depth_tested_against_a_depth_target_and_read_back() {
    let Some(host) = headless() else {
        println!("no Vulkan device: skipped");
        return;
    };
    let memory = Allocator::new(&host);
    let device = &host.device;
    const W: u32 = 32;
    const H: u32 = 16;
    let format = vk::Format::R8G8B8A8_UNORM;
    let depth_format = vk::Format::D32_SFLOAT;

    let layout_info = vk::PipelineLayoutCreateInfo::default();
    // SAFETY: a plain creation; destroyed below.
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None).unwrap() };
    let vs = fullscreen_vertex();
    let red = constant_fragment([1.0, 0.0, 0.0, 1.0]);
    let green = constant_fragment([0.0, 1.0, 0.0, 1.0]);
    let formats = [format];
    let mut first = GraphicsDesc::simple(&vs, &red, layout, &formats);
    first.depth_format = depth_format;
    first.depth_test = true;
    first.depth_write = true;
    first.depth_compare = vk::CompareOp::LESS;
    let mut second = GraphicsDesc::simple(&vs, &green, layout, &formats);
    second.depth_format = depth_format;
    second.depth_test = true;
    second.depth_write = false;
    second.depth_compare = vk::CompareOp::LESS;
    let first = host.create_graphics(&first).unwrap();
    let second = host.create_graphics(&second).unwrap();

    let target = |format, usage, aspect| {
        let image = memory
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: W,
                        height: H,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                Location::DeviceLocal,
            )
            .unwrap();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(1)
            .layer_count(1);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(range);
        // SAFETY: valid description; destroyed below.
        let view = unsafe { device.create_image_view(&view_info, None).unwrap() };
        (image, view, range)
    };
    let (color, color_view, color_range) = target(
        format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT,
        vk::ImageAspectFlags::COLOR,
    );
    let (depth, depth_view, depth_range) = target(
        depth_format,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        vk::ImageAspectFlags::DEPTH,
    );
    let texels = u64::from(W * H * 4);
    let readback = memory
        .create_buffer(
            texels * 2,
            vk::BufferUsageFlags::TRANSFER_DST,
            Location::Readback,
        )
        .unwrap();

    let mut commands = host.create_command_context().unwrap();
    // SAFETY: the context is recording; every handle lives until the wait.
    unsafe {
        let to_draw = [
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .image(color.image)
                .subresource_range(color_range),
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .image(depth.image)
                .subresource_range(depth_range),
        ];
        device.cmd_pipeline_barrier2(
            commands.buffer,
            &vk::DependencyInfo::default().image_memory_barriers(&to_draw),
        );
        let colors = [vk::RenderingAttachmentInfo::default()
            .image_view(color_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });
        let whole = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: W,
                height: H,
            },
        };
        device.cmd_begin_rendering(
            commands.buffer,
            &vk::RenderingInfo::default()
                .render_area(whole)
                .layer_count(1)
                .color_attachments(&colors)
                .depth_attachment(&depth_attachment),
        );
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        device.cmd_set_viewport(commands.buffer, 0, &[viewport]);
        let mut left = whole;
        left.extent.width = W / 2;
        device.cmd_bind_pipeline(
            commands.buffer,
            vk::PipelineBindPoint::GRAPHICS,
            first.pipeline,
        );
        device.cmd_set_scissor(commands.buffer, 0, &[left]);
        device.cmd_draw(commands.buffer, 3, 1, 0, 0);
        device.cmd_bind_pipeline(
            commands.buffer,
            vk::PipelineBindPoint::GRAPHICS,
            second.pipeline,
        );
        device.cmd_set_scissor(commands.buffer, 0, &[whole]);
        device.cmd_draw(commands.buffer, 3, 1, 0, 0);
        device.cmd_end_rendering(commands.buffer);

        let to_copy = [
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .image(color.image)
                .subresource_range(color_range),
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .image(depth.image)
                .subresource_range(depth_range),
        ];
        device.cmd_pipeline_barrier2(
            commands.buffer,
            &vk::DependencyInfo::default().image_memory_barriers(&to_copy),
        );
        let extent = vk::Extent3D {
            width: W,
            height: H,
            depth: 1,
        };
        let region = |aspect, offset| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .layer_count(1),
                )
                .image_extent(extent)
        };
        device.cmd_copy_image_to_buffer(
            commands.buffer,
            color.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[region(vk::ImageAspectFlags::COLOR, 0)],
        );
        device.cmd_copy_image_to_buffer(
            commands.buffer,
            depth.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[region(vk::ImageAspectFlags::DEPTH, texels)],
        );
        commands.end().unwrap();
    }
    host.submit_command_buffers(&[commands.buffer]).unwrap();

    let mut bytes = vec![0u8; (texels * 2) as usize];
    readback.read(0, &mut bytes).unwrap();
    let pixel = |x: u32, y: u32| {
        let i = ((y * W + x) * 4) as usize;
        [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
    };
    let depth_at = |x: u32, y: u32| {
        let i = (texels + u64::from((y * W + x) * 4)) as usize;
        f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
    };
    for y in [0, H / 2, H - 1] {
        for x in [0, W / 4, W / 2 - 1] {
            assert_eq!(pixel(x, y), [255, 0, 0, 255], "first draw kept at {x},{y}");
            assert_eq!(depth_at(x, y), 0.0, "first draw's depth at {x},{y}");
        }
        for x in [W / 2, W - 1] {
            assert_eq!(pixel(x, y), [0, 255, 0, 255], "second draw at {x},{y}");
            assert_eq!(depth_at(x, y), 1.0, "cleared depth kept at {x},{y}");
        }
    }

    // SAFETY: the work was waited for.
    unsafe {
        device.destroy_image_view(color_view, None);
        device.destroy_image_view(depth_view, None);
        device.destroy_pipeline_layout(layout, None);
    }
}

/// A console compute program (`s_endpgm` alone), through the whole chain:
/// the translator's DXIL, `dxil-spirv`'s SPIR-V, a Vulkan compute pipeline,
/// a dispatch. Skips without a device or without the converter
/// (`VICTORY_DXIL_SPIRV`).
#[test]
fn a_console_compute_program_runs_through_dxil_spirv() {
    use victory_shader::emit::spirv::Api;
    use victory_shader::native::{ComputeIo, NativeProgram, StageIo};
    use victory_shader::{Container, HwStage, io, ir, resource, structure};

    let Some(host) = headless() else {
        eprintln!("no Vulkan device; skipped");
        return;
    };
    let api = match Api::load() {
        Ok(api) => api,
        Err(e) => {
            eprintln!("{e}; skipped");
            return;
        }
    };
    let words = [0xBF81_0000u32]; // s_endpgm
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 1,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 0,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    // An empty container: "DXBC", checksum, version 1, size, no parts.
    let mut container = b"DXBC".to_vec();
    container.extend([0u8; 16]);
    container.extend(1u32.to_le_bytes());
    container.extend(32u32.to_le_bytes());
    container.extend(0u32.to_le_bytes());
    let c = Container::parse(&container).unwrap();
    let shader = victory_shader::emit::emit(&c, &native, &p, &st, &io, &res).unwrap();

    // SAFETY: a plain query.
    let limits = unsafe {
        host.instance
            .get_physical_device_properties(host.physical_device)
    }
    .limits;
    let compute = host
        .create_compute_from_host_shader(&api, &shader, false, limits.max_push_constants_size, None)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut commands = host.create_command_context().unwrap();
    // SAFETY: recording since creation; the pipeline lives past the wait.
    unsafe {
        host.record_compute_dispatch(commands.buffer, &compute, &[], &[0; 4], [1, 1, 1]);
        commands.end().unwrap();
    }
    host.submit_command_buffers(&[commands.buffer]).unwrap();
}

/// A console compute program that stores through a descriptor table (as the
/// title's do): the translator reaches the table's UAV through the view
/// heap, which `dxil-spirv` takes only with the heaps' sets in the map, and
/// the Vulkan pipeline is made with the heaps' layouts.
#[test]
fn a_table_store_becomes_a_pipeline_over_the_heap() {
    use victory_shader::emit::spirv::{self, Api};
    use victory_shader::native::{ComputeIo, NativeProgram, RootParam, StageIo};
    use victory_shader::{
        Container, HwStage, ResourceType, RootType, UsedResource, io, ir, resource, structure,
    };

    let Some(host) = headless() else {
        eprintln!("no Vulkan device; skipped");
        return;
    };
    let Ok(api) = Api::load() else {
        eprintln!("no dxil-spirv; skipped");
        return;
    };
    // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0; v_lshlrev_b32 v3, 2, v0;
    // buffer_store_dword v1, v3, s[8:11], 0 offen; s_endpgm
    let words = [
        0xBE81_0380u32,
        0xF408_0200,
        0xFA00_0000,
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
    let shader = victory_shader::emit::emit(&c, &native, &p, &st, &io, &res).unwrap();

    // Without the heaps' sets the converter refuses the heap access.
    let refused = spirv::convert(
        &api,
        &shader.dxil,
        None,
        Some(&spirv::BindingMap::default()),
    )
    .unwrap_err();
    assert!(
        refused.to_string().contains("space 4294967295"),
        "{refused}"
    );

    let Some(heap) = host.create_heap_layouts().unwrap() else {
        eprintln!("no descriptor indexing; skipped");
        return;
    };
    // SAFETY: a plain query.
    let limits = unsafe {
        host.instance
            .get_physical_device_properties(host.physical_device)
    }
    .limits;
    let compute = host
        .create_compute_from_host_shader(
            &api,
            &shader,
            false,
            limits.max_push_constants_size,
            Some(&heap),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(compute.pipeline != vk::Pipeline::null());
}
