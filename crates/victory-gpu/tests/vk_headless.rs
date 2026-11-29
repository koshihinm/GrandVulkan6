#![cfg(feature = "vulkan-backend")]
//! Runs the Vulkan backend's own code on a real device with no window:
//! memory allocation, a staged buffer round trip, and a compute dispatch
//! through the layout code. Skips (prints why and passes) when the machine
//! has no Vulkan device.
//!
//! cargo test -p victory-gpu --features vulkan-backend --test vk_headless -- --nocapture

use std::sync::Arc;

use ash::khr::{surface, win32_surface};
use ash::{Entry, vk};
use victory_gpu::vk_host::{QueueFamilies, VkHost};
use victory_gpu::vk_layout::DEFAULT_MAX_UNBOUNDED;
use victory_gpu::vk_memory::{Allocator, Location, VkBuffer};
use victory_gpu::vk_root::{self, Param, ParamKind, Visibility};

/// A [`VkHost`] with no surface or swapchain, on the first device found.
fn headless() -> Option<VkHost> {
    let entry = ENTRY()?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: plain creation with valid, live arguments.
    let instance = unsafe { entry.create_instance(&info, None).ok()? };
    // SAFETY: as above.
    let physical_device = unsafe { instance.enumerate_physical_devices().ok()? }
        .into_iter()
        .next()?;
    // SAFETY: as above.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let want = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let family = families.iter().position(|f| f.queue_flags.contains(want))? as u32;
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
    // SAFETY: as above.
    let device = unsafe { instance.create_device(physical_device, &info, None).ok()? };
    // SAFETY: the queue exists: family `family`, index 0.
    let queue = unsafe { device.get_device_queue(family, 0) };
    Some(VkHost {
        surface_loader: surface::Instance::new(&entry, &instance),
        win32_surface_loader: win32_surface::Instance::new(&entry, &instance),
        entry,
        instance,
        surface: None,
        physical_device,
        device,
        queues: QueueFamilies {
            graphics: family,
            transfer: family,
            present: family,
        },
        graphics_queue: queue,
        transfer_queue: queue,
        present_queue: queue,
        swapchain: None,
        uploader: None,
        present: None,
    })
}

/// The Vulkan loader.
#[allow(non_snake_case)]
fn ENTRY() -> Option<Entry> {
    // SAFETY: loading the system's Vulkan loader.
    unsafe { Entry::load().ok() }
}

/// What the GPU holds in `src`, brought back through a readback buffer.
fn read_back(host: &VkHost, memory: &Arc<Allocator>, src: &VkBuffer, len: usize) -> Vec<u8> {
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
        while bytes.len() % 4 != 0 {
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
