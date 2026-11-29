#![cfg(feature = "vulkan-backend")]

use ash::{
    khr::{surface, swapchain, win32_surface},
    vk, Device, Entry, Instance,
};
use std::ffi::CString;

pub struct QueueFamilies {
    pub graphics: u32,
    pub transfer: u32,
    pub present: u32,
}

pub struct SwapchainState {
    pub loader: swapchain::Device,
    pub handle: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
}

pub struct StagingUploader {
    pub pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub capacity: vk::DeviceSize,
}
// Synchronization and command resources for the first single-frame presenter.
pub struct PresentContext {
    pub pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    pub image_available: vk::Semaphore,
    pub render_finished: vk::Semaphore,
    pub fence: vk::Fence,
}

/// An independently owned Vulkan command pool and primary command buffer.
pub struct VkCommandContext {
    device: Device,
    pub pool: vk::CommandPool,
    pub buffer: vk::CommandBuffer,
}

impl VkCommandContext {
    /// Reset only after all submissions using this context have completed.
    pub unsafe fn reset(&mut self) -> Result<(), vk::Result> {
        unsafe {
            self.device.reset_command_pool(
                self.pool,
                vk::CommandPoolResetFlags::empty(),
            )
        }
    }

    pub unsafe fn begin(&mut self) -> Result<(), vk::Result> {
        let info = vk::CommandBufferBeginInfo::default();
        unsafe { self.device.begin_command_buffer(self.buffer, &info) }
    }

    pub unsafe fn end(&mut self) -> Result<(), vk::Result> {
        unsafe { self.device.end_command_buffer(self.buffer) }
    }
}

impl Drop for VkCommandContext {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
        }
    }
}


// An owned, device-local Vulkan image allocation.
pub struct VkImageAllocation {
    device: Device,
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: Option<vk::ImageView>,
}

impl VkImageAllocation {
    /// Create an image view owned by this allocation.
    pub unsafe fn create_view(
        &mut self,
        format: vk::Format,
        view_type: vk::ImageViewType,
        aspect: vk::ImageAspectFlags,
    ) -> Result<vk::ImageView, vk::Result> {
        if let Some(view) = self.view {
            return Ok(view);
        }

        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);

        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(format)
            .subresource_range(range);

        let view = unsafe { self.device.create_image_view(&info, None)? };
        self.view = Some(view);
        Ok(view)
    }
}

impl Drop for VkImageAllocation {
    fn drop(&mut self) {
        unsafe {
            if let Some(view) = self.view.take() {
                self.device.destroy_image_view(view, None);
            }
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// Owned Vulkan shader module. Drop before destroying its VkHost.
pub struct VkShaderModule {
    device: Device,
    pub handle: vk::ShaderModule,
}

impl Drop for VkShaderModule {
    fn drop(&mut self) {
        unsafe { self.device.destroy_shader_module(self.handle, None) };
    }
}

pub struct VkDescriptorSetLayout {
    device: Device,
    pub handle: vk::DescriptorSetLayout,
}

impl Drop for VkDescriptorSetLayout {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_descriptor_set_layout(self.handle, None);
        }
    }
}

pub struct VkDescriptorPool {
    device: Device,
    pub handle: vk::DescriptorPool,
}

impl VkDescriptorPool {
    pub unsafe fn allocate_sets(
        &self,
        layouts: &[vk::DescriptorSetLayout],
    ) -> Result<Vec<vk::DescriptorSet>, vk::Result> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.handle)
            .set_layouts(layouts);
        unsafe { self.device.allocate_descriptor_sets(&info) }
    }
}

impl Drop for VkDescriptorPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_descriptor_pool(self.handle, None) };
    }
}

pub struct VkPipelineLayout {
    device: Device,
    pub handle: vk::PipelineLayout,
}

impl Drop for VkPipelineLayout {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline_layout(self.handle, None) };
    }
}

pub struct VkPipeline {
    device: Device,
    pub handle: vk::Pipeline,
}

impl Drop for VkPipeline {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.handle, None) };
    }
}
pub struct VkHost {
    pub entry: Entry,
    pub instance: Instance,
    pub surface_loader: surface::Instance,
    pub win32_surface_loader: win32_surface::Instance,
    pub surface: Option<vk::SurfaceKHR>,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    pub queues: QueueFamilies,
    pub graphics_queue: vk::Queue,
    pub transfer_queue: vk::Queue,
    pub present_queue: vk::Queue,
    pub swapchain: Option<SwapchainState>,
    pub uploader: Option<StagingUploader>,
    pub present: Option<PresentContext>,
}

impl VkHost {
    /// Create a shader module from validated SPIR-V words.
    pub fn create_shader_module(
        &self,
        spirv: &[u32],
    ) -> Result<VkShaderModule, vk::Result> {
        if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        let handle = unsafe { self.device.create_shader_module(&info, None)? };

        Ok(VkShaderModule {
            device: self.device.clone(),
            handle,
        })
    }

    pub fn create_descriptor_set_layout(
        &self,
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    ) -> Result<VkDescriptorSetLayout, vk::Result> {
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(bindings);
        let handle = unsafe {
            self.device.create_descriptor_set_layout(&info, None)?
        };

        Ok(VkDescriptorSetLayout {
            device: self.device.clone(),
            handle,
        })
    }

    pub fn create_descriptor_pool(
        &self,
        max_sets: u32,
        sizes: &[vk::DescriptorPoolSize],
        flags: vk::DescriptorPoolCreateFlags,
    ) -> Result<VkDescriptorPool, vk::Result> {
        if max_sets == 0 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(flags)
            .max_sets(max_sets)
            .pool_sizes(sizes);
        let handle = unsafe {
            self.device.create_descriptor_pool(&info, None)?
        };

        Ok(VkDescriptorPool {
            device: self.device.clone(),
            handle,
        })
    }

    pub fn create_pipeline_layout(
        &self,
        set_layouts: &[vk::DescriptorSetLayout],
        push_constants: &[vk::PushConstantRange],
    ) -> Result<VkPipelineLayout, vk::Result> {
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(set_layouts)
            .push_constant_ranges(push_constants);
        let handle = unsafe {
            self.device.create_pipeline_layout(&info, None)?
        };

        Ok(VkPipelineLayout {
            device: self.device.clone(),
            handle,
        })
    }

    pub fn create_compute_pipeline(
        &self,
        layout: &VkPipelineLayout,
        shader: &VkShaderModule,
        entry: &std::ffi::CStr,
    ) -> Result<VkPipeline, vk::Result> {
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader.handle)
            .name(entry);

        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.handle);

        let handles = unsafe {
            self.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[info],
                None,
            )
        };

        match handles {
            Ok(mut handles) => Ok(VkPipeline {
                device: self.device.clone(),
                handle: handles.remove(0),
            }),
            Err((partial, error)) => {
                unsafe {
                    for handle in partial {
                        self.device.destroy_pipeline(handle, None);
                    }
                }
                Err(error)
            }
        }
    }

    pub fn create_graphics_pipelines(
        &self,
        infos: &[vk::GraphicsPipelineCreateInfo<'_>],
    ) -> Result<Vec<VkPipeline>, vk::Result> {
        let handles = unsafe {
            self.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                infos,
                None,
            )
        };

        match handles {
            Ok(handles) => Ok(handles
                .into_iter()
                .map(|handle| VkPipeline {
                    device: self.device.clone(),
                    handle,
                })
                .collect()),
            Err((partial, error)) => {
                unsafe {
                    for handle in partial {
                        self.device.destroy_pipeline(handle, None);
                    }
                }
                Err(error)
            }
        }
    }

    /// Bind a compute pipeline and descriptor sets, then dispatch workgroups.
    pub unsafe fn cmd_dispatch(
        &self,
        commands: vk::CommandBuffer,
        pipeline: &VkPipeline,
        layout: &VkPipelineLayout,
        sets: &[vk::DescriptorSet],
        groups: [u32; 3],
    ) {
        unsafe {
            self.device.cmd_bind_pipeline(
                commands,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.handle,
            );

            if !sets.is_empty() {
                self.device.cmd_bind_descriptor_sets(
                    commands,
                    vk::PipelineBindPoint::COMPUTE,
                    layout.handle,
                    0,
                    sets,
                    &[],
                );
            }

            self.device.cmd_dispatch(
                commands,
                groups[0],
                groups[1],
                groups[2],
            );
        }
    }
    pub unsafe fn new(
        app_name: &str,
        hwnd: windows::Win32::Foundation::HWND,
        hinstance: windows::Win32::Foundation::HINSTANCE,
    ) -> Result<Self, vk::Result> {
        let entry = unsafe {
            Entry::load().map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?
        };

        let c_app_name = CString::new(app_name)
            .unwrap_or_else(|_| CString::new("victory").unwrap());

        let app_info = vk::ApplicationInfo::default()
            .application_name(c_app_name.as_c_str())
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"victory")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let instance_extensions = [
            surface::NAME.as_ptr(),
            win32_surface::NAME.as_ptr(),
        ];

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_extensions);

        let instance = unsafe {
            entry.create_instance(&create_info, None)?
        };

        let surface_loader = surface::Instance::new(&entry, &instance);
        let win32_surface_loader =
            win32_surface::Instance::new(&entry, &instance);

        // Create the presentation surface before selecting a GPU or queues.
        let surface_info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance.0 as isize)
            .hwnd(hwnd.0 as isize);

        let surface_handle = unsafe {
            win32_surface_loader.create_win32_surface(&surface_info, None)?
        };

        let physical_devices = unsafe {
            instance.enumerate_physical_devices()?
        };

        let mut selected = None;

        for physical_device in physical_devices {
            let properties = unsafe {
                instance.get_physical_device_properties(physical_device)
            };

            // Reject GPUs that cannot support the bindless descriptor model.
            let mut descriptor_features =
                vk::PhysicalDeviceDescriptorIndexingFeatures::default();
            // `push_next` takes the builder by value and returns it: the
            // result has to be kept, or the chain is never attached (the
            // builders are `Copy`, so a discarded result compiles).
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut descriptor_features)
                .push_next(&mut features13);

            unsafe {
                instance.get_physical_device_features2(
                    physical_device,
                    &mut features,
                );
            }

            let descriptor_indexing_supported = features13.dynamic_rendering == vk::TRUE
                && features13.synchronization2 == vk::TRUE
                && descriptor_features.runtime_descriptor_array == vk::TRUE
                && descriptor_features.descriptor_binding_partially_bound == vk::TRUE
                && descriptor_features.descriptor_binding_variable_descriptor_count == vk::TRUE
                && descriptor_features.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
                && descriptor_features.shader_storage_image_array_non_uniform_indexing == vk::TRUE
                && descriptor_features.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE
                && descriptor_features.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE
                && descriptor_features.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
                && descriptor_features.descriptor_binding_storage_image_update_after_bind == vk::TRUE
                && descriptor_features.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE
                && descriptor_features.descriptor_binding_uniform_buffer_update_after_bind == vk::TRUE;

            if !descriptor_indexing_supported {
                continue;
            }

            let queue_props = unsafe {
                instance.get_physical_device_queue_family_properties(
                    physical_device,
                )
            };

            let mut graphics = None;
            let mut transfer = None;
            let mut present = None;

            for (index, family) in queue_props.iter().enumerate() {
                if family.queue_count == 0 {
                    continue;
                }

                let index = index as u32;

                if graphics.is_none()
                    && family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    graphics = Some(index);
                }

                if transfer.is_none()
                    && family.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    transfer = Some(index);
                }

                let supports_present = unsafe {
                    surface_loader.get_physical_device_surface_support(
                        physical_device,
                        index,
                        surface_handle,
                    )?
                };

                if supports_present && present.is_none() {
                    present = Some(index);
                }
            }

            if let (Some(graphics), Some(present)) = (graphics, present) {
                let transfer = transfer.unwrap_or(graphics);

                let candidate = (
                    physical_device,
                    graphics,
                    transfer,
                    present,
                    properties.device_type,
                );

                let prefer_discrete =
                    properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;

                if selected.is_none()
                    || prefer_discrete
                {
                    selected = Some(candidate);
                }

                if prefer_discrete {
                    break;
                }
            }
        }

        let (
            physical_device,
            graphics_idx,
            transfer_idx,
            present_idx,
            _device_type,
        ) = selected.ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;

        let mut unique_indices = vec![
            graphics_idx,
            transfer_idx,
            present_idx,
        ];

        unique_indices.sort_unstable();
        unique_indices.dedup();

        let priorities = [1.0_f32];

        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo> =
            unique_indices
                .iter()
                .map(|&index| {
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(index)
                        .queue_priorities(&priorities)
                })
                .collect();

        let mut enabled_descriptor_indexing =
            vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        enabled_descriptor_indexing.runtime_descriptor_array = vk::TRUE;
        enabled_descriptor_indexing.descriptor_binding_partially_bound = vk::TRUE;
        enabled_descriptor_indexing.descriptor_binding_variable_descriptor_count = vk::TRUE;
        enabled_descriptor_indexing.shader_sampled_image_array_non_uniform_indexing = vk::TRUE;
        enabled_descriptor_indexing.shader_storage_image_array_non_uniform_indexing = vk::TRUE;
        enabled_descriptor_indexing.shader_storage_buffer_array_non_uniform_indexing = vk::TRUE;
        enabled_descriptor_indexing.shader_uniform_buffer_array_non_uniform_indexing = vk::TRUE;
        enabled_descriptor_indexing.descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
        enabled_descriptor_indexing.descriptor_binding_storage_image_update_after_bind = vk::TRUE;
        enabled_descriptor_indexing.descriptor_binding_storage_buffer_update_after_bind = vk::TRUE;
        enabled_descriptor_indexing.descriptor_binding_uniform_buffer_update_after_bind = vk::TRUE;

        // Rendering without render passes and the newer barrier and submit
        // calls: the graphics path records with both.
        let mut enabled_13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);

        let device_extensions = [swapchain::NAME.as_ptr()];

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&device_extensions)
            .push_next(&mut enabled_descriptor_indexing)
            .push_next(&mut enabled_13);

        let device = unsafe {
            instance.create_device(
                physical_device,
                &device_create_info,
                None,
            )?
        };

        let graphics_queue = unsafe {
            device.get_device_queue(graphics_idx, 0)
        };

        let transfer_queue = unsafe {
            device.get_device_queue(transfer_idx, 0)
        };

        let present_queue = unsafe {
            device.get_device_queue(present_idx, 0)
        };

        let mut host = Self {
            entry,
            instance,
            surface_loader,
            win32_surface_loader,
            surface: Some(surface_handle),
            physical_device,
            device,
            queues: QueueFamilies {
                graphics: graphics_idx,
                transfer: transfer_idx,
                present: present_idx,
            },
            graphics_queue,
            transfer_queue,
            present_queue,
            swapchain: None,
            uploader: None,
            present: None,
        };

        host.uploader = Some(unsafe {
            host.init_staging_uploader(16 * 1024 * 1024)?
        });

        Ok(host)
    }

    /// Create a command context with its own graphics-family command pool.
    pub fn create_command_context(&self) -> Result<VkCommandContext, vk::Result> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.queues.graphics)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        let pool = unsafe {
            self.device.create_command_pool(&pool_info, None)?
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);

        let buffers = match unsafe {
            self.device.allocate_command_buffers(&alloc_info)
        } {
            Ok(buffers) => buffers,
            Err(error) => {
                unsafe { self.device.destroy_command_pool(pool, None) };
                return Err(error);
            }
        };

        let mut commands = VkCommandContext {
            device: self.device.clone(),
            pool,
            buffer: buffers[0],
        };
        unsafe { commands.begin()?; }
        Ok(commands)
    }

    /// Submit a finished command context to the Vulkan graphics queue.
    ///
    /// The caller must ensure this context is not in use by another submission.
    pub fn submit_command_context(
        &mut self,
        commands: &mut VkCommandContext,
    ) -> Result<(), vk::Result> {
        if commands.device.handle() != self.device.handle() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        unsafe {
            commands.end()?;

            let fence_info = vk::FenceCreateInfo::default();
            let fence = self.device.create_fence(&fence_info, None)?;

            let command_buffers = [commands.buffer];
            let submit = vk::SubmitInfo::default()
                .command_buffers(&command_buffers);

            if let Err(error) = self.device.queue_submit(
                self.graphics_queue,
                &[submit],
                fence,
            ) {
                self.device.destroy_fence(fence, None);
                return Err(error);
            }

            let result = self.device.wait_for_fences(
                &[fence],
                true,
                u64::MAX,
            );

            self.device.destroy_fence(fence, None);
            result
        }
    }
    /// Submit a batch of finished command buffers on the native Vulkan graphics queue.
    /// The buffers must belong to this VkHost device and must be executable.
    pub fn submit_command_buffers(
        &self,
        command_buffers: &[vk::CommandBuffer],
    ) -> Result<(), vk::Result> {
        if command_buffers.is_empty() {
            return Ok(());
        }

        unsafe {
            let fence_info = vk::FenceCreateInfo::default();
            let fence = self.device.create_fence(&fence_info, None)?;
            let submit = vk::SubmitInfo::default().command_buffers(command_buffers);

            if let Err(error) = self.device.queue_submit(
                self.graphics_queue,
                &[submit],
                fence,
            ) {
                self.device.destroy_fence(fence, None);
                return Err(error);
            }

            let result = self.device.wait_for_fences(&[fence], true, u64::MAX);
            self.device.destroy_fence(fence, None);
            result
        }
    }
    /// Create and bind memory for a non-sparse Vulkan image.
    pub unsafe fn create_image_allocation(
        &self,
        info: &vk::ImageCreateInfo<'_>,
    ) -> Result<VkImageAllocation, vk::Result> {
        let image = unsafe { self.device.create_image(info, None)? };
        let requirements = unsafe {
            self.device.get_image_memory_requirements(image)
        };

        let properties = unsafe {
            self.instance.get_physical_device_memory_properties(
                self.physical_device,
            )
        };

        let mut fallback = None;
        let mut preferred = None;

        for index in 0..properties.memory_type_count {
            if requirements.memory_type_bits & (1u32 << index) == 0 {
                continue;
            }

            let flags = properties.memory_types[index as usize].property_flags;
            fallback.get_or_insert(index);

            if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                preferred = Some(index);
                break;
            }
        }

        let Some(memory_type_index) = preferred.or(fallback) else {
            unsafe { self.device.destroy_image(image, None) };
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };

        let allocation_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);

        let memory = match unsafe {
            self.device.allocate_memory(&allocation_info, None)
        } {
            Ok(memory) => memory,
            Err(error) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(error);
            }
        };

        if let Err(error) = unsafe {
            self.device.bind_image_memory(image, memory, 0)
        } {
            unsafe {
                self.device.free_memory(memory, None);
                self.device.destroy_image(image, None);
            }
            return Err(error);
        }

        Ok(VkImageAllocation {
            device: self.device.clone(),
            image,
            memory,
            view: None,
        })
    }

    pub unsafe fn create_swapchain(&mut self, width: u32, height: u32) -> Result<(), vk::Result> {
        let surf = self.surface.ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, surf)?
        };
        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(self.physical_device, surf)?
        };

        if formats.is_empty() {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }

        let required_usage =
            vk::ImageUsageFlags::TRANSFER_DST;
        if !caps.supported_usage_flags.contains(required_usage) {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }

        let chosen_format = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM)
            .unwrap_or(formats[0]);

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let min_image_count = if caps.max_image_count > 0 {
            (caps.min_image_count + 1).min(caps.max_image_count)
        } else {
            caps.min_image_count + 1
        };

        let loader = swapchain::Device::new(&self.instance, &self.device);
        let old_swapchain = self
            .swapchain
            .as_ref()
            .map(|s| s.handle)
            .unwrap_or(vk::SwapchainKHR::null());

        let queue_family_indices = [self.queues.graphics, self.queues.present];
        let (sharing_mode, queue_families) =
            if self.queues.graphics != self.queues.present {
                (vk::SharingMode::CONCURRENT, &queue_family_indices[..])
            } else {
                (vk::SharingMode::EXCLUSIVE, &[][..])
            };

        let composite_alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::INHERIT,
        ]
        .into_iter()
        .find(|mode| caps.supported_composite_alpha.contains(*mode))
        .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surf)
            .min_image_count(min_image_count)
            .image_format(chosen_format.format)
            .image_color_space(chosen_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(sharing_mode)
            .queue_family_indices(queue_families)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let handle = unsafe { loader.create_swapchain(&create_info, None)? };
        let images = match unsafe { loader.get_swapchain_images(handle) } {
            Ok(images) => images,
            Err(error) => {
                unsafe { loader.destroy_swapchain(handle, None) };
                return Err(error);
            }
        };

        if let Some(prev) = self.swapchain.take() {
            unsafe { prev.loader.destroy_swapchain(prev.handle, None) };
        }

        self.swapchain = Some(SwapchainState {
            loader,
            handle,
            format: chosen_format.format,
            extent,
            images,
        });
        Ok(())
    }

    fn find_memory_type(&self, type_bits: u32, desired: vk::MemoryPropertyFlags) -> Option<u32> {
        let props = unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) };
        for i in 0..props.memory_type_count {
            let mt = props.memory_types[i as usize];
            if (type_bits & (1 << i)) != 0 && mt.property_flags.contains(desired) {
                return Some(i);
            }
        }
        None
    }

    unsafe fn init_staging_uploader(
        &self,
        initial_bytes: vk::DeviceSize,
    ) -> Result<StagingUploader, vk::Result> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.queues.transfer)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { self.device.create_command_pool(&pool_info, None)? };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc_info)?[0] };

        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let fence = unsafe { self.device.create_fence(&fence_info, None)? };

        let buf_info = vk::BufferCreateInfo::default()
            .size(initial_bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None)? };
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let mem_idx = self
            .find_memory_type(
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;

        let mem_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_idx);
        let memory = unsafe { self.device.allocate_memory(&mem_info, None)? };
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0)? };

        Ok(StagingUploader {
            pool,
            cmd,
            fence,
            buffer,
            memory,
            capacity: initial_bytes,
        })
    }

    pub unsafe fn upload_rgba8_image(
        &mut self,
        image: vk::Image,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<(), vk::Result> {
        let required = data.len() as vk::DeviceSize;
        if required == 0 {
            return Ok(());
        }

        let current_cap = self.uploader.as_ref().map(|u| u.capacity).unwrap_or(0);
        if required > current_cap {
            if let Some(old) = self.uploader.take() {
                unsafe {
                    let _ = self.device.wait_for_fences(&[old.fence], true, u64::MAX);
                    self.device.destroy_fence(old.fence, None);
                    self.device.destroy_buffer(old.buffer, None);
                    self.device.free_memory(old.memory, None);
                    self.device.destroy_command_pool(old.pool, None);
                }
            }
            let grown = required.next_power_of_two().max(16 * 1024 * 1024);
            self.uploader = Some(unsafe { self.init_staging_uploader(grown)? });
        }

        let uploader = self
            .uploader
            .as_ref()
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        unsafe {
            self.device.wait_for_fences(&[uploader.fence], true, u64::MAX)?;
            self.device.reset_fences(&[uploader.fence])?;

            let ptr = self
                .device
                .map_memory(uploader.memory, 0, required, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            self.device.unmap_memory(uploader.memory);

            self.device
                .reset_command_buffer(uploader.cmd, vk::CommandBufferResetFlags::empty())?;
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(uploader.cmd, &begin_info)?;

            let subresource = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1);

            let to_dst = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(subresource);

            self.device.cmd_pipeline_barrier(
                uploader.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });

            self.device.cmd_copy_buffer_to_image(
                uploader.cmd,
                uploader.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );

            let to_shader = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(subresource);

            self.device.cmd_pipeline_barrier(
                uploader.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_shader],
            );

            self.device.end_command_buffer(uploader.cmd)?;

            let cmds = [uploader.cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.device
                .queue_submit(self.transfer_queue, &[submit], uploader.fence)?;
            self.device.wait_for_fences(&[uploader.fence], true, u64::MAX)?;
        }
        Ok(())
    }
    pub fn init_present_context(&mut self) -> Result<(), vk::Result> {
        if self.present.is_some() {
            return Ok(());
        }

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.queues.graphics)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        let pool = unsafe {
            self.device.create_command_pool(&pool_info, None)?
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);

        let cmd = unsafe {
            self.device.allocate_command_buffers(&alloc_info)?[0]
        };

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let image_available = unsafe {
            self.device.create_semaphore(&semaphore_info, None)?
        };
        let render_finished = unsafe {
            self.device.create_semaphore(&semaphore_info, None)?
        };

        let fence_info = vk::FenceCreateInfo::default()
            .flags(vk::FenceCreateFlags::SIGNALED);
        let fence = unsafe {
            self.device.create_fence(&fence_info, None)?
        };

        self.present = Some(PresentContext {
            pool,
            cmd,
            image_available,
            render_finished,
            fence,
        });

        Ok(())
    }

    /// Acquire, clear, and present one swapchain image.
    pub unsafe fn present_clear(&mut self, colour: [f32; 4]) -> Result<(), vk::Result> {
        if self.swapchain.is_none() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        self.init_present_context()?;

        let frame = self.present.as_ref().unwrap();
        let swapchain = self.swapchain.as_ref().unwrap();

        unsafe {
            self.device.wait_for_fences(&[frame.fence], true, u64::MAX)?;

            let (image_index, _) = swapchain.loader.acquire_next_image(
                swapchain.handle,
                u64::MAX,
                frame.image_available,
                vk::Fence::null(),
            )?;

            self.device.reset_command_pool(
                frame.pool,
                vk::CommandPoolResetFlags::empty(),
            )?;

            let begin = vk::CommandBufferBeginInfo::default();
            self.device.begin_command_buffer(frame.cmd, &begin)?;

            let image = swapchain.images[image_index as usize];

            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1);

            let to_transfer = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);

            self.device.cmd_pipeline_barrier(
                frame.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );

            let clear = vk::ClearColorValue { float32: colour };
            self.device.cmd_clear_color_image(
                frame.cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &[range],
            );

            let to_present = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);

            self.device.cmd_pipeline_barrier(
                frame.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );

            self.device.end_command_buffer(frame.cmd)?;
            self.device.reset_fences(&[frame.fence])?;

            let wait_semaphores = [frame.image_available];
            let wait_stages = [vk::PipelineStageFlags::TRANSFER];
            let command_buffers = [frame.cmd];
            let signal_semaphores = [frame.render_finished];

            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores);

            self.device.queue_submit(
                self.graphics_queue,
                &[submit],
                frame.fence,
            )?;

            let swapchains = [swapchain.handle];
            let image_indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&swapchains)
                .image_indices(&image_indices);

            swapchain.loader.queue_present(self.present_queue, &present_info)?;

            // Prototype safety: ensure the presentation wait has consumed
            // render_finished before reusing this single semaphore.
            self.device.queue_wait_idle(self.present_queue)?;
        }

        Ok(())
    }
}

impl Drop for VkHost {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(u) = self.uploader.take() {
                self.device.destroy_fence(u.fence, None);
                self.device.destroy_buffer(u.buffer, None);
                self.device.free_memory(u.memory, None);
                self.device.destroy_command_pool(u.pool, None);
            }
            if let Some(p) = self.present.take() {
                self.device.destroy_fence(p.fence, None);
                self.device.destroy_semaphore(p.render_finished, None);
                self.device.destroy_semaphore(p.image_available, None);
                self.device.destroy_command_pool(p.pool, None);
            }
            if let Some(sc) = self.swapchain.take() {
                sc.loader.destroy_swapchain(sc.handle, None);
            }
            if let Some(surf) = self.surface.take() {
                self.surface_loader.destroy_surface(surf, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

