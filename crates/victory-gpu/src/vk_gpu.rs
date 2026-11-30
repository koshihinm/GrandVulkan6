//! The Vulkan device every other `vk_*` module works on: instance, physical
//! device, device and its one graphics and compute queue, with the features
//! the translated work needs (Vulkan 1.3 dynamic rendering and
//! synchronization2, descriptor indexing), and the object wrappers that
//! destroy what they hold when dropped.
//!
//! [`crate::vk::Host`] owns one of these for the title, with its swap chain;
//! [`Gpu::headless`] makes one with no window, for tests.

use std::ffi::{CStr, c_char};
use std::sync::Mutex;

use ash::{Device, Entry, Instance, vk};

/// A Vulkan device and its queue.
pub struct Gpu {
    pub entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    /// The family of [`Gpu::queue`]: graphics, compute and transfer.
    pub family: u32,
    /// The one queue submissions go to; Vulkan wants submissions to a queue
    /// kept apart, so it is behind a lock.
    pub queue: Mutex<vk::Queue>,
    /// What the driver calls the device.
    pub name: String,
    /// Whether the descriptor indexing features were enabled (the bindless
    /// descriptor heaps need them).
    pub descriptor_indexing: bool,
    /// Whether `VK_KHR_swapchain` was enabled.
    pub swapchain: bool,
    /// Whether `VK_EXT_external_memory_host` was enabled: title memory
    /// imported as device memory (`vk_import`).
    pub host_import: bool,
    /// Whether `VK_EXT_robustness2` was enabled with null descriptors and
    /// bounds-checked buffer access: a shader reading a descriptor slot the
    /// title never wrote reads zeros instead of faulting the card.
    pub null_descriptors: bool,
    /// Whether `VK_EXT_device_fault` was enabled: a lost device can say what
    /// faulted ([`Gpu::fault_report`]).
    pub device_fault: bool,
    /// Whether buffer device addresses were enabled (each title memory
    /// import knows its range on the card, to match a fault's address).
    pub device_addresses: bool,
}

// SAFETY: Vulkan handles are plain values and the dispatch tables are
// read-only; the queue, which Vulkan wants externally synchronized, is
// behind a lock.
unsafe impl Sync for Gpu {}
// SAFETY: as above.
unsafe impl Send for Gpu {}

/// Why a device could not be made.
#[derive(Debug)]
pub enum GpuError {
    /// The Vulkan loader is not installed.
    Loader(String),
    /// A Vulkan call failed.
    Vk(&'static str, vk::Result),
    /// No physical device can be used.
    NoDevice,
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::Loader(e) => write!(f, "the Vulkan loader could not be opened ({e})"),
            GpuError::Vk(what, r) => write!(f, "{what} failed ({r:?})"),
            GpuError::NoDevice => write!(f, "no Vulkan 1.3 device with a graphics and compute queue"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Whether `name` is among `available`.
pub(crate) fn has(available: &[vk::ExtensionProperties], name: &CStr) -> bool {
    available.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

/// Whether the device offers every descriptor indexing feature the bindless
/// heaps use.
fn indexing_supported(f: &vk::PhysicalDeviceDescriptorIndexingFeatures<'_>) -> bool {
    [
        f.runtime_descriptor_array,
        f.descriptor_binding_partially_bound,
        f.descriptor_binding_variable_descriptor_count,
        f.shader_sampled_image_array_non_uniform_indexing,
        f.shader_storage_image_array_non_uniform_indexing,
        f.shader_storage_buffer_array_non_uniform_indexing,
        f.shader_uniform_buffer_array_non_uniform_indexing,
        f.descriptor_binding_sampled_image_update_after_bind,
        f.descriptor_binding_storage_image_update_after_bind,
        f.descriptor_binding_storage_buffer_update_after_bind,
        f.descriptor_binding_uniform_buffer_update_after_bind,
    ]
    .iter()
    .all(|&b| b == vk::TRUE)
}

impl Gpu {
    /// A device with no window: no surface or swap chain extensions. `None`
    /// when there is no Vulkan loader or usable device (tests then skip).
    pub fn headless() -> Option<Gpu> {
        // SAFETY: opening the system's Vulkan loader.
        let entry = unsafe { Entry::load() }.ok()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: plain creation with live arguments.
        let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
        match Gpu::on_instance(entry, instance.clone(), None, false) {
            Ok(gpu) => Some(gpu),
            Err(_) => {
                // SAFETY: nothing was made from the instance.
                unsafe { instance.destroy_instance(None) };
                None
            }
        }
    }

    /// The device on `instance`: the physical device `asked` (an index in
    /// the loader's list) if it is usable, else the first discrete one, else
    /// the first usable one; with `VK_KHR_swapchain` if `want_swapchain` and
    /// the device offers it.
    pub(crate) fn on_instance(
        entry: Entry,
        instance: Instance,
        asked: Option<usize>,
        want_swapchain: bool,
    ) -> Result<Gpu, GpuError> {
        // SAFETY: plain queries of a live instance.
        let physicals =
            unsafe { instance.enumerate_physical_devices() }.map_err(|e| GpuError::Vk("vkEnumeratePhysicalDevices", e))?;
        let usable: Vec<(usize, vk::PhysicalDevice, u32)> = physicals
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                // SAFETY: as above.
                let properties = unsafe { instance.get_physical_device_properties(p) };
                if properties.api_version < vk::API_VERSION_1_3 {
                    return None;
                }
                // SAFETY: as above.
                let families = unsafe { instance.get_physical_device_queue_family_properties(p) };
                let wanted = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
                let family = families.iter().position(|f| f.queue_count > 0 && f.queue_flags.contains(wanted))?;
                Some((i, p, family as u32))
            })
            .collect();
        let discrete = |p: vk::PhysicalDevice| {
            // SAFETY: as above.
            unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
        };
        let &(_, physical_device, family) = asked
            .and_then(|a| usable.iter().find(|&&(i, _, _)| i == a))
            .or_else(|| usable.iter().find(|&&(_, p, _)| discrete(p)))
            .or_else(|| usable.first())
            .ok_or(GpuError::NoDevice)?;
        // SAFETY: as above.
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let name = properties.device_name_as_c_str().map_or_else(|_| "?".to_owned(), |n| n.to_string_lossy().into_owned());

        let mut offered_indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        let mut offered_13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut offered = vk::PhysicalDeviceFeatures2::default().push_next(&mut offered_indexing).push_next(&mut offered_13);
        // SAFETY: as above; the chain lives through the call.
        unsafe { instance.get_physical_device_features2(physical_device, &mut offered) };
        if offered_13.dynamic_rendering != vk::TRUE || offered_13.synchronization2 != vk::TRUE {
            return Err(GpuError::NoDevice);
        }
        let descriptor_indexing = indexing_supported(&offered_indexing);
        // SAFETY: as above.
        let available = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| GpuError::Vk("vkEnumerateDeviceExtensionProperties", e))?;
        let swapchain = want_swapchain && has(&available, ash::khr::swapchain::NAME);
        let host_import = has(&available, ash::ext::external_memory_host::NAME);
        let mut offered_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let null_descriptors = has(&available, ash::ext::robustness2::NAME) && {
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut offered_robust);
            // SAFETY: a plain query; the chain lives through the call.
            unsafe { instance.get_physical_device_features2(physical_device, &mut features) };
            offered_robust.null_descriptor == vk::TRUE && offered_robust.robust_buffer_access2 == vk::TRUE
        };
        let mut extensions: Vec<*const c_char> = Vec::new();
        if swapchain {
            extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if host_import {
            extensions.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if null_descriptors {
            extensions.push(ash::ext::robustness2::NAME.as_ptr());
        }
        let mut offered_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut offered_address = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        {
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut offered_fault).push_next(&mut offered_address);
            // SAFETY: a plain query; the chain lives through the call.
            unsafe { instance.get_physical_device_features2(physical_device, &mut features) };
        }
        let device_fault = has(&available, ash::ext::device_fault::NAME) && offered_fault.device_fault == vk::TRUE;
        let device_addresses = offered_address.buffer_device_address == vk::TRUE;
        if device_fault {
            extensions.push(ash::ext::device_fault::NAME.as_ptr());
        }
        let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(device_fault);
        let mut address = vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(device_addresses);
        let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .null_descriptor(null_descriptors)
            .robust_buffer_access2(null_descriptors);
        // robustBufferAccess2 needs robustBufferAccess.
        let base_features = vk::PhysicalDeviceFeatures::default().robust_buffer_access(null_descriptors);

        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        if descriptor_indexing {
            indexing = indexing
                .runtime_descriptor_array(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_variable_descriptor_count(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .shader_storage_image_array_non_uniform_indexing(true)
                .shader_storage_buffer_array_non_uniform_indexing(true)
                .shader_uniform_buffer_array_non_uniform_indexing(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .descriptor_binding_storage_buffer_update_after_bind(true)
                .descriptor_binding_uniform_buffer_update_after_bind(true);
        }
        let mut enabled_13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        // `push_next` takes the builder by value: keep what it returns.
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .enabled_features(&base_features)
            .push_next(&mut indexing)
            .push_next(&mut enabled_13)
            .push_next(&mut robust)
            .push_next(&mut fault)
            .push_next(&mut address);
        // SAFETY: the description and what it points to live through the call.
        let device =
            unsafe { instance.create_device(physical_device, &info, None) }.map_err(|e| GpuError::Vk("vkCreateDevice", e))?;
        // SAFETY: the family and index were asked for at creation.
        let queue = unsafe { device.get_device_queue(family, 0) };
        Ok(Gpu { entry, instance, physical_device, device, family, queue: Mutex::new(queue), name, descriptor_indexing, swapchain, host_import, null_descriptors, device_fault, device_addresses })
    }

    /// Bytes of the device's own memory (the largest device-local heap).
    pub fn local_bytes(&self) -> u64 {
        // SAFETY: a plain query.
        let memory = unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) };
        memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0)
    }

    /// What the driver says faulted, after the device was lost: the faulting
    /// addresses (with their kind) and the vendor's descriptions; `None`
    /// without `VK_EXT_device_fault` or if it says nothing.
    pub fn fault_report(&self) -> Option<(String, Vec<(vk::DeviceFaultAddressTypeEXT, u64, u64)>)> {
        if !self.device_fault {
            return None;
        }
        let loader = ash::ext::device_fault::Device::new(&self.instance, &self.device);
        let get = loader.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: a count query.
        unsafe { get(self.device.handle(), &mut counts, std::ptr::null_mut()) }.result().ok()?;
        let mut addresses = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendor = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addresses.as_mut_ptr(),
            p_vendor_infos: vendor.as_mut_ptr(),
            ..Default::default()
        };
        // SAFETY: arrays as long as the counts say.
        unsafe { get(self.device.handle(), &mut counts, &mut info) }.result().ok()?;
        let text = |chars: &[std::ffi::c_char]| {
            let bytes: Vec<u8> = chars.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let mut description = text(&info.description);
        for v in &vendor {
            description.push_str(&format!("; {} (code {:#x}, data {:#x})", text(&v.description), v.vendor_fault_code, v.vendor_fault_data));
        }
        let addresses = addresses.iter().map(|a| (a.address_type, a.reported_address, a.address_precision)).collect();
        Some((description, addresses))
    }

    /// Submits `info` to the queue, signalling `fence`.
    pub fn submit(&self, info: &vk::SubmitInfo<'_>, fence: vk::Fence) -> Result<(), vk::Result> {
        let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the queue is ours and held; the description lives through the call.
        unsafe { self.device.queue_submit(*queue, std::slice::from_ref(info), fence) }
    }

    /// Submits finished command buffers and waits until the card has run them.
    pub fn submit_command_buffers(&self, command_buffers: &[vk::CommandBuffer]) -> Result<(), vk::Result> {
        if command_buffers.is_empty() {
            return Ok(());
        }
        // SAFETY: plain object creation; the fence is waited for and destroyed here.
        unsafe {
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let submit = vk::SubmitInfo::default().command_buffers(command_buffers);
            let result = self.submit(&submit, fence).and_then(|()| self.device.wait_for_fences(&[fence], true, u64::MAX));
            self.device.destroy_fence(fence, None);
            result
        }
    }

    /// A command pool of the queue's family with one primary buffer, begun.
    pub fn create_command_context(&self) -> Result<VkCommandContext, vk::Result> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: plain object creation on our device.
        let pool = unsafe { self.device.create_command_pool(&pool_info, None)? };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: as above; the pool is destroyed on failure.
        let buffer = match unsafe { self.device.allocate_command_buffers(&alloc) } {
            Ok(buffers) => buffers[0],
            Err(e) => {
                unsafe { self.device.destroy_command_pool(pool, None) };
                return Err(e);
            }
        };
        let mut commands = VkCommandContext { device: self.device.clone(), pool, buffer };
        // SAFETY: a fresh buffer.
        unsafe { commands.begin()? };
        Ok(commands)
    }

    /// A shader module of SPIR-V words.
    pub fn create_shader_module(&self, spirv: &[u32]) -> Result<VkShaderModule, vk::Result> {
        if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: a SPIR-V module (checked by its magic; the driver checks the rest).
        let handle = unsafe { self.device.create_shader_module(&info, None)? };
        Ok(VkShaderModule { device: self.device.clone(), handle })
    }
}

/// A command pool and its one primary command buffer.
pub struct VkCommandContext {
    device: Device,
    pub pool: vk::CommandPool,
    pub buffer: vk::CommandBuffer,
}

impl VkCommandContext {
    /// # Safety
    /// No submission of the buffer is still running.
    pub unsafe fn reset(&mut self) -> Result<(), vk::Result> {
        // SAFETY: the caller's.
        unsafe { self.device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()) }
    }

    /// # Safety
    /// The buffer is in the initial state.
    pub unsafe fn begin(&mut self) -> Result<(), vk::Result> {
        // SAFETY: the caller's.
        unsafe { self.device.begin_command_buffer(self.buffer, &vk::CommandBufferBeginInfo::default()) }
    }

    /// # Safety
    /// The buffer is recording.
    pub unsafe fn end(&mut self) -> Result<(), vk::Result> {
        // SAFETY: the caller's.
        unsafe { self.device.end_command_buffer(self.buffer) }
    }
}

impl Drop for VkCommandContext {
    fn drop(&mut self) {
        // SAFETY: ours; the owner waited for its submissions.
        unsafe { self.device.destroy_command_pool(self.pool, None) };
    }
}

/// A shader module.
pub struct VkShaderModule {
    device: Device,
    pub handle: vk::ShaderModule,
}

impl Drop for VkShaderModule {
    fn drop(&mut self) {
        // SAFETY: ours; pipelines made from it do not need it any more.
        unsafe { self.device.destroy_shader_module(self.handle, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::Gpu;

    #[test]
    fn a_headless_device_runs_an_empty_submission() {
        let Some(gpu) = Gpu::headless() else {
            eprintln!("no Vulkan device here; skipped");
            return;
        };
        assert!(!gpu.name.is_empty());
        let mut commands = gpu.create_command_context().unwrap();
        // SAFETY: recording since creation.
        unsafe { commands.end().unwrap() };
        gpu.submit_command_buffers(&[commands.buffer]).unwrap();
        assert!(gpu.create_shader_module(&[0, 1, 2]).is_err());
    }
}
