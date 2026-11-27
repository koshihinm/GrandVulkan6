use anyhow::{bail, Context, Result};
use ash::{vk, Device, Entry, Instance};
use std::ffi::{CStr, CString};

pub struct VulkanDevice {
    _entry: Entry,
    instance: Instance,
    device: Device,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    name: String,
}

impl VulkanDevice {
    pub fn new() -> Result<Self> {
        let entry = unsafe { Entry::load() }
            .context("loading the Vulkan loader")?;

        let app_name = CString::new("Victory").unwrap();
        let engine_name = CString::new("Victory Native Vulkan").unwrap();

        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::API_VERSION_1_2);

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info);

        let instance = unsafe {
            entry.create_instance(&create_info, None)
        }.context("creating Vulkan instance")?;

        let physical_devices = unsafe {
            instance.enumerate_physical_devices()
        }.context("enumerating Vulkan physical devices")?;

        for physical_device in physical_devices {
            let families = unsafe {
                instance.get_physical_device_queue_family_properties(physical_device)
            };

            if let Some((index, _)) = families.iter().enumerate().find(
                |(_, family)| {
                    family.queue_count > 0
                        && family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                }
            ) {
                let properties = unsafe {
                    instance.get_physical_device_properties(physical_device)
                };

                let name = unsafe {
                    CStr::from_ptr(properties.device_name.as_ptr())
                }.to_string_lossy().into_owned();

                let priorities = [1.0_f32];
                let queue_info = vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(index as u32)
                    .queue_priorities(&priorities);

                let queue_infos = [queue_info];
                let device_info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue_infos);

                let device = unsafe {
                    instance.create_device(physical_device, &device_info, None)
                }.context("creating Vulkan logical device")?;

                let queue = unsafe {
                    device.get_device_queue(index as u32, 0)
                };

                tracing::info!(
                    device = %name,
                    queue_family = index,
                    "native Vulkan device initialized"
                );

                return Ok(Self {
                    _entry: entry,
                    instance,
                    device,
                    physical_device,
                    queue,
                    queue_family: index as u32,
                    name,
                });
            }
        }

        unsafe {
            instance.destroy_instance(None);
        }

        bail!("no Vulkan physical device with a graphics queue was found")
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> vk::Queue {
        self.queue
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_native_vulkan_device() {
        let gpu = VulkanDevice::new().expect("Vulkan device initialization failed");
        println!("Vulkan GPU: {}", gpu.name());
        println!("Graphics queue family: {}", gpu.queue_family());
    }
}
