use victory_gpu::vulkan::VulkanDevice;

fn main() {
    let gpu = VulkanDevice::new().expect("Vulkan initialization failed");
    println!("Vulkan GPU: {}", gpu.name());
    println!("Graphics queue family: {}", gpu.queue_family());
}
