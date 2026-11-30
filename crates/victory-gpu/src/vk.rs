//! The host GPU, through Vulkan: the only host graphics API this tree uses.
//!
//! [`host`] is the device, made on first use: the Vulkan loader
//! (`vulkan-1.dll`) is opened at run time, so a machine without one runs
//! the title with no host GPU, as before a device existed. It holds one
//! queue that does graphics and compute work, and the presenter: a swap
//! chain on the title's window (or a window of ours) that each title present
//! is shown through.
//!
//! What runs on the card so far: presentation. The title's own draws and
//! dispatches are counted and dropped (`crate::list`) until its shaders are
//! translated to SPIR-V.
//!
//! - `VICTORY_VK_ADAPTER=<index>`: the physical device to use, by its index in
//!   the loader's list (by default the first discrete one, else the first).
//! - `VICTORY_VK_VALIDATION=1`: the Khronos validation layer, if installed.

use std::ffi::c_char;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ash::{Entry, khr, vk};

pub use crate::vk_gpu::{Gpu, GpuError as Error};
use crate::vk_gpu::has;

/// The host GPU: the device ([`Host::gpu`]) and the swap chain.
pub struct Host {
    /// The device every `vk_*` module works on.
    pub gpu: Gpu,
    /// Whether the device reported itself lost.
    lost: AtomicBool,
    surface: Option<khr::surface::Instance>,
    #[cfg(windows)]
    win32: Option<khr::win32_surface::Instance>,
    /// Whether the device can make swap chains (until making one failed).
    can_present: AtomicBool,
    presenter: Mutex<Option<Presenter>>,
}

// SAFETY: as for `Gpu`; the presenter's objects are behind a lock.
unsafe impl Sync for Host {}
// SAFETY: as above.
unsafe impl Send for Host {}

/// The host GPU, made on the first call; `None` if there is none (no Vulkan
/// loader, no device, or it could not be made: said once in the log).
pub fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| match Host::new() {
        Ok(host) => {
            tracing::info!(
                device = host.gpu.name,
                local_mib = host.gpu.local_bytes() >> 20,
                family = host.gpu.family,
                presents = host.can_present.load(Ordering::Relaxed),
                bindless = host.gpu.descriptor_indexing,
                mesh_shaders = host.gpu.mesh_shaders,
                null_descriptors = host.gpu.null_descriptors,
                host_import = host.gpu.host_import,
                "host Vulkan device ready"
            );
            Some(host)
        }
        Err(e) => {
            tracing::error!("no host Vulkan device: {e}");
            None
        }
    })
    .as_ref()
}

impl Host {
    fn new() -> Result<Host, Error> {
        // SAFETY: opening the system's Vulkan loader; its entry points are
        // what the specification says they are.
        let entry = unsafe { Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
        // SAFETY: a plain query.
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| Error::Vk("vkEnumerateInstanceExtensionProperties", e))?;
        let mut extensions: Vec<*const c_char> = Vec::new();
        let surface = has(&available, khr::surface::NAME);
        #[cfg(windows)]
        let win32 = surface && has(&available, khr::win32_surface::NAME);
        #[cfg(not(windows))]
        let win32 = false && surface;
        if win32 {
            extensions.push(khr::surface::NAME.as_ptr());
            #[cfg(windows)]
            extensions.push(khr::win32_surface::NAME.as_ptr());
        }
        let validation = c"VK_LAYER_KHRONOS_validation";
        let mut layers: Vec<*const c_char> = Vec::new();
        if std::env::var_os("VICTORY_VK_VALIDATION").is_some_and(|v| v == "1") {
            // SAFETY: a plain query.
            let known = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
            if known.iter().any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == validation)) {
                layers.push(validation.as_ptr());
            } else {
                tracing::warn!("VICTORY_VK_VALIDATION=1, but the validation layer is not installed");
            }
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"victory")
            .engine_name(c"victory")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers);
        // SAFETY: the description and the names it points to live through the call.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(|e| Error::Vk("vkCreateInstance", e))?;
        let asked = std::env::var("VICTORY_VK_ADAPTER").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let surface = win32.then(|| khr::surface::Instance::new(&entry, &instance));
        #[cfg(windows)]
        let win32_loader = win32.then(|| khr::win32_surface::Instance::new(&entry, &instance));
        match Gpu::on_instance(entry, instance.clone(), asked, win32) {
            Ok(gpu) => Ok(Host {
                lost: AtomicBool::new(false),
                surface,
                #[cfg(windows)]
                win32: win32_loader,
                can_present: AtomicBool::new(gpu.swapchain),
                presenter: Mutex::new(None),
                gpu,
            }),
            Err(e) => {
                // SAFETY: nothing was made from the instance.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    /// The device's name, as its driver gives it.
    pub fn name(&self) -> &str {
        &self.gpu.name
    }

    /// Whether the device was lost (the console device is then removed too).
    pub fn lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    fn note(&self, what: &str, result: vk::Result) {
        if result == vk::Result::ERROR_DEVICE_LOST && !self.lost.swap(true, Ordering::Relaxed) {
            tracing::error!("{what}: the host Vulkan device was lost");
        }
    }

    /// Shows a frame: the window's next swap chain image, cleared to `color`
    /// (linear RGBA), is presented. Makes the window and the swap chain on
    /// first use, and the swap chain again when the window changes size.
    pub fn present(&self, color: [f32; 4]) {
        self.present_from(None, color);
    }

    /// Shows `source` (an image of the title's, in `GENERAL`, with its size;
    /// scaled to the window) or, without one, the window cleared to `color`.
    pub fn present_from(&self, source: Option<(vk::Image, vk::Extent2D)>, color: [f32; 4]) {
        if !self.can_present.load(Ordering::Relaxed) || self.lost() {
            return;
        }
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            match Presenter::new(self) {
                Ok(made) => *presenter = Some(made),
                Err(e) => {
                    tracing::error!("no swap chain, nothing is shown: {e}");
                    // Not tried again: a window that cannot be presented to stays so.
                    self.can_present.store(false, Ordering::Relaxed);
                    return;
                }
            }
        }
        let Some(p) = presenter.as_mut() else { return };
        #[cfg(windows)]
        window::pump();
        if let Err(e) = p.show(self, source, color) {
            self.note("a present", e);
            if e != vk::Result::ERROR_DEVICE_LOST {
                tracing::warn!("a present failed ({e:?})");
            }
        }
    }
}

/// Frames recorded ahead of the card.
#[cfg(windows)]
const IN_FLIGHT: usize = 2;

/// One frame's own objects.
struct Frame {
    commands: vk::CommandBuffer,
    /// Signalled when the card is done with the frame.
    done: vk::Fence,
    /// Signalled when the swap chain image is ours.
    acquired: vk::Semaphore,
}

/// A swap chain on a window, and what presenting through it takes.
struct Presenter {
    surface: vk::SurfaceKHR,
    loader: khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    /// One per image: signalled when the image is ready to be shown.
    ready: Vec<vk::Semaphore>,
    extent: vk::Extent2D,
    /// Where the frames' command buffers come from (kept for as long as the
    /// presenter: the host lives as long as the process).
    _pool: vk::CommandPool,
    frames: Vec<Frame>,
    at: usize,
    /// Set when the swap chain no longer fits the window.
    stale: bool,
}

impl Presenter {
    #[cfg(not(windows))]
    fn new(_: &Host) -> Result<Presenter, String> {
        Err("presenting needs a window (Windows)".into())
    }

    #[cfg(windows)]
    fn new(host: &Host) -> Result<Presenter, String> {
        let (Some(surfaces), Some(win32)) = (&host.surface, &host.win32) else {
            return Err("the loader has no window surfaces".into());
        };
        let hwnd = window::title_or_ours()?;
        let info = vk::Win32SurfaceCreateInfoKHR::default().hinstance(window::instance()).hwnd(hwnd);
        // SAFETY: a live window of this process.
        let surface = unsafe { win32.create_win32_surface(&info, None) }.map_err(|e| format!("vkCreateWin32SurfaceKHR: {e:?}"))?;
        // SAFETY: a plain query.
        let supported = unsafe { surfaces.get_physical_device_surface_support(host.gpu.physical_device, host.gpu.family, surface) };
        if supported != Ok(true) {
            // SAFETY: made above, used by nothing.
            unsafe { surfaces.destroy_surface(surface, None) };
            return Err("the device's queue cannot present to the window".into());
        }
        let device = &host.gpu.device;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(host.gpu.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: plain object creation on our device.
        let made = unsafe {
            device.create_command_pool(&pool_info, None).and_then(|pool| {
                let alloc = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(IN_FLIGHT as u32);
                let buffers = device.allocate_command_buffers(&alloc)?;
                let mut frames = Vec::with_capacity(IN_FLIGHT);
                for commands in buffers {
                    let done = device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)?;
                    let acquired = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                    frames.push(Frame { commands, done, acquired });
                }
                Ok((pool, frames))
            })
        };
        let (pool, frames) = made.map_err(|e| format!("frame objects: {e:?}"))?;
        let mut presenter = Presenter {
            surface,
            loader: khr::swapchain::Device::new(&host.gpu.instance, device),
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            ready: Vec::new(),
            extent: vk::Extent2D::default(),
            _pool: pool,
            frames,
            at: 0,
            stale: true,
        };
        presenter.remake(host).map_err(|e| format!("vkCreateSwapchainKHR: {e:?}"))?;
        tracing::info!(
            width = presenter.extent.width,
            height = presenter.extent.height,
            images = presenter.images.len(),
            "host swap chain ready"
        );
        Ok(presenter)
    }

    /// (Re)makes the swap chain for the window's size now.
    fn remake(&mut self, host: &Host) -> Result<(), vk::Result> {
        let Some(surfaces) = &host.surface else { return Err(vk::Result::ERROR_SURFACE_LOST_KHR) };
        let device = &host.gpu.device;
        // SAFETY: plain queries.
        let caps = unsafe { surfaces.get_physical_device_surface_capabilities(host.gpu.physical_device, self.surface) }?;
        // SAFETY: as above.
        let formats = unsafe { surfaces.get_physical_device_surface_formats(host.gpu.physical_device, self.surface) }?;
        let format = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM)
            .or_else(|| formats.first().copied())
            .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D { width: 1920, height: 1080 }
        };
        if extent.width == 0 || extent.height == 0 {
            // A minimized window: nothing to show until it has a size again.
            self.stale = true;
            return Ok(());
        }
        let count = match caps.max_image_count {
            0 => caps.min_image_count + 1,
            most => (caps.min_image_count + 1).min(most),
        };
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true)
            .old_swapchain(self.swapchain);
        // SAFETY: nothing of ours is in flight on the old chain once the queue is idle.
        unsafe {
            let queue = host.gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
            device.queue_wait_idle(*queue)?;
        }
        // SAFETY: the description lives through the call; the surface is ours.
        let swapchain = unsafe { self.loader.create_swapchain(&info, None) }?;
        // SAFETY: the old chain and its semaphores are idle (above).
        unsafe {
            if self.swapchain != vk::SwapchainKHR::null() {
                self.loader.destroy_swapchain(self.swapchain, None);
            }
            for &s in &self.ready {
                device.destroy_semaphore(s, None);
            }
        }
        self.ready.clear();
        self.swapchain = swapchain;
        // SAFETY: a plain query of the chain just made.
        self.images = unsafe { self.loader.get_swapchain_images(swapchain) }?;
        for _ in &self.images {
            // SAFETY: plain object creation.
            self.ready.push(unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?);
        }
        self.extent = extent;
        self.stale = false;
        Ok(())
    }

    fn show(&mut self, host: &Host, source: Option<(vk::Image, vk::Extent2D)>, color: [f32; 4]) -> Result<(), vk::Result> {
        if self.stale {
            self.remake(host)?;
            if self.stale {
                return Ok(());
            }
        }
        let device = &host.gpu.device;
        let frame = &self.frames[self.at];
        self.at = (self.at + 1) % self.frames.len();
        // SAFETY: the frame's objects are ours; the card is done with them
        // once its fence is signalled.
        unsafe { device.wait_for_fences(&[frame.done], true, u64::MAX) }?;
        // SAFETY: the semaphore is unsignalled (its last wait completed with the fence).
        let acquired = unsafe { self.loader.acquire_next_image(self.swapchain, u64::MAX, frame.acquired, vk::Fence::null()) };
        let index = match acquired {
            Ok((index, suboptimal)) => {
                self.stale |= suboptimal;
                index as usize
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let image = self.images[index];
        let whole = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let barrier = |from, to, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(whole)
        };
        // SAFETY: the buffer is not in flight (its fence was waited for); the
        // image is ours until presented.
        unsafe {
            device.reset_command_buffer(frame.commands, vk::CommandBufferResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device.begin_command_buffer(frame.commands, &begin)?;
            device.cmd_pipeline_barrier(
                frame.commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
            );
            match source {
                Some((from, size)) => {
                    // What the title's work wrote is done before it is read.
                    let ready = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                    device.cmd_pipeline_barrier(
                        frame.commands,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &ready,
                        &[],
                        &[],
                    );
                    let layers = vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1);
                    let corner = |w: u32, h: u32| vk::Offset3D { x: w as i32, y: h as i32, z: 1 };
                    let region = vk::ImageBlit::default()
                        .src_subresource(layers)
                        .src_offsets([vk::Offset3D::default(), corner(size.width, size.height)])
                        .dst_subresource(layers)
                        .dst_offsets([vk::Offset3D::default(), corner(self.extent.width, self.extent.height)]);
                    device.cmd_blit_image(
                        frame.commands,
                        from,
                        vk::ImageLayout::GENERAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                        vk::Filter::LINEAR,
                    );
                }
                None => device.cmd_clear_color_image(
                    frame.commands,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: color },
                    &[whole],
                ),
            }
            device.cmd_pipeline_barrier(
                frame.commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                )],
            );
            device.end_command_buffer(frame.commands)?;
            device.reset_fences(&[frame.done])?;
        }
        let waits = [frame.acquired];
        let stages = [vk::PipelineStageFlags::TRANSFER];
        let commands = [frame.commands];
        let signals = [self.ready[index]];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&commands)
            .signal_semaphores(&signals);
        host.gpu.submit(&submit, frame.done)?;
        let chains = [self.swapchain];
        let indices = [index as u32];
        let present = vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&chains).image_indices(&indices);
        let queue = host.gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the queue is held; the description lives through the call.
        match unsafe { self.loader.queue_present(*queue, &present) } {
            Ok(suboptimal) => self.stale |= suboptimal,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
            Err(e) => return Err(e),
        }
        Ok(())
    }
}

/// The title's window, or ours, and its messages.
#[cfg(windows)]
mod window {
    use windows_sys::Win32::Foundation::{HWND, LPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::*;

    /// This process's module handle, as Vulkan takes it.
    pub(super) fn instance() -> isize {
        // SAFETY: a plain query for our own module.
        unsafe { GetModuleHandleW(std::ptr::null()) as isize }
    }

    /// A visible top-level window of this process: the one the title made, if
    /// it made one.
    fn title_window() -> Option<HWND> {
        extern "system" fn visit(hwnd: HWND, found: LPARAM) -> i32 {
            let mut process = 0;
            // SAFETY: a window handle from the enumeration; `found` is ours.
            unsafe {
                GetWindowThreadProcessId(hwnd, &mut process);
                if process == GetCurrentProcessId() && IsWindowVisible(hwnd) != 0 {
                    *(found as *mut HWND) = hwnd;
                    return 0;
                }
            }
            1
        }
        let mut found: HWND = std::ptr::null_mut();
        // SAFETY: `found` outlives the enumeration, which only writes it.
        unsafe { EnumWindows(Some(visit), &raw mut found as LPARAM) };
        (!found.is_null()).then_some(found)
    }

    /// The title's window, or one of ours of the console's output size.
    pub(super) fn title_or_ours() -> Result<isize, String> {
        if let Some(hwnd) = title_window() {
            return Ok(hwnd as isize);
        }
        let name: Vec<u16> = "VIctory\0".encode_utf16().collect();
        // SAFETY: plain window creation; the class and title strings live
        // through the calls, and the window procedure is the system's.
        unsafe {
            let module = GetModuleHandleW(std::ptr::null());
            let class = WNDCLASSW {
                lpfnWndProc: Some(DefWindowProcW),
                hInstance: module,
                lpszClassName: name.as_ptr(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                ..std::mem::zeroed()
            };
            RegisterClassW(&class);
            let (width, height) = size();
            let hwnd = CreateWindowExW(
                0,
                name.as_ptr(),
                name.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                width,
                height,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                module,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                return Err("no window could be made".into());
            }
            Ok(hwnd as isize)
        }
    }

    /// `VICTORY_WINDOW=<width>x<height>`, else 1920 by 1080.
    fn size() -> (i32, i32) {
        std::env::var("VICTORY_WINDOW")
            .ok()
            .and_then(|v| {
                let (w, h) = v.split_once('x')?;
                Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
            })
            .unwrap_or((1920, 1080))
    }

    /// Hands the messages waiting for this thread's windows to them.
    pub(super) fn pump() {
        // SAFETY: plain message calls into a message of ours.
        unsafe {
            let mut message: MSG = std::mem::zeroed();
            while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_missing_host_is_none_and_said_once() {
        // On a machine with no Vulkan device this is `None`; with one, the
        // device has a name. Either way a second call answers the same.
        let first = super::host().map(|h| h.name().to_owned());
        let second = super::host().map(|h| h.name().to_owned());
        assert_eq!(first, second);
        if let Some(name) = first {
            assert!(!name.is_empty());
        }
    }
}
