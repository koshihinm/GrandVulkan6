//! Title memory as Vulkan buffers, without copies.
//!
//! The console's memory is unified: a GPU address is a CPU address, and the
//! title's buffers (vertices, indices, constants, root views, upload rings)
//! are plain memory of its process. `VK_EXT_external_memory_host` imports
//! such memory as device memory, so the card reads and writes the very
//! bytes the title does, with nothing to copy or keep in step.
//!
//! An address is looked up in the operating system's map of committed
//! memory ([`region`]); a window of that region around the address (at most
//! [`WINDOW`] bytes, page-aligned) is imported once and kept, with a buffer
//! over all of it. [`TitleMemory::buffer`] answers an address with that
//! buffer, the offset into it and the bytes after the address.
//!
//! shortcut: imports are never released (memory the title frees and
//! commits again at the same place keeps the old import: the pages are the
//! same, so it stays valid unless they are decommitted, which the title
//! does for the pages of the physical page pools only).

use ash::vk;

use crate::vk_gpu::Gpu;

/// The most bytes one import covers.
pub const WINDOW: u64 = 256 << 20;

/// One import: `[base, base + len)` of title memory, and a buffer over it.
struct Import {
    base: u64,
    len: u64,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    /// The buffer's address on the card (0 without device addresses).
    device_address: u64,
}

/// The title's memory imported so far.
pub struct TitleMemory {
    gpu: &'static Gpu,
    loader: ash::ext::external_memory_host::Device,
    /// `minImportedHostPointerAlignment`.
    align: u64,
    imports: Vec<Import>,
    /// Imports refused, by region base (said once each).
    refused: std::collections::HashSet<u64>,
}

/// The committed region of the process's memory that holds `address`:
/// `(base, length)`, or `None` if it is not committed memory.
#[cfg(windows)]
pub fn region(address: u64) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a plain query into a structure of ours.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    if n == 0 || info.State != MEM_COMMIT {
        return None;
    }
    Some((info.BaseAddress as u64, info.RegionSize as u64))
}

/// As above, from `/proc/self/maps` (tests).
#[cfg(not(windows))]
pub fn region(address: u64) -> Option<(u64, u64)> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines().find_map(|line| {
        let (range, _) = line.split_once(' ')?;
        let (start, end) = range.split_once('-')?;
        let (start, end) = (u64::from_str_radix(start, 16).ok()?, u64::from_str_radix(end, 16).ok()?);
        (start..end).contains(&address).then_some((start, end - start))
    })
}

impl TitleMemory {
    /// `None` without `VK_EXT_external_memory_host`.
    pub fn new(gpu: &'static Gpu) -> Option<TitleMemory> {
        if !gpu.host_import {
            return None;
        }
        let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        // SAFETY: a plain query; the chain lives through the call.
        unsafe { gpu.instance.get_physical_device_properties2(gpu.physical_device, &mut properties) };
        Some(TitleMemory {
            gpu,
            loader: ash::ext::external_memory_host::Device::new(&gpu.instance, &gpu.device),
            align: host.min_imported_host_pointer_alignment.max(4096),
            imports: Vec::new(),
            refused: Default::default(),
        })
    }

    /// The buffer that holds title memory at `address`, the offset of the
    /// address in it, and the bytes from the address to the buffer's end;
    /// `None` if the address is not committed memory or cannot be imported.
    /// `want` bytes from the address are covered when the region has them.
    pub fn buffer(&mut self, address: u64, want: u64) -> Option<(vk::Buffer, u64, u64)> {
        if address == 0 {
            return None;
        }
        let found = |i: &Import| (i.base..i.base + i.len).contains(&address) && (i.base + i.len - address >= want.min(i.len));
        if let Some(i) = self.imports.iter().find(|i| found(i)) {
            return Some((i.buffer, address - i.base, i.base + i.len - address));
        }
        let (region_base, region_len) = region(address)?;
        let region_end = region_base + region_len;
        // A window around the address: some before (structures are read
        // backwards too), most after, inside the region, aligned.
        let start = address.saturating_sub(WINDOW / 4).max(region_base) / self.align * self.align;
        let start = start.max(region_base.div_ceil(self.align) * self.align);
        let end = (start + WINDOW).min(region_end) / self.align * self.align;
        if end <= address || self.refused.contains(&region_base) {
            return None;
        }
        match self.import(start, end - start) {
            Ok(import) => {
                let answer = (import.buffer, address - import.base, import.base + import.len - address);
                self.imports.push(import);
                Some(answer)
            }
            Err(e) => {
                if self.refused.insert(region_base) {
                    tracing::warn!(
                        region = format_args!("{region_base:#x}+{region_len:#x}"),
                        "title memory not imported into Vulkan ({e:?})"
                    );
                }
                None
            }
        }
    }

    fn import(&self, base: u64, len: u64) -> Result<Import, vk::Result> {
        let device = &self.gpu.device;
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `base` is committed memory of this process, aligned.
        unsafe {
            (self.loader.fp().get_memory_host_pointer_properties_ext)(
                device.handle(),
                kind,
                base as *const std::ffi::c_void,
                &mut properties,
            )
            .result()?
        };
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let usage = if self.gpu.device_addresses { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
        let info = vk::BufferCreateInfo::default().size(len).usage(usage).push_next(&mut external);
        // SAFETY: plain creation.
        let buffer = unsafe { device.create_buffer(&info, None)? };
        // SAFETY: `buffer` was just made.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let bits = properties.memory_type_bits & requirements.memory_type_bits;
        let Some(memory_type) = (0..32).find(|i| bits & (1 << i) != 0) else {
            // SAFETY: made above, unused.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
        };
        let mut imported = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(kind)
            .host_pointer(base as *mut std::ffi::c_void);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(memory_type)
            .push_next(&mut imported);
        if self.gpu.device_addresses {
            alloc = alloc.push_next(&mut flags);
        }
        // SAFETY: the pointer is aligned, committed and stays so (title memory).
        let memory = match unsafe { device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: the memory covers the buffer.
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(e);
        }
        let device_address = if self.gpu.device_addresses {
            // SAFETY: the buffer is bound and made for device addresses.
            unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) }
        } else {
            0
        };
        Ok(Import { base, len, memory, buffer, device_address })
    }

    /// Which import holds the card address `at`: as a title memory address,
    /// for a fault report; `None` if none does (or addresses are unknown).
    pub fn title_address_of(&self, at: u64) -> Option<u64> {
        self.imports
            .iter()
            .find(|i| i.device_address != 0 && (i.device_address..i.device_address + i.len).contains(&at))
            .map(|i| i.base + (at - i.device_address))
    }

    /// The imports as `(title base, length, card address)`, for a report.
    pub fn windows(&self) -> Vec<(u64, u64, u64)> {
        self.imports.iter().map(|i| (i.base, i.len, i.device_address)).collect()
    }

    /// Bytes imported so far.
    pub fn imported_bytes(&self) -> u64 {
        self.imports.iter().map(|i| i.len).sum()
    }
}

impl Drop for TitleMemory {
    fn drop(&mut self) {
        // SAFETY: the owner waited for the card.
        unsafe {
            for i in &self.imports {
                self.gpu.device.destroy_buffer(i.buffer, None);
                self.gpu.device.free_memory(i.memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Title memory written by the CPU is copied by the card into a
    /// buffer of ours, and the card's write into title memory is seen by
    /// the CPU: one memory, no copies.
    #[test]
    fn the_card_reads_and_writes_title_memory_in_place() {
        let Some(gpu) = Gpu::headless() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let Some(mut memory) = TitleMemory::new(gpu) else {
            eprintln!("no VK_EXT_external_memory_host; skipped");
            return;
        };
        // "Title memory": a page-aligned allocation of ours.
        let layout = std::alloc::Layout::from_size_align(1 << 20, 1 << 16).unwrap();
        // SAFETY: a fresh allocation, freed at the end (after the card is done).
        let title = unsafe { std::alloc::alloc_zeroed(layout) };
        let address = title as u64 + 0x1234 * 4;
        // SAFETY: inside the allocation.
        unsafe { (address as *mut u32).write(0xC0FF_EE00) };
        let (buffer, offset, available) = memory.buffer(address, 64).expect("imported");
        assert!(available >= 64);

        // Copy the word 64 bytes on, within title memory.
        let mut commands = gpu.create_command_context().unwrap();
        let region = vk::BufferCopy::default().src_offset(offset).dst_offset(offset + 64).size(4);
        // SAFETY: recording; both ranges lie in the import.
        unsafe {
            gpu.device.cmd_copy_buffer(commands.buffer, buffer, buffer, &[region]);
            commands.end().unwrap();
        }
        gpu.submit_command_buffers(&[commands.buffer]).unwrap();
        // SAFETY: inside the allocation; the card is done (the submission was waited for).
        assert_eq!(unsafe { ((address + 64) as *const u32).read_volatile() }, 0xC0FF_EE00);
        assert!(memory.imported_bytes() > 0);
        // A second address in the same window is the same import.
        assert_eq!(memory.buffer(address + 4, 4).map(|b| b.0), Some(buffer));
        drop(memory);
        // SAFETY: allocated above with this layout.
        unsafe { std::alloc::dealloc(title, layout) };
    }
}
