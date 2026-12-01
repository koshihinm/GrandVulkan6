//! GPU memory for the native Vulkan backend.
//!
//! Vulkan guarantees only 4096 live `vkAllocateMemory` allocations, and the
//! title makes tens of thousands of buffers and images, so memory comes in
//! big blocks (64 MiB, one pool per memory type) that [`Allocator`] carves up
//! with a first-fit free list ([`FreeList`], pure and tested). A request over
//! half a block gets a block of its own.
//!
//! Every suballocation starts and ends on a multiple of the larger of the
//! resource's alignment and the device's `bufferImageGranularity`, so a
//! buffer and an image never share a granularity page and no linear/optimal
//! bookkeeping is needed.
//!
//! Host-visible blocks stay mapped for their whole life. [`VkBuffer::write`]
//! and [`VkBuffer::read`] flush and invalidate when the memory is not
//! coherent.
//!
//! shortcuts: no memory budget tracking (`VK_EXT_memory_budget`), no defrag,
//! no `VK_KHR_dedicated_allocation` hints, and an empty block is only given
//! back when its pool has another block.

use std::sync::{Arc, Mutex};

use ash::{Device, vk};

use crate::vk_gpu::Gpu;

/// The size of a pooled memory block.
pub const BLOCK_SIZE: vk::DeviceSize = 64 << 20;

/// Where a resource's memory should be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// On the card, not CPU-visible: textures, render targets, most buffers.
    DeviceLocal,
    /// CPU-written, GPU-read: staging and upload (system memory, coherent).
    Upload,
    /// GPU-written, CPU-read (cached where the device has it).
    Readback,
}

/// The memory type to use for `loc`: the first of the preferences below that
/// a type in `type_bits` meets. `None` when no type will do.
pub fn choose_type(
    types: &[vk::MemoryPropertyFlags],
    type_bits: u32,
    loc: Location,
) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    // (flags the type must have, flags it must not have), best first.
    let ladder: &[(F, F)] = match loc {
        Location::DeviceLocal => &[
            (F::DEVICE_LOCAL, F::HOST_VISIBLE),
            (F::DEVICE_LOCAL, F::empty()),
            (F::empty(), F::empty()),
        ],
        Location::Upload => &[
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
        Location::Readback => &[
            (F::HOST_VISIBLE | F::HOST_CACHED, F::empty()),
            (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            (F::HOST_VISIBLE, F::empty()),
        ],
    };
    for &(must, must_not) in ladder {
        for (index, flags) in types.iter().enumerate().take(32) {
            if type_bits & (1 << index) != 0 && flags.contains(must) && !flags.intersects(must_not)
            {
                return Some(index as u32);
            }
        }
    }
    None
}

/// The free ranges of one block, sorted by offset and never touching.
#[derive(Debug)]
pub struct FreeList {
    ranges: Vec<(u64, u64)>,
}

impl FreeList {
    pub fn new(size: u64) -> Self {
        Self {
            ranges: vec![(0, size)],
        }
    }

    /// An offset for `size` bytes that is a multiple of `align`, first fit.
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        let align = align.max(1);
        for i in 0..self.ranges.len() {
            let (offset, len) = self.ranges[i];
            let start = offset.checked_next_multiple_of(align)?;
            let pad = start - offset;
            if pad.checked_add(size)? > len {
                continue;
            }
            let end = start + size;
            let tail = offset + len - end;
            let mut left = Vec::with_capacity(2);
            if pad > 0 {
                left.push((offset, pad));
            }
            if tail > 0 {
                left.push((end, tail));
            }
            self.ranges.splice(i..=i, left);
            return Some(start);
        }
        None
    }

    /// Gives `size` bytes at `offset` back, joining its neighbours.
    pub fn free(&mut self, offset: u64, size: u64) {
        let i = self.ranges.partition_point(|r| r.0 < offset);
        debug_assert!(i == 0 || self.ranges[i - 1].0 + self.ranges[i - 1].1 <= offset);
        debug_assert!(i == self.ranges.len() || offset + size <= self.ranges[i].0);
        self.ranges.insert(i, (offset, size));
        if i + 1 < self.ranges.len() && self.ranges[i].0 + self.ranges[i].1 == self.ranges[i + 1].0
        {
            self.ranges[i].1 += self.ranges[i + 1].1;
            self.ranges.remove(i + 1);
        }
        if i > 0 && self.ranges[i - 1].0 + self.ranges[i - 1].1 == self.ranges[i].0 {
            self.ranges[i - 1].1 += self.ranges[i].1;
            self.ranges.remove(i);
        }
    }

    /// Whether the whole block of `size` bytes is free.
    pub fn is_empty(&self, size: u64) -> bool {
        self.ranges.len() == 1 && self.ranges[0] == (0, size)
    }
}

struct Block {
    memory: vk::DeviceMemory,
    /// Null when the memory type is not host-visible.
    mapped: *mut u8,
    free: FreeList,
}

#[derive(Default)]
struct Pool {
    blocks: Vec<Option<Block>>,
}

struct State {
    pools: Vec<Pool>,
    /// Per memory type: bytes of device memory allocated (blocks and
    /// memory of its own), and bytes handed out of it.
    allocated: Vec<u64>,
    used: Vec<u64>,
}

// SAFETY: the raw pointers in `Block` are mappings of device memory that are
// only used through the owner of the allocation they were handed out in.
unsafe impl Send for State {}

/// A piece of device memory.
#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub memory: vk::DeviceMemory,
    /// Offset of the piece in `memory`.
    pub offset: u64,
    pub size: u64,
    /// Where the piece is in the host's address space, null if the memory
    /// type is not host-visible.
    mapped: *mut u8,
    /// The size of `memory`, for flushes.
    memory_size: u64,
    type_index: u32,
    /// The block in the type's pool, or `u32::MAX` for a block of its own.
    block: u32,
    coherent: bool,
}

// SAFETY: see `State`.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    pub fn is_mapped(&self) -> bool {
        !self.mapped.is_null()
    }
}

/// Hands out device memory. Make one with [`Allocator::new`]; it is shared
/// by the buffers and images it makes (they give their memory back when
/// dropped), so it must outlive none of them: it is reference counted.
pub struct Allocator {
    device: Device,
    types: Vec<vk::MemoryPropertyFlags>,
    granularity: u64,
    atom: u64,
    /// The largest device-local heap's size.
    card: u64,
    state: Mutex<State>,
}

impl Allocator {
    pub fn new(host: &Gpu) -> Arc<Self> {
        // SAFETY: plain queries of the host's own device.
        let (memory, limits) = unsafe {
            (
                host.instance
                    .get_physical_device_memory_properties(host.physical_device),
                host.instance
                    .get_physical_device_properties(host.physical_device)
                    .limits,
            )
        };
        let types: Vec<_> = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .map(|t| t.property_flags)
            .collect();
        let pools = types.iter().map(|_| Pool::default()).collect();
        let count = types.len();
        let card = memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        Arc::new(Self {
            device: host.device.clone(),
            types,
            granularity: limits.buffer_image_granularity.max(1),
            atom: limits.non_coherent_atom_size.max(1),
            card,
            state: Mutex::new(State {
                pools,
                allocated: vec![0; count],
                used: vec![0; count],
            }),
        })
    }

    /// Memory for a resource with `requirements`.
    pub fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        loc: Location,
    ) -> Result<Allocation, vk::Result> {
        let type_index = choose_type(&self.types, requirements.memory_type_bits, loc)
            .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let flags = self.types[type_index as usize];
        let host_visible = flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let align = requirements.alignment.max(self.granularity);
        let size = requirements
            .size
            .checked_next_multiple_of(align)
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;

        if size > BLOCK_SIZE / 2 {
            let (memory, mapped) = self.new_memory(type_index, size, host_visible)?;
            {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                state.allocated[type_index as usize] += size;
                state.used[type_index as usize] += size;
            }
            return Ok(Allocation {
                memory,
                offset: 0,
                size,
                mapped,
                memory_size: size,
                type_index,
                block: u32::MAX,
                coherent,
            });
        }

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *guard;
        let pool = &mut state.pools[type_index as usize];
        for (n, block) in pool.blocks.iter_mut().enumerate() {
            let Some(block) = block else { continue };
            if let Some(offset) = block.free.alloc(size, align) {
                state.used[type_index as usize] += size;
                return Ok(Self::piece(
                    block, n as u32, type_index, offset, size, coherent,
                ));
            }
        }
        let (memory, mapped) = self.new_memory(type_index, BLOCK_SIZE, host_visible)?;
        let mut block = Block {
            memory,
            mapped,
            free: FreeList::new(BLOCK_SIZE),
        };
        let offset = block
            .free
            .alloc(size, align)
            .expect("a new block holds a request of at most half its size");
        let slot = match pool.blocks.iter().position(Option::is_none) {
            Some(n) => n,
            None => {
                pool.blocks.push(None);
                pool.blocks.len() - 1
            }
        };
        let piece = Self::piece(&block, slot as u32, type_index, offset, size, coherent);
        pool.blocks[slot] = Some(block);
        state.allocated[type_index as usize] += BLOCK_SIZE;
        state.used[type_index as usize] += size;
        Ok(piece)
    }

    fn piece(
        block: &Block,
        n: u32,
        type_index: u32,
        offset: u64,
        size: u64,
        coherent: bool,
    ) -> Allocation {
        Allocation {
            memory: block.memory,
            offset,
            size,
            // SAFETY: `offset` is inside the block's mapping.
            mapped: if block.mapped.is_null() {
                block.mapped
            } else {
                unsafe { block.mapped.add(offset as usize) }
            },
            memory_size: BLOCK_SIZE,
            type_index,
            block: n,
            coherent,
        }
    }

    fn new_memory(
        &self,
        type_index: u32,
        size: u64,
        host_visible: bool,
    ) -> Result<(vk::DeviceMemory, *mut u8), vk::Result> {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(type_index);
        // SAFETY: a plain allocation on our device.
        let memory = unsafe { self.device.allocate_memory(&info, None)? };
        if !host_visible {
            return Ok((memory, std::ptr::null_mut()));
        }
        // SAFETY: the memory is host-visible and not mapped yet.
        match unsafe {
            self.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => Ok((memory, ptr.cast())),
            Err(error) => {
                // SAFETY: made above, not in use.
                unsafe { self.device.free_memory(memory, None) };
                Err(error)
            }
        }
    }

    /// Gives an allocation back. The resource using it must be destroyed
    /// first and the GPU done with it.
    pub fn free(&self, allocation: &Allocation) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let t = allocation.type_index as usize;
        state.used[t] = state.used[t].saturating_sub(allocation.size);
        if allocation.block == u32::MAX {
            state.allocated[t] = state.allocated[t].saturating_sub(allocation.size);
            // SAFETY: a block of its own, ours alone.
            unsafe { self.device.free_memory(allocation.memory, None) };
            return;
        }
        let pool = &mut state.pools[allocation.type_index as usize];
        let Some(block) = pool.blocks[allocation.block as usize].as_mut() else {
            return;
        };
        block.free.free(allocation.offset, allocation.size);
        let spare = pool.blocks.iter().filter(|b| b.is_some()).count() > 1;
        let n = allocation.block as usize;
        if spare
            && pool.blocks[n]
                .as_ref()
                .is_some_and(|b| b.free.is_empty(BLOCK_SIZE))
            && let Some(block) = pool.blocks[n].take()
        {
            // SAFETY: nothing is allocated in it any more.
            unsafe { self.device.free_memory(block.memory, None) };
            state.allocated[t] = state.allocated[t].saturating_sub(BLOCK_SIZE);
        }
    }

    /// Bytes of device-local memory allocated, and the card's (largest
    /// device-local heap's) size.
    pub fn on_card(&self) -> (u64, u64) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let used = (0..self.types.len())
            .filter(|&t| self.types[t].contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .map(|t| state.allocated[t])
            .sum();
        (used, self.card)
    }

    /// Per memory type in use: whether it is on the card, MiB allocated
    /// from the device, and MiB of that handed out (for the log).
    pub fn usage(&self) -> Vec<(bool, u64, u64)> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (0..self.types.len())
            .filter(|&t| state.allocated[t] > 0)
            .map(|t| {
                (
                    self.types[t].contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                    state.allocated[t] >> 20,
                    state.used[t] >> 20,
                )
            })
            .collect()
    }

    /// Flush range for `[offset, offset + len)` of `allocation`, widened to
    /// the device's atom size and kept inside the memory.
    fn range(
        &self,
        allocation: &Allocation,
        offset: u64,
        len: u64,
    ) -> vk::MappedMemoryRange<'static> {
        let start = (allocation.offset + offset) / self.atom * self.atom;
        let end = (allocation.offset + offset + len)
            .next_multiple_of(self.atom)
            .min(allocation.memory_size);
        vk::MappedMemoryRange::default()
            .memory(allocation.memory)
            .offset(start)
            .size(end - start)
    }

    /// A buffer with its own memory in `loc`.
    pub fn create_buffer(
        self: &Arc<Self>,
        size: u64,
        usage: vk::BufferUsageFlags,
        loc: Location,
    ) -> Result<VkBuffer, vk::Result> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `info` outlives the call.
        let buffer = unsafe { self.device.create_buffer(&info, None)? };
        // SAFETY: `buffer` was just made.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let allocation = match self.allocate(requirements, loc) {
            Ok(a) => a,
            Err(error) => {
                // SAFETY: made above, unused.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
        // SAFETY: the memory is big enough and fits the buffer's type.
        if let Err(error) = unsafe {
            self.device
                .bind_buffer_memory(buffer, allocation.memory, allocation.offset)
        } {
            self.free(&allocation);
            // SAFETY: made above, unused.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(error);
        }
        Ok(VkBuffer {
            allocator: self.clone(),
            buffer,
            allocation,
            size,
        })
    }

    /// An image with its own memory in `loc`.
    pub fn create_image(
        self: &Arc<Self>,
        info: &vk::ImageCreateInfo<'_>,
        loc: Location,
    ) -> Result<VkImage, vk::Result> {
        // SAFETY: `info` is the caller's valid description.
        let image = unsafe { self.device.create_image(info, None)? };
        // SAFETY: `image` was just made.
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        let allocation = match self.allocate(requirements, loc) {
            Ok(a) => a,
            Err(error) => {
                // SAFETY: made above, unused.
                unsafe { self.device.destroy_image(image, None) };
                return Err(error);
            }
        };
        // SAFETY: the memory is big enough and fits the image's type.
        if let Err(error) = unsafe {
            self.device
                .bind_image_memory(image, allocation.memory, allocation.offset)
        } {
            self.free(&allocation);
            // SAFETY: made above, unused.
            unsafe { self.device.destroy_image(image, None) };
            return Err(error);
        }
        Ok(VkImage {
            allocator: self.clone(),
            image,
            allocation,
        })
    }

    /// A device-local buffer holding `data`, filled through a staging buffer
    /// and a one-off copy on the graphics queue (waited for). For bring-up
    /// and small uploads: the real path batches.
    pub fn upload_buffer(
        self: &Arc<Self>,
        host: &Gpu,
        data: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<VkBuffer, vk::Result> {
        let size = data.len().max(1) as u64;
        let staging =
            self.create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, Location::Upload)?;
        staging.write(0, data)?;
        let target = self.create_buffer(
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            Location::DeviceLocal,
        )?;
        let mut commands = host.create_command_context()?;
        let region = vk::BufferCopy::default().size(data.len() as u64);
        // SAFETY: the context is recording; both buffers are alive until the
        // submission below has finished.
        unsafe {
            self.device
                .cmd_copy_buffer(commands.buffer, staging.buffer, target.buffer, &[region]);
            commands.end()?;
        }
        host.submit_command_buffers(&[commands.buffer])?;
        Ok(target)
    }
}

/// A buffer and its memory.
pub struct VkBuffer {
    allocator: Arc<Allocator>,
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
    pub size: u64,
}

impl VkBuffer {
    /// The buffer's bytes in the host's address space, if its memory is
    /// host-visible.
    pub fn mapped_ptr(&self) -> Option<*mut u8> {
        self.allocation
            .is_mapped()
            .then_some(self.allocation.mapped)
    }

    fn check(&self, offset: u64, len: usize) -> Result<*mut u8, vk::Result> {
        let ptr = self
            .mapped_ptr()
            .ok_or(vk::Result::ERROR_MEMORY_MAP_FAILED)?;
        match offset.checked_add(len as u64) {
            Some(end) if end <= self.size => {
                // SAFETY: inside the buffer, which is inside the mapping.
                Ok(unsafe { ptr.add(offset as usize) })
            }
            _ => Err(vk::Result::ERROR_MEMORY_MAP_FAILED),
        }
    }

    /// Copies `data` to `offset`, flushing if the memory is not coherent.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<(), vk::Result> {
        let dst = self.check(offset, data.len())?;
        // SAFETY: `check` kept the range inside the mapping; `data` is a
        // different allocation.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
        if !self.allocation.coherent && !data.is_empty() {
            let range = self
                .allocator
                .range(&self.allocation, offset, data.len() as u64);
            // SAFETY: a range of mapped memory of ours.
            unsafe { self.allocator.device.flush_mapped_memory_ranges(&[range])? };
        }
        Ok(())
    }

    /// Copies from `offset` into `out`, invalidating first if the memory is
    /// not coherent. The GPU must be done writing it.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), vk::Result> {
        let src = self.check(offset, out.len())?;
        if !self.allocation.coherent && !out.is_empty() {
            let range = self
                .allocator
                .range(&self.allocation, offset, out.len() as u64);
            // SAFETY: a range of mapped memory of ours.
            unsafe {
                self.allocator
                    .device
                    .invalidate_mapped_memory_ranges(&[range])?
            };
        }
        // SAFETY: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

impl Drop for VkBuffer {
    fn drop(&mut self) {
        // SAFETY: ours alone; the owner makes sure the GPU is done with it.
        unsafe { self.allocator.device.destroy_buffer(self.buffer, None) };
        self.allocator.free(&self.allocation);
    }
}

/// An image and its memory. Views are the caller's.
pub struct VkImage {
    allocator: Arc<Allocator>,
    pub image: vk::Image,
    pub allocation: Allocation,
}

impl Drop for VkImage {
    fn drop(&mut self) {
        // SAFETY: ours alone; the owner makes sure the GPU is done with it.
        unsafe { self.allocator.device.destroy_image(self.image, None) };
        self.allocator.free(&self.allocation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    #[test]
    fn free_list_hands_out_aligned_first_fit_offsets() {
        let mut f = FreeList::new(1024);
        assert_eq!(f.alloc(100, 1), Some(0));
        assert_eq!(f.alloc(100, 256), Some(256));
        // The 156 bytes skipped for alignment are still there.
        assert_eq!(f.alloc(100, 1), Some(100));
        assert_eq!(f.alloc(800, 1), None);
        // What is left: 56 bytes at 200 and 668 at 356.
        assert_eq!(f.alloc(668, 1), Some(356));
        assert_eq!(f.alloc(56, 1), Some(200));
        assert_eq!(f.alloc(1, 1), None);
    }

    #[test]
    fn free_list_joins_neighbours_back_into_one_block() {
        let mut f = FreeList::new(1000);
        let a = f.alloc(100, 1).unwrap();
        let b = f.alloc(100, 1).unwrap();
        let c = f.alloc(100, 1).unwrap();
        assert!(!f.is_empty(1000));
        f.free(b, 100);
        f.free(a, 100);
        f.free(c, 100);
        assert!(f.is_empty(1000));
        assert_eq!(f.alloc(1000, 1), Some(0));
    }

    #[test]
    fn free_list_reuses_a_hole_and_refuses_what_does_not_fit() {
        let mut f = FreeList::new(300);
        let a = f.alloc(100, 1).unwrap();
        let _b = f.alloc(100, 1).unwrap();
        let _c = f.alloc(100, 1).unwrap();
        assert_eq!(f.alloc(1, 1), None);
        f.free(a, 100);
        assert_eq!(f.alloc(101, 1), None);
        assert_eq!(f.alloc(100, 1), Some(a));
    }

    #[test]
    fn free_list_alignment_can_make_a_range_too_small() {
        let mut f = FreeList::new(100);
        assert_eq!(f.alloc(10, 1), Some(0));
        // 90 bytes remain at 10, but an aligned 90 would start at 64.
        assert_eq!(f.alloc(90, 64), None);
        assert_eq!(f.alloc(36, 64), Some(64));
    }

    #[test]
    fn memory_types_follow_the_location() {
        let types = [
            F::DEVICE_LOCAL,                                      // 0: VRAM
            F::HOST_VISIBLE | F::HOST_COHERENT,                   // 1: system, write-combined
            F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, // 2: BAR
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,  // 3: system, cached
        ];
        let all = 0b1111;
        assert_eq!(choose_type(&types, all, Location::DeviceLocal), Some(0));
        assert_eq!(choose_type(&types, all, Location::Upload), Some(1));
        assert_eq!(choose_type(&types, all, Location::Readback), Some(3));
        // Without plain VRAM, device-local falls back to the BAR type.
        assert_eq!(choose_type(&types, 0b1100, Location::DeviceLocal), Some(2));
        // A buffer that may only live in type 2 still gets an upload type.
        assert_eq!(choose_type(&types, 0b0100, Location::Upload), Some(2));
        // No host-visible type allowed: no upload memory.
        assert_eq!(choose_type(&types, 0b0001, Location::Upload), None);
        // Device-local with nothing device-local allowed takes any type.
        assert_eq!(choose_type(&types, 0b0010, Location::DeviceLocal), Some(1));
    }
}
