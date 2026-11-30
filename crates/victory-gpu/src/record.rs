//! What a command list records: each call the title makes on a list, kept
//! as a [`Cmd`] in the list, in order, until the list is reset. A
//! submission hands the lists' commands to the Vulkan executor
//! (`crate::vk_exec`).
//!
//! The list methods here take the title's arguments as the console's
//! D3D12.X passes them (the PC layouts: `D3D12_VIEWPORT`, `RECT`,
//! `D3D12_INDEX_BUFFER_VIEW`, CPU descriptor handles).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;

use crate::object::This;

/// One recorded call.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Cmd {
    /// `SetPipelineState`.
    Pipeline(usize),
    /// `OMSetRenderTargets`: render target view handles, then the depth
    /// view's (0 for none).
    Targets { rtvs: Vec<u64>, dsv: u64 },
    ClearRtv { handle: u64, color: [f32; 4] },
    /// Flags: 1 depth, 2 stencil.
    ClearDsv { handle: u64, flags: u32, depth: f32, stencil: u8 },
    /// `(x, y, width, height, min depth, max depth)` each.
    Viewports(Vec<[f32; 6]>),
    /// `(left, top, right, bottom)` each.
    Scissors(Vec<[i32; 4]>),
    Topology(u32),
    /// `OMSetBlendFactor`.
    BlendFactor([f32; 4]),
    /// `OMSetStencilRef`.
    StencilRef(u32),
    /// `OMSetDepthBounds`: min, max.
    DepthBounds(f32, f32),
    /// The descriptor heaps' objects.
    Heaps(Vec<usize>),
    /// A root descriptor table: its GPU handle.
    Table { compute: bool, slot: u32, handle: u64 },
    /// Root constants written at `offset` (words) of root parameter `slot`.
    Constants { compute: bool, slot: u32, offset: u32, values: Vec<u32> },
    /// A root CBV, SRV or UAV: its GPU address.
    View { compute: bool, slot: u32, address: u64 },
    IndexBuffer { address: u64, size: u32, format: u32 },
    /// `IASetVertexBuffers`: from slot `start`, each view's address, bytes
    /// and stride.
    VertexBuffers { start: u32, views: Vec<(u64, u32, u32)> },
    Draw { vertices: u32, instances: u32, first: u32, first_instance: u32 },
    DrawIndexed { indices: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    DispatchMesh { x: u32, y: u32, z: u32 },
    /// A mesh dispatch whose group count is the dword at `address` (title
    /// memory, written by the card).
    DispatchMeshIndirect { address: u64 },
    CopyResource { dst: usize, src: usize },
    /// Texture to texture: subresources, destination origin, source box
    /// (`left, top, front, right, bottom, back`; `None`: all of it).
    CopyTexture { dst: usize, dst_sub: u32, src: usize, src_sub: u32, at: [u32; 3], area: Option<[u32; 6]> },
    /// Bytes of title memory to title memory (buffer copies).
    CopyMemory { dst: u64, src: u64, len: u64 },
    /// Between a texture's subresource and a buffer footprint in title
    /// memory at `address` (format, width, height, depth, row pitch): into
    /// the texture at `at`, or (`to_texture` false) out of it into the
    /// footprint at `at`; `area` the source box.
    CopyFootprint { to_texture: bool, texture: usize, sub: u32, address: u64, footprint: [u32; 5], at: [u32; 3], area: Option<[u32; 6]> },
    /// `ResolveSubresource`: a multisampled subresource into a plain one.
    Resolve { dst: usize, dst_sub: u32, src: usize, src_sub: u32 },
    /// `ExecuteIndirect` of a signature of one draw (`kind` 0), indexed
    /// draw (1), dispatch (2) or mesh dispatch (10): up to `max` records of
    /// `stride` bytes at `address` (title memory), as many as the dword at
    /// `count` says if there is one.
    Indirect { kind: u32, address: u64, stride: u32, max: u32, count: Option<u64> },
    /// A resource barrier: the work before is done before the work after.
    Barrier,
}

/// The commands of a list, kept beside the console layout.
pub(crate) type Recording = Mutex<Vec<Cmd>>;

/// Adds `cmd` to `this` list's recording.
pub(crate) fn record(this: This, cmd: Cmd) {
    if let Some(cmds) = crate::list::recording(this) {
        cmds.lock().unwrap_or_else(|e| e.into_inner()).push(cmd);
    }
}

/// `count` items at `items`, or none.
fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items, count as usize) }
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

pub(crate) extern "system" fn topology(this: This, topology: u32) {
    record(this, Cmd::Topology(topology));
}
pub(crate) extern "system" fn viewports(this: This, count: u32, viewports: *const [f32; 6]) {
    record(this, Cmd::Viewports(items(viewports, count).to_vec()));
}
pub(crate) extern "system" fn scissors(this: This, count: u32, rects: *const [i32; 4]) {
    record(this, Cmd::Scissors(items(rects, count).to_vec()));
}
pub(crate) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    record(this, Cmd::Heaps(items(heaps, count).iter().map(|&h| h as usize).collect()));
}
pub(crate) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    record(this, Cmd::Table { compute: true, slot, handle });
}
pub(crate) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    record(this, Cmd::Table { compute: false, slot, handle });
}
pub(crate) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    record(this, Cmd::Constants { compute: true, slot, offset, values: vec![value] });
}
pub(crate) extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    record(this, Cmd::Constants { compute: false, slot, offset, values: vec![value] });
}
pub(crate) extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    record(this, Cmd::Constants { compute: true, slot, offset, values: items(values, count).to_vec() });
}
pub(crate) extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    record(this, Cmd::Constants { compute: false, slot, offset, values: items(values, count).to_vec() });
}
pub(crate) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    record(this, Cmd::View { compute: true, slot, address });
}
pub(crate) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    record(this, Cmd::View { compute: false, slot, address });
}
pub(crate) extern "system" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: the title passes a view or null.
    let cmd = match unsafe { view.as_ref() } {
        Some(v) => Cmd::IndexBuffer { address: v.address, size: v.size, format: v.format },
        None => Cmd::IndexBuffer { address: 0, size: 0, format: 0 },
    };
    record(this, cmd);
}
pub(crate) extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const IndexView) {
    // `D3D12_VERTEX_BUFFER_VIEW` has the index view's layout: address,
    // bytes, then the stride where the index view has its format.
    let views = items(views, count).iter().map(|v| (v.address, v.size, v.format)).collect();
    record(this, Cmd::VertexBuffers { start, views });
}
pub(crate) extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let rtvs: Vec<u64> = if one_range != 0 && !handles.is_null() {
        // SAFETY: the title passes at least the first handle.
        let first = unsafe { *handles };
        (0..u64::from(count)).map(|i| first + 128 * i).collect()
    } else {
        items(handles, count).to_vec()
    };
    // SAFETY: the title passes a handle or null.
    let dsv = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    record(this, Cmd::Targets { rtvs, dsv });
}
pub(crate) extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    crate::list::count_draw();
    record(this, Cmd::Draw { vertices, instances, first, first_instance });
}
pub(crate) extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    crate::list::count_draw();
    record(this, Cmd::DrawIndexed { indices, instances, first, base, first_instance });
}
pub(crate) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    crate::list::count_dispatch();
    record(this, Cmd::Dispatch { x, y, z });
}
pub(crate) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    crate::list::count_draw();
    record(this, Cmd::DispatchMesh { x, y, z });
}
pub(crate) extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, indirect: u64, _payload: u64) {
    crate::list::count_draw();
    if indirect == 0 {
        record(this, Cmd::DispatchMesh { x, y: 1, z: 1 });
    } else {
        record(this, Cmd::DispatchMeshIndirect { address: indirect });
    }
}
pub(crate) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: the title passes four floats or null (null: all ones).
    record(this, Cmd::BlendFactor(unsafe { factor.as_ref() }.copied().unwrap_or([1.0; 4])));
}
pub(crate) extern "system" fn stencil_ref(this: This, value: u32) {
    record(this, Cmd::StencilRef(value));
}
pub(crate) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    record(this, Cmd::DepthBounds(min, max));
}
pub(crate) extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], _count: u32, _rects: *const u8) {
    // SAFETY: the title passes four floats or null.
    let color = unsafe { color.as_ref() }.copied().unwrap_or_default();
    record(this, Cmd::ClearRtv { handle, color });
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    _count: u32,
    _rects: *const u8,
) {
    record(this, Cmd::ClearDsv { handle, flags, depth, stencil });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layouts_are_the_pc_ones() {
        assert_eq!(std::mem::size_of::<IndexView>(), 16);
        assert_eq!(std::mem::size_of::<[f32; 6]>(), 24);
    }
}
