//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Shader containers are kept, shared by content hash (decision 0003), for
//! the host (Vulkan) pipelines to be made from once the translator writes
//! SPIR-V; until then no host pipeline is made. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
}

impl Shader {
    /// The container the title passed.
    pub(crate) fn container(&self) -> &[u8] {
        &self.container
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];


/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
            })
        })
        .clone()
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// A graphics pipeline's fixed-function state.
    state: Option<Arc<GraphicsState>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// A graphics pipeline's fixed-function state, as the description's
/// structures hold it (`D3D12_BLEND_DESC`, `D3D12_RASTERIZER_DESC`,
/// `D3D12_DEPTH_STENCIL_DESC` words), for the host pipeline.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphicsState {
    /// Alpha to coverage, independent blend, then eight targets of ten
    /// words: blend on, logic op on, source, destination, op, alpha
    /// source, destination, op, logic op, write mask.
    pub(crate) blend: [u32; 82],
    pub(crate) sample_mask: u32,
    /// Fill, cull, front counter-clockwise, depth bias, bias clamp (f32),
    /// slope-scaled bias (f32), depth clip, multisample, lines, forced
    /// samples, conservative.
    pub(crate) raster: [u32; 11],
    /// Depth on, depth write mask, depth function, stencil on, the read
    /// and write masks (bytes 0 and 1), then front and back faces (fail,
    /// depth fail, pass, function), then (depth-stencil 1) depth bounds.
    pub(crate) depth: [u32; 14],
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
    pub(crate) topology: u32,
    /// `DXGI_FORMAT`s of the render targets.
    pub(crate) targets: Vec<u32>,
    pub(crate) depth_format: u32,
    pub(crate) samples: u32,
    /// The input layout (`D3D12_INPUT_ELEMENT_DESC`s): what the vertex
    /// stage's inputs are read from in the vertex buffers.
    pub(crate) inputs: Vec<InputElement>,
}

/// One element of an input layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InputElement {
    pub(crate) semantic: String,
    pub(crate) index: u32,
    /// `DXGI_FORMAT`.
    pub(crate) format: u32,
    /// The vertex buffer slot.
    pub(crate) slot: u32,
    /// Bytes into the slot's element; `u32::MAX`: after the previous one.
    pub(crate) offset: u32,
    pub(crate) per_instance: bool,
}

/// The `count` elements of an input layout at `at` (32 bytes each: semantic
/// name, index, format, slot, offset, class, step rate), copied out of the
/// title's memory.
fn input_layout(at: *const u8, count: u32) -> Vec<InputElement> {
    if at.is_null() || count > 64 {
        return Vec::new();
    }
    (0..count as usize)
        .filter_map(|i| {
            // SAFETY: the title passes `count` elements.
            let e: [u32; 8] = unsafe { words(at.add(i * 32)) };
            let name = (u64::from(e[0]) | u64::from(e[1]) << 32) as *const std::ffi::c_char;
            if name.is_null() {
                return None;
            }
            // SAFETY: the title passes a NUL-terminated semantic name.
            let semantic = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned();
            Some(InputElement { semantic, index: e[2], format: e[3], slot: e[4], offset: e[5], per_instance: e[6] == 1 })
        })
        .collect()
}

impl Default for GraphicsState {
    /// The description's defaults (`CD3DX12_*_DESC(D3D12_DEFAULT)`).
    fn default() -> Self {
        let mut blend = [0; 82];
        for rt in 0..8 {
            // One, zero, add for both; all channels.
            blend[2 + rt * 10..2 + rt * 10 + 10].copy_from_slice(&[0, 0, 2, 1, 1, 2, 1, 1, 4, 0xF]);
        }
        GraphicsState {
            blend,
            sample_mask: u32::MAX,
            // Solid, back, clockwise, no bias, depth clip.
            raster: [3, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            // Depth on, all, less; stencil off, masks 0xff, keep/always.
            depth: [1, 1, 2, 0, 0xFFFF, 1, 1, 1, 8, 1, 1, 1, 8, 0],
            topology: 3,
            targets: Vec::new(),
            depth_format: 0,
            samples: 1,
            inputs: Vec::new(),
        }
    }
}

/// The fixed-function state of the title's graphics `pipeline`, if it is one.
pub(crate) fn graphics_state(pipeline: usize) -> Option<Arc<GraphicsState>> {
    if pipeline == 0 {
        return None;
    }
    self::pipeline(pipeline as This).state.clone()
}

/// `n` words at `at`.
///
/// # Safety
/// `at` must be readable for `n` words.
unsafe fn words<const N: usize>(at: *const u8) -> [u32; N] {
    let mut out = [0u32; N];
    for (i, w) in out.iter_mut().enumerate() {
        // SAFETY: as the caller promises.
        *w = unsafe { at.add(i * 4).cast::<u32>().read_unaligned() };
    }
    out
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// `VICTORY_NOTE_PIPELINES=<hash,...>`: logs the render targets a draw with one
/// of these shaders writes, once per pipeline — for working out which pass
/// produces what (the Series S paths, for one).
pub(crate) static NOTED_TARGET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Logs a copy or a resolve that touches the noted target: the composite of a
/// pass's target into the picture is one of them, or there is none.
pub(crate) fn note_copy(what: &str, dst: usize, src: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var_os("VICTORY_NOTE_COPIES").is_some_and(|v| v != "0"));
    if all {
        // Every copy, on whichever queue: what a frame does to move a picture
        // from one target to the one that is presented.
        tracing::info!(
            what,
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            "a copy"
        );
        return;
    }
    let noted = NOTED_TARGET.load(Relaxed);
    if noted != 0 && (dst == noted || src == noted) {
        tracing::warn!(
            what,
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            "a copy of a noted target"
        );
    }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
    crate::vk_title::bound(this as usize, &p.shaders);
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    state: Option<GraphicsState>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        shaders,
        state: state.map(Arc::new),
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    // The rest of `D3D12_GRAPHICS_PIPELINE_STATE_DESC`, after the stream
    // output description (0x58): blend 0x78, sample mask 0x1c0, rasterizer
    // 0x1c4, depth-stencil 0x1f0, topology type 0x23c, target count 0x240,
    // formats 0x244, depth format 0x264, samples 0x268.
    let at = (desc as *const GraphicsHead).cast::<u8>();
    // SAFETY: the title passes a whole description.
    let state = unsafe {
        let count = at.add(0x240).cast::<u32>().read_unaligned().min(8) as usize;
        let formats: [u32; 8] = words(at.add(0x244));
        let mut depth = [0u32; 14];
        depth[..13].copy_from_slice(&words::<13>(at.add(0x1f0)));
        GraphicsState {
            blend: words(at.add(0x78)),
            sample_mask: words::<1>(at.add(0x1c0))[0],
            raster: words(at.add(0x1c4)),
            depth,
            topology: words::<1>(at.add(0x23c))[0],
            targets: formats[..count].to_vec(),
            depth_format: words::<1>(at.add(0x264))[0],
            samples: words::<1>(at.add(0x268))[0].max(1),
            // `D3D12_INPUT_LAYOUT_DESC` at 0x228: elements, count.
            inputs: {
                let w: [u32; 3] = words(at.add(0x228));
                input_layout((u64::from(w[0]) | u64::from(w[1]) << 32) as *const u8, w[2])
            },
        }
    };
    hand_out(
        shaders,
        Some(state),
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut state = GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        if at + size > desc.size {
            break;
        }
        // The state subobjects, their data after the type (at +4).
        let data = unsafe { desc.stream.add(at + 4) };
        // SAFETY: inside the subobject, which is `size` bytes.
        unsafe {
            match kind {
                8 => state.blend = words(data),
                9 => state.sample_mask = words::<1>(data)[0],
                10 => state.raster = words(data),
                11 => state.depth[..13].copy_from_slice(&words::<13>(data)),
                21 => state.depth = words(data),
                14 => state.topology = words::<1>(data)[0],
                15 => {
                    let w: [u32; 9] = words(data);
                    state.targets = w[..w[8].min(8) as usize].to_vec();
                }
                16 => state.depth_format = words::<1>(data)[0],
                17 => state.samples = words::<1>(data)[0].max(1),
                12 => {
                    // The layout description is 8-aligned: at +8.
                    let w: [u32; 3] = words(desc.stream.add(at + 8));
                    state.inputs = input_layout((u64::from(w[0]) | u64::from(w[1]) << 32) as *const u8, w[2]);
                }
                _ => {}
            }
        }
        at += size;
    }
    let compute = shaders.iter().any(|s| s.stage == "compute");
    hand_out(
        shaders,
        (!compute).then_some(state),
        iid,
        out,
    )
}


extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        // The whole description: the head, then the state the host reads.
        #[repr(C)]
        struct Whole {
            head: GraphicsHead,
            rest: [u8; 0x220],
        }
        let head = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut rest = [0u8; 0x220];
        // Two targets (0x240 - 0x58 into the rest), the first of format 28.
        rest[0x240 - 0x58] = 2;
        rest[0x244 - 0x58] = 28;
        let whole = Whole { head, rest };
        let desc = &whole.head;
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), desc, &PIPELINE_IIDS[0], &mut q);
        assert_eq!(graphics_state(q as usize).map(|s| s.targets.clone()), Some(vec![28, 0]));
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        let state = graphics_state(p as usize).expect("graphics");
        assert_eq!((state.topology, state.targets.as_slice()), (3, &[28][..]));
    }
}
