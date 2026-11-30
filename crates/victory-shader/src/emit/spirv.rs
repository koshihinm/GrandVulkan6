//! DXIL to SPIR-V, for the native Vulkan backend.
//!
//! The translator's output ([`super::HostShader::dxil`]) is a DXIL container
//! as D3D12 expects it. For Vulkan it goes through `dxil-spirv`, the
//! converter vkd3d-proton uses (<https://github.com/HansKristian-Work/dxil-spirv>),
//! loaded at run time from its C API shared library, so building this crate
//! needs neither the library nor a C++ toolchain.
//!
//! The library is found at `VICTORY_DXIL_SPIRV` if set, else as
//! `dxil-spirv-c-shared.dll` wherever `LoadLibrary` finds it
//! (`libdxil-spirv-c-shared.so` on Linux, for tests). Without it,
//! [`Api::load`] returns [`SpirvError::Unavailable`] and nothing is converted.
//!
//! shortcuts, for the first working shader (not yet for a playable title):
//!
//! * Resource bindings go through a [`BindingMap`]: the caller says, for each
//!   `(class, register space, register)` the DXIL names, the Vulkan
//!   descriptor (set, binding) or push-constant offset it lives at. A
//!   binding the map lacks is refused, which fails the conversion. Only
//!   plain bindings: no bindless heaps (SM 6.6 dynamic resources and
//!   descriptor tables), no buffer-device-address root descriptors, no UAV
//!   counters, no offset bindings for typed buffers.
//! * No options (`dxil_spv_converter_add_option`): no fp16 or fp64
//!   capability choices.
//! * Vertex-input and stage-IO remappers are not set.
//!
//! The C declarations below follow `dxil_spirv_c.h`, API version 2.x.

use std::ffi::{CString, c_char, c_void};

/// The only API major version these declarations are written against.
pub const API_MAJOR: u32 = 2;

/// SPIR-V's magic number, the first word of every module.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SpirvError {
    /// The converter library could not be loaded or lacks an entry point.
    #[error("dxil-spirv unavailable: {0}")]
    Unavailable(String),
    #[error("dxil-spirv API version {0} is not the {API_MAJOR} these bindings follow")]
    Version(u32),
    #[error("dxil-spirv could not parse the DXIL (result {0})")]
    Parse(i32),
    #[error("dxil-spirv could not create a converter (result {0})")]
    Create(i32),
    #[error("dxil-spirv could not convert the shader (result {0}): {1}")]
    Convert(i32, String),
    #[error("dxil-spirv gave no SPIR-V (result {0})")]
    NoOutput(i32),
    #[error("dxil-spirv output is not a SPIR-V module: {0}")]
    BadOutput(&'static str),
    #[error("entry point name has a NUL byte")]
    EntryName,
}

#[repr(C)]
struct CompiledSpirv {
    data: *const c_void,
    size: usize,
}

/// What kind of binding a [`BindingMap`] entry is (`dxil_spv_resource_class`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

/// Where one D3D binding lives in Vulkan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// Descriptor `binding` of descriptor set `set`.
    Descriptor { set: u32, binding: u32 },
    /// Root constants: push constants from word `offset_in_words`. Only
    /// meaningful for [`Class::Cbv`].
    Push { offset_in_words: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub class: Class,
    pub space: u32,
    pub register: u32,
    pub target: Target,
}

/// The bindings a converted shader may use and where they go.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindingMap {
    pub entries: Vec<Entry>,
    /// Where reads and writes through the descriptor heaps go (SM 6.6
    /// `ResourceDescriptorHeap[i]` / `SamplerDescriptorHeap[i]`, which the
    /// converter reports as space and register `u32::MAX`); `None` refuses
    /// them.
    pub heap: Option<Heap>,
    /// Words of root constants the push-constant block holds (what
    /// [`Target::Push`] entries are offsets into).
    pub root_constant_words: u32,
    /// The immediate samplers `s0..s<count>` (space 0) as bindings 0 to
    /// count-1 of this set: `(set, count)`.
    pub static_samplers: Option<(u32, u32)>,
    /// Record the outputs ([`recorded_outputs`]) of the stage before the
    /// pixel stage.
    pub record_outputs: bool,
    /// Record the inputs ([`recorded_inputs`]): the vertex stage's, for its
    /// input layout.
    pub record_inputs: bool,
    /// The previous stage's outputs: the inputs of the same semantic and
    /// index take their locations (the stages' signatures pack registers
    /// apart).
    pub link_inputs: Option<Vec<IoLink>>,
    /// The binding of `s0` in that set (the stages of a graphics pipeline
    /// share the set, each its own run of bindings).
    pub static_sampler_base: u32,
}

/// The descriptor sets the heaps are: the view heap as one array per
/// descriptor type ([`HeapSlot`], the binding numbers of `resources`), the
/// sampler heap as one array of samplers (binding 0 of `samplers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heap {
    pub resources: u32,
    pub samplers: u32,
}

/// The bindings of the view heap's set, one array per Vulkan descriptor type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapSlot {
    SampledImage = 0,
    StorageImage = 1,
    StorageBuffer = 2,
    UniformTexelBuffer = 3,
    StorageTexelBuffer = 4,
    UniformBuffer = 5,
}

impl HeapSlot {
    pub const ALL: [HeapSlot; 6] = [
        HeapSlot::SampledImage,
        HeapSlot::StorageImage,
        HeapSlot::StorageBuffer,
        HeapSlot::UniformTexelBuffer,
        HeapSlot::StorageTexelBuffer,
        HeapSlot::UniformBuffer,
    ];

    /// The slot a heap access of `class` and converter resource kind
    /// (`dxil_spv_resource_kind`) goes to; `None` for kinds not supported
    /// (acceleration structures, sampler feedback).
    pub fn of(class: Class, kind: u32) -> Option<HeapSlot> {
        Some(match (class, kind) {
            (Class::Cbv, _) => HeapSlot::UniformBuffer,
            (Class::Srv | Class::Uav, KIND_RAW_BUFFER | KIND_STRUCTURED_BUFFER) => HeapSlot::StorageBuffer,
            (Class::Srv, KIND_TYPED_BUFFER) => HeapSlot::UniformTexelBuffer,
            (Class::Uav, KIND_TYPED_BUFFER) => HeapSlot::StorageTexelBuffer,
            (Class::Srv, 1..=9) => HeapSlot::SampledImage,
            (Class::Uav, 1..=9) => HeapSlot::StorageImage,
            _ => return None,
        })
    }
}

impl BindingMap {
    pub fn find(&self, class: Class, space: u32, register: u32) -> Option<Target> {
        self.entries
            .iter()
            .find(|e| e.class == class && e.space == space && e.register == register)
            .map(|e| e.target)
    }
}

// The C structs of `dxil_spirv_c.h`. Enums are `int`, `dxil_spv_bool` is
// `unsigned char`. The sizes are checked below.

#[repr(C)]
#[derive(Clone, Copy)]
struct D3dBinding {
    stage: u32,
    kind: u32,
    resource_index: u32,
    register_space: u32,
    register_index: u32,
    range_size: u32,
    alignment: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UavD3dBinding {
    d3d: D3dBinding,
    has_counter: u8,
}

/// `dxil_spv_vulkan_binding`; the C union (`root_constant_index` /
/// `input_attachment_index`) and the `bindless` struct are written out
/// field by field, with the padding C puts after `use_heap`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanBinding {
    set: u32,
    binding: u32,
    root_constant_index: u32,
    heap_root_offset: u32,
    use_heap: u8,
    _pad: [u8; 3],
    descriptor_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SrvVulkanBinding {
    buffer: VulkanBinding,
    offset: VulkanBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UavVulkanBinding {
    buffer: VulkanBinding,
    counter: VulkanBinding,
    offset: VulkanBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushMapping {
    offset_in_words: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union CbvTarget {
    uniform: VulkanBinding,
    push: PushMapping,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CbvVulkanBinding {
    target: CbvTarget,
    push_constant: u8,
}

const _: () = {
    assert!(size_of::<D3dBinding>() == 28);
    assert!(size_of::<UavD3dBinding>() == 32);
    assert!(size_of::<VulkanBinding>() == 24);
    assert!(size_of::<SrvVulkanBinding>() == 48);
    assert!(size_of::<UavVulkanBinding>() == 72);
    assert!(size_of::<CbvVulkanBinding>() == 28);
};

/// `dxil_spv_resource_kind` values that pick a descriptor type.
const KIND_TYPED_BUFFER: u32 = 10;
const KIND_RAW_BUFFER: u32 = 11;
const KIND_STRUCTURED_BUFFER: u32 = 12;

/// `dxil_spv_vulkan_descriptor_type` values.
const DESC_IDENTITY: u32 = 0;
const DESC_SSBO: u32 = 1;
const DESC_TEXEL_BUFFER: u32 = 2;
const DESC_UBO: u32 = 4;

fn descriptor_type_for(kind: u32) -> u32 {
    match kind {
        KIND_RAW_BUFFER | KIND_STRUCTURED_BUFFER => DESC_SSBO,
        KIND_TYPED_BUFFER => DESC_TEXEL_BUFFER,
        _ => DESC_IDENTITY,
    }
}

/// A heap access of `class` and `d3d.kind` placed in `map`'s heap sets, or
/// `None` if this is not a heap access or there is no place for it.
fn heap_binding(map: &BindingMap, class: Class, d3d: &D3dBinding) -> Option<VulkanBinding> {
    if d3d.register_space != u32::MAX {
        return None;
    }
    let heap = map.heap?;
    let (set, binding, descriptor_type) = match class {
        Class::Sampler => (heap.samplers, 0, DESC_IDENTITY),
        _ => {
            let slot = HeapSlot::of(class, d3d.kind)?;
            let descriptor_type = match slot {
                HeapSlot::StorageBuffer => DESC_SSBO,
                HeapSlot::UniformTexelBuffer | HeapSlot::StorageTexelBuffer => DESC_TEXEL_BUFFER,
                HeapSlot::UniformBuffer => DESC_UBO,
                HeapSlot::SampledImage | HeapSlot::StorageImage => DESC_IDENTITY,
            };
            (heap.resources, slot as u32, descriptor_type)
        }
    };
    let mut b = vulkan_binding(set, binding, descriptor_type);
    b.use_heap = 1;
    Some(b)
}

fn vulkan_binding(set: u32, binding: u32, descriptor_type: u32) -> VulkanBinding {
    VulkanBinding {
        set,
        binding,
        root_constant_index: 0,
        heap_root_offset: 0,
        use_heap: 0,
        _pad: [0; 3],
        descriptor_type,
    }
}

std::thread_local! {
    /// What the conversion running on this thread refused or logged, for
    /// its error ([`why`]).
    static NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn note(what: String) {
    NOTES.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() < 8 && !n.contains(&what) {
            n.push(what);
        }
    });
}

/// A binding a remapper had no place for, as a note.
fn refused(class: &str, letter: char, d3d: &D3dBinding) {
    let range = match d3d.range_size {
        u32::MAX => "unbounded".to_owned(),
        1 => String::new(),
        n => format!(" x{n}"),
    };
    note(format!(
        "no binding for {class} {letter}{} space {}{range} (kind {})",
        d3d.register_index, d3d.register_space, d3d.kind
    ));
}

/// Why a conversion failed: its result's name and what was noted.
fn why(result: i32) -> String {
    let name = match result {
        -1 => "out of memory",
        -2 => "generic error",
        -3 => "unsupported feature",
        -4 => "parser error",
        -5 => "failed validation",
        -6 => "invalid argument",
        -7 => "no data",
        _ => "unknown result",
    };
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() { name.to_owned() } else { format!("{name}; {}", notes.join("; ")) }
}

unsafe extern "C" fn log_note(_: *mut c_void, level: i32, message: *const c_char) {
    // Warnings and errors (debug is 0).
    if level >= 1 && !message.is_null() {
        // SAFETY: the library passes a NUL-terminated message.
        let text = unsafe { std::ffi::CStr::from_ptr(message) }.to_string_lossy();
        note(text.trim().to_owned());
    }
}

/// The map a callback's `userdata` points at.
///
/// SAFETY (all four callbacks): the library passes back the pointer
/// [`convert`] gave it, to a [`BindingMap`] that outlives the call, and
/// valid binding pointers.
unsafe fn map_of<'a>(user: *mut c_void) -> &'a BindingMap {
    unsafe { &*user.cast::<BindingMap>() }
}

unsafe extern "C" fn srv_remap(
    user: *mut c_void,
    d3d: *const D3dBinding,
    out: *mut SrvVulkanBinding,
) -> u8 {
    let (map, d3d) = unsafe { (map_of(user), &*d3d) };
    if let Some(b) = heap_binding(map, Class::Srv, d3d) {
        unsafe { (*out).buffer = b };
        return 1;
    }
    match map.find(Class::Srv, d3d.register_space, d3d.register_index) {
        Some(Target::Descriptor { set, binding }) => {
            unsafe {
                (*out).buffer = vulkan_binding(set, binding, descriptor_type_for(d3d.kind));
            }
            1
        }
        _ => {
            refused("SRV", 't', d3d);
            0
        }
    }
}

unsafe extern "C" fn sampler_remap(
    user: *mut c_void,
    d3d: *const D3dBinding,
    out: *mut VulkanBinding,
) -> u8 {
    let (map, d3d) = unsafe { (map_of(user), &*d3d) };
    if let Some(b) = heap_binding(map, Class::Sampler, d3d) {
        unsafe { *out = b };
        return 1;
    }
    if let Some((set, count)) = map.static_samplers
        && d3d.register_space == 0
        && d3d.register_index < count
    {
        unsafe { *out = vulkan_binding(set, map.static_sampler_base + d3d.register_index, DESC_IDENTITY) };
        return 1;
    }
    match map.find(Class::Sampler, d3d.register_space, d3d.register_index) {
        Some(Target::Descriptor { set, binding }) => {
            unsafe { *out = vulkan_binding(set, binding, DESC_IDENTITY) };
            1
        }
        _ => {
            refused("sampler", 's', d3d);
            0
        }
    }
}

unsafe extern "C" fn uav_remap(
    user: *mut c_void,
    d3d: *const UavD3dBinding,
    out: *mut UavVulkanBinding,
) -> u8 {
    let (map, d3d) = unsafe { (map_of(user), &*d3d) };
    if d3d.has_counter != 0 {
        refused("UAV with a counter", 'u', &d3d.d3d);
        return 0;
    }
    let d3d = &d3d.d3d;
    if let Some(b) = heap_binding(map, Class::Uav, d3d) {
        unsafe { (*out).buffer = b };
        return 1;
    }
    match map.find(Class::Uav, d3d.register_space, d3d.register_index) {
        Some(Target::Descriptor { set, binding }) => {
            unsafe {
                (*out).buffer = vulkan_binding(set, binding, descriptor_type_for(d3d.kind));
            }
            1
        }
        _ => {
            refused("UAV", 'u', d3d);
            0
        }
    }
}

unsafe extern "C" fn cbv_remap(
    user: *mut c_void,
    d3d: *const D3dBinding,
    out: *mut CbvVulkanBinding,
) -> u8 {
    let (map, d3d) = unsafe { (map_of(user), &*d3d) };
    if let Some(b) = heap_binding(map, Class::Cbv, d3d) {
        unsafe {
            (*out).push_constant = 0;
            (*out).target.uniform = b;
        }
        return 1;
    }
    match map.find(Class::Cbv, d3d.register_space, d3d.register_index) {
        Some(Target::Descriptor { set, binding }) => {
            unsafe {
                (*out).push_constant = 0;
                (*out).target.uniform = vulkan_binding(set, binding, DESC_UBO);
            }
            1
        }
        Some(Target::Push { offset_in_words }) => {
            unsafe {
                (*out).push_constant = 1;
                (*out).target.push = PushMapping { offset_in_words };
            }
            1
        }
        None => {
            refused("CBV", 'b', d3d);
            0
        }
    }
}

type SrvRemapCb = unsafe extern "C" fn(*mut c_void, *const D3dBinding, *mut SrvVulkanBinding) -> u8;
type SamplerRemapCb =
    unsafe extern "C" fn(*mut c_void, *const D3dBinding, *mut VulkanBinding) -> u8;
type UavRemapCb =
    unsafe extern "C" fn(*mut c_void, *const UavD3dBinding, *mut UavVulkanBinding) -> u8;
type CbvRemapCb = unsafe extern "C" fn(*mut c_void, *const D3dBinding, *mut CbvVulkanBinding) -> u8;
type SetSrvRemapper = unsafe extern "C" fn(*mut c_void, SrvRemapCb, *mut c_void);
type SetSamplerRemapper = unsafe extern "C" fn(*mut c_void, SamplerRemapCb, *mut c_void);
type SetUavRemapper = unsafe extern "C" fn(*mut c_void, UavRemapCb, *mut c_void);
type SetCbvRemapper = unsafe extern "C" fn(*mut c_void, CbvRemapCb, *mut c_void);

type ParseBlob = unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> i32;
type FreeHandle = unsafe extern "C" fn(*mut c_void);
type CreateConverter = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type SetEntry = unsafe extern "C" fn(*mut c_void, *const c_char);
type Run = unsafe extern "C" fn(*mut c_void) -> i32;
type GetSpirv = unsafe extern "C" fn(*mut c_void, *mut CompiledSpirv) -> i32;
type GetVersion = unsafe extern "C" fn(*mut u32, *mut u32, *mut u32);
type EndThread = unsafe extern "C" fn();
type LogCb = unsafe extern "C" fn(*mut c_void, i32, *const c_char);
type SetLog = unsafe extern "C" fn(Option<LogCb>, *mut c_void);
type SetWords = unsafe extern "C" fn(*mut c_void, u32);
type IoRemapCb = unsafe extern "C" fn(*mut c_void, *const D3dStageIo, *mut VulkanStageIo) -> u8;
type SetIoRemapper = unsafe extern "C" fn(*mut c_void, IoRemapCb, *mut c_void);

/// `dxil_spv_d3d_shader_stage_io` (the C API fills the semantic and index).
#[repr(C)]
struct D3dStageIo {
    semantic: *const c_char,
    semantic_index: u32,
    start_row: u32,
    rows: u32,
}

/// `dxil_spv_vulkan_shader_stage_io`.
#[repr(C)]
struct VulkanStageIo {
    location: u32,
    component: u32,
    flags: u32,
}

/// One user varying of a stage interface: semantic, index, and where it
/// lives (location, component; flags 1: per primitive).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IoLink {
    pub semantic: String,
    pub index: u32,
    pub location: u32,
    pub component: u32,
    pub flags: u32,
}

std::thread_local! {
    /// The outputs the conversion running on this thread declared
    /// ([`BindingMap::record_outputs`]), and the inputs it found no output
    /// for so far.
    static OUTPUTS: std::cell::RefCell<(Vec<IoLink>, u32)> = const { std::cell::RefCell::new((Vec::new(), 0)) };
}

std::thread_local! {
    /// The inputs the conversion running on this thread declared
    /// ([`BindingMap::record_inputs`]).
    static INPUTS: std::cell::RefCell<Vec<IoLink>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The inputs the last conversion on this thread declared (vertex inputs:
/// what the input layout feeds), if it was asked to record them.
pub fn recorded_inputs() -> Vec<IoLink> {
    INPUTS.with(|i| i.borrow().clone())
}

unsafe extern "C" fn record_input(_: *mut c_void, d3d: *const D3dStageIo, vk: *mut VulkanStageIo) -> u8 {
    // SAFETY: the converter passes both, the semantic a C string.
    let (d3d, vk) = unsafe { (&*d3d, &*vk) };
    let semantic = if d3d.semantic.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(d3d.semantic) }.to_string_lossy().into_owned() };
    INPUTS.with(|i| {
        i.borrow_mut().push(IoLink { semantic, index: d3d.semantic_index, location: vk.location, component: vk.component, flags: vk.flags })
    });
    1
}

/// The outputs the last conversion on this thread declared, if it was asked
/// to record them.
pub fn recorded_outputs() -> Vec<IoLink> {
    OUTPUTS.with(|o| o.borrow().0.clone())
}

unsafe extern "C" fn record_output(_: *mut c_void, d3d: *const D3dStageIo, vk: *mut VulkanStageIo) -> u8 {
    // SAFETY: the converter passes both, the semantic a C string.
    let (d3d, vk) = unsafe { (&*d3d, &*vk) };
    let semantic = if d3d.semantic.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(d3d.semantic) }.to_string_lossy().into_owned() };
    OUTPUTS.with(|o| {
        o.borrow_mut().0.push(IoLink { semantic, index: d3d.semantic_index, location: vk.location, component: vk.component, flags: vk.flags })
    });
    1
}

unsafe extern "C" fn link_input(user: *mut c_void, d3d: *const D3dStageIo, vk: *mut VulkanStageIo) -> u8 {
    // SAFETY: as above; `user` is the map `convert` was given.
    let (map, d3d, vk) = unsafe { (map_of(user), &*d3d, &mut *vk) };
    let semantic = if d3d.semantic.is_null() { std::borrow::Cow::Borrowed("") } else { unsafe { std::ffi::CStr::from_ptr(d3d.semantic) }.to_string_lossy() };
    let Some(links) = &map.link_inputs else { return 1 };
    match links.iter().find(|l| l.index == d3d.semantic_index && l.semantic.eq_ignore_ascii_case(&semantic)) {
        Some(l) => {
            vk.location = l.location;
            vk.component = l.component;
            vk.flags = l.flags;
        }
        None => {
            // No output writes it: a location of its own past them all
            // (reads are undefined, as on D3D).
            let past = links.iter().map(|l| l.location + 1).max().unwrap_or(0);
            let k = OUTPUTS.with(|o| {
                let mut o = o.borrow_mut();
                o.1 += 1;
                o.1 - 1
            });
            note(format!("pixel input {semantic}{} has no output", d3d.semantic_index));
            vk.location = past + k;
            vk.component = 0;
            vk.flags = 0;
        }
    }
    1
}

/// The entry points of the library that [`convert`] uses.
#[derive(Clone, Copy)]
pub struct Api {
    parse_blob: ParseBlob,
    blob_free: FreeHandle,
    create_converter: CreateConverter,
    set_entry_point: SetEntry,
    run: Run,
    get_spirv: GetSpirv,
    converter_free: FreeHandle,
    end_thread: EndThread,
    set_srv_remapper: SetSrvRemapper,
    set_sampler_remapper: SetSamplerRemapper,
    set_uav_remapper: SetUavRemapper,
    set_cbv_remapper: SetCbvRemapper,
    set_log: SetLog,
    set_root_constant_words: SetWords,
    set_stage_input_remapper: Option<SetIoRemapper>,
    set_stage_output_remapper: Option<SetIoRemapper>,
}

impl Api {
    /// Loads the library and checks its API version.
    #[cfg(windows)]
    #[allow(clippy::missing_transmute_annotations)] // each field's own type
    pub fn load() -> Result<Api, SpirvError> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        let name = std::env::var_os("VICTORY_DXIL_SPIRV")
            .unwrap_or_else(|| "dxil-spirv-c-shared.dll".into());
        let wide: Vec<u16> = name.encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated string.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return Err(SpirvError::Unavailable(format!(
                "cannot load {}",
                name.to_string_lossy()
            )));
        }
        macro_rules! symbol {
            ($name:literal) => {{
                // SAFETY: `module` is loaded; the name is a C string.
                let found = unsafe { GetProcAddress(module, concat!($name, "\0").as_ptr()) };
                match found {
                    // SAFETY: the library's header declares this signature.
                    Some(f) => unsafe { std::mem::transmute(f) },
                    None => return Err(SpirvError::Unavailable(format!("no {}", $name))),
                }
            }};
        }
        let version: GetVersion = symbol!("dxil_spv_get_version");
        let (mut major, mut minor, mut patch) = (0, 0, 0);
        // SAFETY: three valid out-pointers.
        unsafe { version(&mut major, &mut minor, &mut patch) };
        if major != API_MAJOR {
            return Err(SpirvError::Version(major));
        }
        Ok(Api {
            parse_blob: symbol!("dxil_spv_parse_dxil_blob"),
            blob_free: symbol!("dxil_spv_parsed_blob_free"),
            create_converter: symbol!("dxil_spv_create_converter"),
            set_entry_point: symbol!("dxil_spv_converter_set_entry_point"),
            run: symbol!("dxil_spv_converter_run"),
            get_spirv: symbol!("dxil_spv_converter_get_compiled_spirv"),
            converter_free: symbol!("dxil_spv_converter_free"),
            end_thread: symbol!("dxil_spv_end_thread_allocator_context"),
            set_srv_remapper: symbol!("dxil_spv_converter_set_srv_remapper"),
            set_sampler_remapper: symbol!("dxil_spv_converter_set_sampler_remapper"),
            set_uav_remapper: symbol!("dxil_spv_converter_set_uav_remapper"),
            set_cbv_remapper: symbol!("dxil_spv_converter_set_cbv_remapper"),
            set_log: symbol!("dxil_spv_set_thread_log_callback"),
            set_root_constant_words: symbol!("dxil_spv_converter_set_root_constant_word_count"),
            set_stage_input_remapper: Some(symbol!("dxil_spv_converter_set_stage_input_remapper")),
            set_stage_output_remapper: Some(symbol!("dxil_spv_converter_set_stage_output_remapper")),
        })
    }

    /// Loads the library (`VICTORY_DXIL_SPIRV`, else
    /// `libdxil-spirv-c-shared.so` wherever the loader finds it) and checks
    /// its API version.
    #[cfg(unix)]
    #[allow(clippy::missing_transmute_annotations)] // each field's own type
    pub fn load() -> Result<Api, SpirvError> {
        use std::os::unix::ffi::OsStrExt;
        unsafe extern "C" {
            fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        const RTLD_NOW: i32 = 2;
        let name = std::env::var_os("VICTORY_DXIL_SPIRV")
            .unwrap_or_else(|| "libdxil-spirv-c-shared.so".into());
        let c_name = CString::new(name.as_bytes())
            .map_err(|_| SpirvError::Unavailable("the library's name has a NUL byte".into()))?;
        // SAFETY: a NUL-terminated name; the library stays loaded for the
        // process (it is never closed).
        let module = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW) };
        if module.is_null() {
            return Err(SpirvError::Unavailable(format!(
                "cannot load {}",
                name.to_string_lossy()
            )));
        }
        macro_rules! symbol {
            ($name:literal) => {{
                // SAFETY: `module` is loaded; the name is a C string.
                let found = unsafe { dlsym(module, concat!($name, "\0").as_ptr().cast()) };
                if found.is_null() {
                    return Err(SpirvError::Unavailable(format!("no {}", $name)));
                }
                // SAFETY: the library's header declares this signature.
                unsafe { std::mem::transmute::<*mut c_void, _>(found) }
            }};
        }
        let version: GetVersion = symbol!("dxil_spv_get_version");
        let (mut major, mut minor, mut patch) = (0, 0, 0);
        // SAFETY: three valid out-pointers.
        unsafe { version(&mut major, &mut minor, &mut patch) };
        if major != API_MAJOR {
            return Err(SpirvError::Version(major));
        }
        Ok(Api {
            parse_blob: symbol!("dxil_spv_parse_dxil_blob"),
            blob_free: symbol!("dxil_spv_parsed_blob_free"),
            create_converter: symbol!("dxil_spv_create_converter"),
            set_entry_point: symbol!("dxil_spv_converter_set_entry_point"),
            run: symbol!("dxil_spv_converter_run"),
            get_spirv: symbol!("dxil_spv_converter_get_compiled_spirv"),
            converter_free: symbol!("dxil_spv_converter_free"),
            end_thread: symbol!("dxil_spv_end_thread_allocator_context"),
            set_srv_remapper: symbol!("dxil_spv_converter_set_srv_remapper"),
            set_sampler_remapper: symbol!("dxil_spv_converter_set_sampler_remapper"),
            set_uav_remapper: symbol!("dxil_spv_converter_set_uav_remapper"),
            set_cbv_remapper: symbol!("dxil_spv_converter_set_cbv_remapper"),
            set_log: symbol!("dxil_spv_set_thread_log_callback"),
            set_root_constant_words: symbol!("dxil_spv_converter_set_root_constant_word_count"),
            set_stage_input_remapper: Some(symbol!("dxil_spv_converter_set_stage_input_remapper")),
            set_stage_output_remapper: Some(symbol!("dxil_spv_converter_set_stage_output_remapper")),
        })
    }
}

/// Frees a parsed blob and a converter however [`convert`] leaves.
struct Handles<'a> {
    api: &'a Api,
    blob: *mut c_void,
    converter: *mut c_void,
}

impl Drop for Handles<'_> {
    fn drop(&mut self) {
        // SAFETY: each handle is null or one the library made and has not
        // freed; the converter goes first, as it may refer to the blob.
        unsafe {
            if !self.converter.is_null() {
                (self.api.converter_free)(self.converter);
            }
            if !self.blob.is_null() {
                (self.api.blob_free)(self.blob);
            }
            (self.api.end_thread)();
        }
    }
}

/// Converts a DXIL container to the words of a SPIR-V module.
///
/// `entry` names the entry point when the container has more than one;
/// `None` leaves the library's choice. `map` places the shader's resources
/// in Vulkan; without one the library's own default binding applies.
pub fn convert(
    api: &Api,
    dxil: &[u8],
    entry: Option<&str>,
    map: Option<&BindingMap>,
) -> Result<Vec<u32>, SpirvError> {
    let entry = entry
        .map(CString::new)
        .transpose()
        .map_err(|_| SpirvError::EntryName)?;
    let mut h = Handles {
        api,
        blob: std::ptr::null_mut(),
        converter: std::ptr::null_mut(),
    };
    // SAFETY: the pointers are valid for the calls; the library copies
    // what it keeps of `dxil` or is done with it before `convert` returns
    // (the blob is freed here).
    NOTES.with(|n| n.borrow_mut().clear());
    unsafe {
        (api.set_log)(Some(log_note), std::ptr::null_mut());
        let r = (api.parse_blob)(dxil.as_ptr().cast(), dxil.len(), &mut h.blob);
        if r != 0 || h.blob.is_null() {
            h.blob = std::ptr::null_mut();
            return Err(SpirvError::Parse(r));
        }
        let r = (api.create_converter)(h.blob, &mut h.converter);
        if r != 0 || h.converter.is_null() {
            h.converter = std::ptr::null_mut();
            return Err(SpirvError::Create(r));
        }
        if let Some(name) = &entry {
            (api.set_entry_point)(h.converter, name.as_ptr());
        }
        if let Some(map) = map {
            if map.root_constant_words > 0 {
                (api.set_root_constant_words)(h.converter, map.root_constant_words);
            }
            let user = std::ptr::from_ref(map).cast_mut().cast::<c_void>();
            (api.set_srv_remapper)(h.converter, srv_remap, user);
            (api.set_sampler_remapper)(h.converter, sampler_remap, user);
            (api.set_uav_remapper)(h.converter, uav_remap, user);
            (api.set_cbv_remapper)(h.converter, cbv_remap, user);
            OUTPUTS.with(|o| *o.borrow_mut() = (Vec::new(), 0));
            INPUTS.with(|i| i.borrow_mut().clear());
            if let (true, Some(set)) = (map.record_inputs, api.set_stage_input_remapper) {
                set(h.converter, record_input, user);
            }
            if let (true, Some(set)) = (map.record_outputs, api.set_stage_output_remapper) {
                set(h.converter, record_output, user);
            }
            if let (Some(_), Some(set)) = (&map.link_inputs, api.set_stage_input_remapper) {
                set(h.converter, link_input, user);
            }
        }
        let r = (api.run)(h.converter);
        if r != 0 {
            return Err(SpirvError::Convert(r, why(r)));
        }
        let mut out = CompiledSpirv {
            data: std::ptr::null(),
            size: 0,
        };
        let r = (api.get_spirv)(h.converter, &mut out);
        if r != 0 || out.data.is_null() {
            return Err(SpirvError::NoOutput(r));
        }
        // The module belongs to the converter: copy it out.
        let bytes = std::slice::from_raw_parts(out.data.cast::<u8>(), out.size);
        words(bytes)
    }
}

/// The words of a SPIR-V module from its bytes, checked for the size and
/// magic number every module has.
pub fn words(bytes: &[u8]) -> Result<Vec<u32>, SpirvError> {
    if bytes.len() < 20 {
        return Err(SpirvError::BadOutput("shorter than the 5-word header"));
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(SpirvError::BadOutput("size is not a multiple of 4"));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(SpirvError::BadOutput("wrong magic number"));
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    /// A module that is only a valid header.
    static MODULE: [u32; 5] = [SPIRV_MAGIC, 0x0001_0500, 0, 1, 0];

    /// The mock's switches and counters are process-wide: a test that drives
    /// [`mock`] holds this for its whole length, or two tests racing each
    /// other's `LIVE` and `FAIL_AT` fail at random.
    static MOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock_mock() -> std::sync::MutexGuard<'static, ()> {
        MOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    static LIVE: AtomicU32 = AtomicU32::new(0);
    static ENTRY_SEEN: AtomicU32 = AtomicU32::new(0);
    static FAIL_AT: AtomicU32 = AtomicU32::new(0);
    static BAD_MAGIC: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn parse(_: *const c_void, _: usize, out: *mut *mut c_void) -> i32 {
        if FAIL_AT.load(SeqCst) == 1 {
            return -2;
        }
        LIVE.fetch_add(1, SeqCst);
        unsafe { *out = std::ptr::dangling_mut::<c_void>() };
        0
    }
    unsafe extern "C" fn create(_: *mut c_void, out: *mut *mut c_void) -> i32 {
        if FAIL_AT.load(SeqCst) == 2 {
            return -2;
        }
        LIVE.fetch_add(1, SeqCst);
        unsafe { *out = 2 as *mut c_void };
        0
    }
    unsafe extern "C" fn free(_: *mut c_void) {
        LIVE.fetch_sub(1, SeqCst);
    }
    unsafe extern "C" fn set_entry(_: *mut c_void, name: *const c_char) {
        let name = unsafe { std::ffi::CStr::from_ptr(name) };
        ENTRY_SEEN.store(name.to_bytes().len() as u32, SeqCst);
    }
    unsafe extern "C" fn run(_: *mut c_void) -> i32 {
        if FAIL_AT.load(SeqCst) == 3 { -2 } else { 0 }
    }
    unsafe extern "C" fn get(_: *mut c_void, out: *mut CompiledSpirv) -> i32 {
        if FAIL_AT.load(SeqCst) == 4 {
            return -2;
        }
        let mut copy = MODULE;
        if BAD_MAGIC.load(SeqCst) == 1 {
            copy[0] = 0;
        }
        // Leaked on purpose: a real converter owns this.
        let leaked: &'static [u32] = Box::leak(Box::new(copy));
        unsafe {
            (*out).data = leaked.as_ptr().cast();
            (*out).size = leaked.len() * 4;
        }
        0
    }
    unsafe extern "C" fn end() {}
    unsafe extern "C" fn set_log(_: Option<LogCb>, _: *mut c_void) {}
    unsafe extern "C" fn set_words(_: *mut c_void, _: u32) {}

    static REMAPPERS_SET: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn set_srv(_: *mut c_void, _: SrvRemapCb, _: *mut c_void) {
        REMAPPERS_SET.fetch_add(1, SeqCst);
    }
    unsafe extern "C" fn set_sampler(_: *mut c_void, _: SamplerRemapCb, _: *mut c_void) {
        REMAPPERS_SET.fetch_add(1, SeqCst);
    }
    unsafe extern "C" fn set_uav(_: *mut c_void, _: UavRemapCb, _: *mut c_void) {
        REMAPPERS_SET.fetch_add(1, SeqCst);
    }
    unsafe extern "C" fn set_cbv(_: *mut c_void, _: CbvRemapCb, _: *mut c_void) {
        REMAPPERS_SET.fetch_add(1, SeqCst);
    }

    fn mock() -> Api {
        Api {
            parse_blob: parse,
            blob_free: free,
            create_converter: create,
            set_entry_point: set_entry,
            run,
            get_spirv: get,
            converter_free: free,
            end_thread: end,
            set_srv_remapper: set_srv,
            set_sampler_remapper: set_sampler,
            set_uav_remapper: set_uav,
            set_cbv_remapper: set_cbv,
            set_log,
            set_root_constant_words: set_words,
            set_stage_input_remapper: None,
            set_stage_output_remapper: None,
        }
    }

    #[test]
    fn convert_drives_the_library_and_frees_what_it_made() {
        let _mock = lock_mock();
        let api = mock();
        FAIL_AT.store(0, SeqCst);
        BAD_MAGIC.store(0, SeqCst);
        LIVE.store(0, SeqCst);

        let out = convert(&api, b"DXBC", Some("main"), None).unwrap();
        assert_eq!(out, MODULE);
        assert_eq!(ENTRY_SEEN.load(SeqCst), 4);
        assert_eq!(LIVE.load(SeqCst), 0, "blob and converter freed");

        for (stage, want) in [
            (1, SpirvError::Parse(-2)),
            (2, SpirvError::Create(-2)),
            (3, SpirvError::Convert(-2, "generic error".into())),
            (4, SpirvError::NoOutput(-2)),
        ] {
            FAIL_AT.store(stage, SeqCst);
            assert_eq!(convert(&api, b"DXBC", None, None).unwrap_err(), want);
            assert_eq!(LIVE.load(SeqCst), 0, "nothing leaks on failure {stage}");
        }

        FAIL_AT.store(0, SeqCst);
        BAD_MAGIC.store(1, SeqCst);
        assert_eq!(
            convert(&api, b"DXBC", None, None).unwrap_err(),
            SpirvError::BadOutput("wrong magic number")
        );
        assert_eq!(LIVE.load(SeqCst), 0);

        assert_eq!(
            convert(&api, b"DXBC", Some("a\0b"), None).unwrap_err(),
            SpirvError::EntryName
        );
    }

    #[test]
    fn words_checks_size_and_magic() {
        let ok: Vec<u8> = MODULE.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(words(&ok).unwrap(), MODULE);
        assert!(words(&ok[..19]).is_err());
        let mut odd = ok.clone();
        odd.push(0);
        assert_eq!(
            words(&odd).unwrap_err(),
            SpirvError::BadOutput("size is not a multiple of 4")
        );
    }
    fn d3d(space: u32, register: u32, kind: u32) -> D3dBinding {
        D3dBinding {
            stage: 6,
            kind,
            resource_index: 0,
            register_space: space,
            register_index: register,
            range_size: 1,
            alignment: 0,
        }
    }

    fn zeroed_vulkan() -> VulkanBinding {
        vulkan_binding(u32::MAX, u32::MAX, u32::MAX)
    }

    fn map() -> BindingMap {
        BindingMap {
            entries: vec![
                Entry {
                    class: Class::Cbv,
                    space: 0,
                    register: 0,
                    target: Target::Push { offset_in_words: 2 },
                },
                Entry {
                    class: Class::Cbv,
                    space: 1,
                    register: 3,
                    target: Target::Descriptor { set: 0, binding: 1 },
                },
                Entry {
                    class: Class::Srv,
                    space: 1,
                    register: 5,
                    target: Target::Descriptor { set: 0, binding: 2 },
                },
                Entry {
                    class: Class::Uav,
                    space: 1,
                    register: 6,
                    target: Target::Descriptor { set: 0, binding: 3 },
                },
            ],
            heap: None,
            root_constant_words: 0,
            static_samplers: None,
            static_sampler_base: 0,
            record_outputs: false,
            record_inputs: false,
            link_inputs: None,
        }
    }

    #[test]
    fn c_struct_layouts_match_the_header() {
        assert_eq!(std::mem::offset_of!(VulkanBinding, root_constant_index), 8);
        assert_eq!(std::mem::offset_of!(VulkanBinding, heap_root_offset), 12);
        assert_eq!(std::mem::offset_of!(VulkanBinding, use_heap), 16);
        assert_eq!(std::mem::offset_of!(VulkanBinding, descriptor_type), 20);
        assert_eq!(std::mem::offset_of!(UavD3dBinding, has_counter), 28);
        assert_eq!(std::mem::offset_of!(CbvVulkanBinding, push_constant), 24);
    }

    #[test]
    fn convert_with_a_map_installs_the_four_remappers() {
        let _mock = lock_mock();
        let api = mock();
        FAIL_AT.store(0, SeqCst);
        BAD_MAGIC.store(0, SeqCst);
        REMAPPERS_SET.store(0, SeqCst);
        convert(&api, b"DXBC", None, Some(&map())).unwrap();
        assert_eq!(REMAPPERS_SET.load(SeqCst), 4);
        REMAPPERS_SET.store(0, SeqCst);
        convert(&api, b"DXBC", None, None).unwrap();
        assert_eq!(REMAPPERS_SET.load(SeqCst), 0);
    }

    #[test]
    fn remappers_place_bindings_and_refuse_unknown_ones() {
        let map = map();
        let user = std::ptr::from_ref(&map).cast_mut().cast::<c_void>();

        // User data: b0 in space 0 is a push constant.
        let mut cbv = CbvVulkanBinding {
            target: CbvTarget {
                uniform: zeroed_vulkan(),
            },
            push_constant: 0,
        };
        assert_eq!(unsafe { cbv_remap(user, &d3d(0, 0, 13), &mut cbv) }, 1);
        assert_eq!(cbv.push_constant, 1);
        assert_eq!(unsafe { cbv.target.push.offset_in_words }, 2);

        // A root CBV is a uniform buffer.
        assert_eq!(unsafe { cbv_remap(user, &d3d(1, 3, 13), &mut cbv) }, 1);
        assert_eq!(cbv.push_constant, 0);
        let u = unsafe { cbv.target.uniform };
        assert_eq!((u.set, u.binding, u.descriptor_type), (0, 1, DESC_UBO));

        // A raw buffer SRV is a storage buffer; the offset binding is left.
        let mut srv = SrvVulkanBinding {
            buffer: zeroed_vulkan(),
            offset: zeroed_vulkan(),
        };
        assert_eq!(unsafe { srv_remap(user, &d3d(1, 5, 11), &mut srv) }, 1);
        assert_eq!(
            (
                srv.buffer.set,
                srv.buffer.binding,
                srv.buffer.descriptor_type
            ),
            (0, 2, DESC_SSBO)
        );
        assert_eq!(srv.offset.set, u32::MAX);

        // A typed buffer asks for a texel buffer.
        assert_eq!(unsafe { srv_remap(user, &d3d(1, 5, 10), &mut srv) }, 1);
        assert_eq!(srv.buffer.descriptor_type, DESC_TEXEL_BUFFER);

        // UAVs: placed, but one with a counter is refused.
        let mut uav = UavVulkanBinding {
            buffer: zeroed_vulkan(),
            counter: zeroed_vulkan(),
            offset: zeroed_vulkan(),
        };
        let mut b = UavD3dBinding {
            d3d: d3d(1, 6, 11),
            has_counter: 0,
        };
        assert_eq!(unsafe { uav_remap(user, &b, &mut uav) }, 1);
        assert_eq!((uav.buffer.set, uav.buffer.binding), (0, 3));
        b.has_counter = 1;
        assert_eq!(unsafe { uav_remap(user, &b, &mut uav) }, 0);

        // Anything the map lacks is refused, so the conversion fails
        // instead of binding the wrong thing.
        assert_eq!(unsafe { srv_remap(user, &d3d(1, 99, 11), &mut srv) }, 0);
        assert_eq!(unsafe { cbv_remap(user, &d3d(2, 3, 13), &mut cbv) }, 0);
        let mut sampler = zeroed_vulkan();
        assert_eq!(
            unsafe { sampler_remap(user, &d3d(0, 0, 14), &mut sampler) },
            0
        );
    }
}
