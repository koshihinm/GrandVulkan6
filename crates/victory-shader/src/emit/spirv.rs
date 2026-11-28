//! DXIL to SPIR-V, for the native Vulkan backend.
//!
//! The translator's output ([`super::HostShader::dxil`]) is a DXIL container
//! as D3D12 expects it. For Vulkan it goes through `dxil-spirv`, the
//! converter vkd3d-proton uses (<https://github.com/HansKristian-Work/dxil-spirv>),
//! loaded at run time from its C API shared library, so building this crate
//! needs neither the library nor a C++ toolchain.
//!
//! The library is found at `VICTORY_DXIL_SPIRV` if set, else as
//! `dxil-spirv-c-shared.dll` wherever `LoadLibrary` finds it. Without it,
//! [`Api::load`] returns [`SpirvError::Unavailable`] and the D3D12 path
//! is unaffected.
//!
//! shortcuts, for the first working shader (not yet for a playable title):
//!
//! * No resource remapping. `dxil-spirv` then binds by its default
//!   mapping (descriptor set from the register space, binding from the
//!   register). The planned layout in `victory-gpu`'s `vk_root` has to
//!   match that, or the remapper callbacks (`set_srv_remapper` and
//!   friends) have to be added here once their exact signatures are read
//!   from the library's header: only the entry points used below were.
//! * No options (`dxil_spv_converter_add_option`): no bindless, no
//!   fp16 or fp64 capability choices.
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
    #[error("dxil-spirv could not convert the shader (result {0})")]
    Convert(i32),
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

type ParseBlob = unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> i32;
type FreeHandle = unsafe extern "C" fn(*mut c_void);
type CreateConverter = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type SetEntry = unsafe extern "C" fn(*mut c_void, *const c_char);
type Run = unsafe extern "C" fn(*mut c_void) -> i32;
type GetSpirv = unsafe extern "C" fn(*mut c_void, *mut CompiledSpirv) -> i32;
#[cfg_attr(not(windows), allow(dead_code))]
type GetVersion = unsafe extern "C" fn(*mut u32, *mut u32, *mut u32);
type EndThread = unsafe extern "C" fn();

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
}

impl Api {
    /// Loads the library and checks its API version.
    #[cfg(windows)]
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
        })
    }

    #[cfg(not(windows))]
    pub fn load() -> Result<Api, SpirvError> {
        Err(SpirvError::Unavailable(
            "loading dxil-spirv is only written for Windows".into(),
        ))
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
/// `None` leaves the library's choice.
pub fn convert(api: &Api, dxil: &[u8], entry: Option<&str>) -> Result<Vec<u32>, SpirvError> {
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
    unsafe {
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
        let r = (api.run)(h.converter);
        if r != 0 {
            return Err(SpirvError::Convert(r));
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

    static LIVE: AtomicU32 = AtomicU32::new(0);
    static ENTRY_SEEN: AtomicU32 = AtomicU32::new(0);
    static FAIL_AT: AtomicU32 = AtomicU32::new(0);
    static BAD_MAGIC: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn parse(_: *const c_void, _: usize, out: *mut *mut c_void) -> i32 {
        if FAIL_AT.load(SeqCst) == 1 {
            return -2;
        }
        LIVE.fetch_add(1, SeqCst);
        unsafe { *out = 1 as *mut c_void };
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
        }
    }

    // One test, because the mock's switches are process-wide.
    #[test]
    fn convert_drives_the_library_and_frees_what_it_made() {
        let api = mock();
        FAIL_AT.store(0, SeqCst);
        BAD_MAGIC.store(0, SeqCst);
        LIVE.store(0, SeqCst);

        let out = convert(&api, b"DXBC", Some("main")).unwrap();
        assert_eq!(out, MODULE);
        assert_eq!(ENTRY_SEEN.load(SeqCst), 4);
        assert_eq!(LIVE.load(SeqCst), 0, "blob and converter freed");

        for (stage, want) in [
            (1, SpirvError::Parse(-2)),
            (2, SpirvError::Create(-2)),
            (3, SpirvError::Convert(-2)),
            (4, SpirvError::NoOutput(-2)),
        ] {
            FAIL_AT.store(stage, SeqCst);
            assert_eq!(convert(&api, b"DXBC", None).unwrap_err(), want);
            assert_eq!(LIVE.load(SeqCst), 0, "nothing leaks on failure {stage}");
        }

        FAIL_AT.store(0, SeqCst);
        BAD_MAGIC.store(1, SeqCst);
        assert_eq!(
            convert(&api, b"DXBC", None).unwrap_err(),
            SpirvError::BadOutput("wrong magic number")
        );
        assert_eq!(LIVE.load(SeqCst), 0);

        assert_eq!(
            convert(&api, b"DXBC", Some("a\0b")).unwrap_err(),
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
}
