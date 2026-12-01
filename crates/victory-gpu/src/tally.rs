//! `VICTORY_SHARED_TALLY=1` (diagnostics, off): live bytes of buffers in the
//! PC's memory the card shares (upload and shared buffers), by the line of
//! code that asked for them, for the memory heartbeat. Each buffer carries a
//! COM object of ours as private data; the buffer's last release releases it
//! and takes its bytes off its line.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHARED_TALLY").is_some_and(|v| v == "1"))
}

static LIVE: Mutex<Option<HashMap<&'static std::panic::Location<'static>, (u64, u64)>>> = Mutex::new(None);

fn add(at: &'static std::panic::Location<'static>, bytes: u64, sign: i64) {
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let e = live.get_or_insert_with(HashMap::new).entry(at).or_insert((0, 0));
    if sign > 0 {
        (e.0, e.1) = (e.0 + bytes, e.1 + 1);
    } else {
        (e.0, e.1) = (e.0.saturating_sub(bytes), e.1.saturating_sub(1));
    }
}

static FRESH: Mutex<Option<HashMap<&'static std::panic::Location<'static>, (u64, u64)>>> = Mutex::new(None);

/// Buffers made since the last call, by line, the most bytes first: what
/// allocation hitches come from.
pub(crate) fn top_fresh(n: usize) -> String {
    let taken = FRESH.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut v: Vec<_> = taken.into_iter().flatten().map(|(at, (b, c))| (b, c, at)).collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.0));
    v.iter()
        .take(n)
        .map(|(b, c, at)| format!("{}:{} {} MiB ({c})", at.file().rsplit(['/', '\\']).next().unwrap_or(""), at.line(), b >> 20))
        .collect::<Vec<_>>()
        .join(", ")
}

static USED: Mutex<Option<HashMap<&'static std::panic::Location<'static>, (u64, u64)>>> = Mutex::new(None);

/// `bytes` of list scratch asked for at `at`.
pub(crate) fn used(at: &'static std::panic::Location<'static>, bytes: u64) {
    let mut u = USED.lock().unwrap_or_else(|e| e.into_inner());
    let e = u.get_or_insert_with(HashMap::new).entry(at).or_insert((0, 0));
    (e.0, e.1) = (e.0 + bytes, e.1 + 1);
}

/// List scratch asked for since the last call, by line, the most first.
pub(crate) fn top_used(n: usize) -> String {
    let taken = USED.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut v: Vec<_> = taken.into_iter().flatten().map(|(at, (b, c))| (b, c, at)).collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.0));
    v.iter()
        .take(n)
        .map(|(b, c, at)| format!("{}:{} {} MiB ({c})", at.file().rsplit(['/', '\\']).next().unwrap_or(""), at.line(), b >> 20))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The lines holding the most, as text: `file:line MiB (count)`.
pub(crate) fn top(n: usize) -> String {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<_> = live.iter().flatten().map(|(at, &(b, c))| (b, c, *at)).collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.0));
    v.iter()
        .take(n)
        .map(|(b, c, at)| format!("{}:{} {} MiB ({c})", at.file().rsplit(['/', '\\']).next().unwrap_or(""), at.line(), b >> 20))
        .collect::<Vec<_>>()
        .join(", ")
}

#[repr(C)]
struct Tag {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    at: &'static std::panic::Location<'static>,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static METHODS: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference is.
    unsafe { (*this.cast::<Tag>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box.
    unsafe {
        let left = (*this.cast::<Tag>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Tag>());
            add(gone.at, gone.bytes, -1);
        }
        left
    }
}

/// Counts `buffer` (`bytes`) under `at` until its last release.
pub(crate) fn made(buffer: &ID3D12Resource, bytes: u64, at: &'static std::panic::Location<'static>) {
    const KEY: GUID = GUID::from_u128(0x2b7d_51c4_8e0a_4f3b_9c61_0d5e_a4f7_13c9);
    let tag = Box::into_raw(Box::new(Tag { methods: &METHODS.0, references: AtomicU32::new(1), at, bytes }));
    add(at, bytes, 1);
    {
        let mut f = FRESH.lock().unwrap_or_else(|e| e.into_inner());
        let e = f.get_or_insert_with(HashMap::new).entry(at).or_insert((0, 0));
        (e.0, e.1) = (e.0 + bytes, e.1 + 1);
    }
    // SAFETY: a COM object of ours with one reference, dropped at the end;
    // the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(tag.cast());
        let _ = buffer.SetPrivateDataInterface(&KEY, &object);
    }
}
