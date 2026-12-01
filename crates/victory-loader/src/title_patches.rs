//! Changes to the title's code at load, each at a known place of the 1.0.2.1 executable and made
//! only where the bytes there are the expected ones (another build is left alone and says so).
//!
//! The title's watchdogs: it ends itself on purpose (a store to address 0) when a frame takes more
//! than 30 seconds or a cross-queue wait does not end in time. On a host that builds pipelines and
//! uploads textures while the title waits, entering a new area can stall that long (a run here:
//! some 770 pipelines made in the seconds before, then `write 0x0` at +0x23cf683, called from
//! +0x2215c35). With these changes a stall that ends lets the game go on; a lost card is still
//! reported by the host. `VICTORY_TITLE_WATCHDOG=1` keeps the title's own. The places and the
//! changes are those of victory-linux-nvidia (`crates/victory-loader/src/resolution.rs`).

/// A place in the title's image: its offset and the bytes expected there.
pub struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// +0x23cf620, the handler the title installs around a wait: it logs the title's error tag
/// ("Unsignaled CrossQueueBarrier") and then stores to address 0. Without the store it logs and
/// returns, and the wait goes on.
pub const HANG_HANDLER: Site = Site {
    at: 0x23cf683,
    what: "the title's hang handler's store to address 0",
    bytes: &[0xc7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x21, 0xd4, 0x8b, 0x4d], // mov dword [0], 4D8BD421h
};

/// Eleven bytes of no-op (a 9-byte and a 2-byte `nop`) for [`HANG_HANDLER`].
pub const HANG_HANDLER_CODE: [u8; 11] = [0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90];

/// The frame watchdog, the thread at +0x2215a60: it sleeps a second at a time and counts down from
/// 30 (`mov ebp, 1Eh`, at the start and again whenever a frame came); at 0 it stores to address 0
/// (+0x2215c35).
pub const FRAME_WATCHDOG: Site = Site {
    at: 0x2215acc,
    what: "the title's frame watchdog's 30 s",
    bytes: &[0xbd, 0x1e, 0x00, 0x00, 0x00], // mov ebp, 1Eh
};

/// [`FRAME_WATCHDOG`]'s count set again after a frame came.
pub const FRAME_WATCHDOG_AGAIN: Site = Site {
    at: 0x2215bfd,
    what: "the title's frame watchdog's 30 s, set again",
    bytes: &[0xbd, 0x1e, 0x00, 0x00, 0x00], // mov ebp, 1Eh
};

/// `mov ebp, 7FFFFFFFh` for both watchdog counts.
pub const FRAME_WATCHDOG_CODE: [u8; 5] = [0xbd, 0xff, 0xff, 0xff, 0x7f];

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Other bytes there: another build of the title.
    Differs,
    Failed(&'static str),
}

/// Whether `site`'s expected bytes are in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: &Site) -> Patched {
    if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    if there == site.bytes { Patched::Done } else { Patched::Differs }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
pub unsafe fn write(base: usize, size: usize, site: &Site, code: &[u8]) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if code.len() > site.bytes.len() {
        return Patched::Failed("replacement longer than the bytes compared");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    let at = base + site.at;
    let mut old = 0;
    // SAFETY: inside the image (checked); made writable for this and put back; nothing runs it yet.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Patched::Done
}

/// Whether the title's watchdogs are kept (`VICTORY_TITLE_WATCHDOG=1`).
pub fn title_watchdog_kept() -> bool {
    std::env::var_os("VICTORY_TITLE_WATCHDOG").is_some_and(|v| v == "1")
}

/// Applies the changes asked for (by default the watchdogs are taken out); a log line each.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
pub unsafe fn apply_asked(base: usize, size: usize) {
    // The code around the frame watchdog's own store to address 0
    // (+0x2215c35, reached after its hook returns), for the log: another
    // way to it than the 30 s count ended a run with both changes made.
    const AROUND: usize = 0x2215c00;
    if AROUND + 0x60 <= size {
        // SAFETY: inside the mapped image.
        let bytes = unsafe { std::slice::from_raw_parts((base + AROUND) as *const u8, 0x60) };
        tracing::info!(at = format_args!("{AROUND:#x}"), bytes = format_args!("{bytes:02x?}"), "the title's frame watchdog's code");
    }
    if title_watchdog_kept() {
        tracing::info!("the title's watchdogs kept (VICTORY_TITLE_WATCHDOG=1)");
        return;
    }
    let changes: [(&Site, &[u8]); 3] = [
        (&HANG_HANDLER, &HANG_HANDLER_CODE),
        (&FRAME_WATCHDOG, &FRAME_WATCHDOG_CODE),
        (&FRAME_WATCHDOG_AGAIN, &FRAME_WATCHDOG_CODE),
    ];
    for (site, code) in changes {
        // SAFETY: the caller's promise.
        let result = unsafe { write(base, size, site, code) };
        match result {
            Patched::Done => tracing::info!(at = format_args!("{:#x}", site.at), what = site.what, "title code changed: a stall is waited out"),
            other => tracing::warn!(at = format_args!("{:#x}", site.at), what = site.what, ?other, "title code left as it is"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each replacement fits its place, and the expected bytes are found where they are.
    #[test]
    fn the_changes_fit_their_places() {
        assert!(HANG_HANDLER_CODE.len() <= HANG_HANDLER.bytes.len());
        assert!(FRAME_WATCHDOG_CODE.len() <= FRAME_WATCHDOG.bytes.len());
        let mut image = vec![0u8; 0x2400000];
        image[HANG_HANDLER.at..HANG_HANDLER.at + HANG_HANDLER.bytes.len()].copy_from_slice(HANG_HANDLER.bytes);
        let base = image.as_ptr() as usize;
        // SAFETY: the buffer is the image.
        unsafe {
            assert_eq!(matches(base, image.len(), &HANG_HANDLER), Patched::Done);
            assert_eq!(matches(base, image.len(), &FRAME_WATCHDOG), Patched::Differs);
            assert_eq!(matches(base, 0x100, &HANG_HANDLER), Patched::Failed("outside the image"));
        }
    }
}
