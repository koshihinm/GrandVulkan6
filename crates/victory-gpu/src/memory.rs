//! Reads of title memory that fail instead of faulting.
//!
//! The title's other threads may unmap or protect its pages while we read
//! them, so a read goes through the kernel (`ReadProcessMemory` on our own
//! process), which reports a missing page instead of faulting.

/// Copies `into.len()` bytes from `from` into `into`; `false` if any of them
/// could not be read (nothing is promised about `into` then).
pub(crate) fn read_into(from: *const u8, into: &mut [u8]) -> bool {
    if into.is_empty() {
        return true;
    }
    if from.is_null() {
        return false;
    }
    read(from, into)
}

#[cfg(windows)]
fn read(from: *const u8, into: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut read = 0usize;
    // SAFETY: `into` is ours and holds `into.len()` bytes; the kernel checks
    // the source range and fails the call instead of faulting.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), from.cast(), into.as_mut_ptr().cast(), into.len(), &mut read) };
    ok != 0 && read == into.len()
}

#[cfg(not(windows))]
fn read(from: *const u8, into: &mut [u8]) -> bool {
    // SAFETY: only tests run here, on memory they own.
    unsafe { std::ptr::copy_nonoverlapping(from, into.as_mut_ptr(), into.len()) };
    true
}

#[cfg(test)]
mod tests {
    use super::read_into;

    #[test]
    fn reads_our_own_memory() {
        let from = [1u8, 2, 3, 4];
        let mut into = [0u8; 4];
        assert!(read_into(from.as_ptr(), &mut into));
        assert_eq!(into, from);
        assert!(!read_into(std::ptr::null(), &mut into));
        assert!(read_into(std::ptr::null(), &mut []));
    }
}
