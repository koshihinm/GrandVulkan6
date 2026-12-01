//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept: 128 MiB on tight-RAM hosts (enough for two
/// 64 MiB in-flight upload buffers without per-frame CreateCommittedResource
/// thrashing), 768 MiB otherwise, or 256 MiB of the card's memory with
/// [`on_card`]. `VICTORY_SEND_SPARE_MB` overrides it (`0`: none kept; `auto`
/// or unset uses the scaled default).
fn kept() -> u64 {
    static ASKED: OnceLock<Option<u64>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| crate::residency::env_override_u64("VICTORY_SEND_SPARE_MB"));
    match asked {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if on_card() => 256 << 20,
        None if crate::residency::limited_host_ram() => 256 << 20,
        None => 768 << 20,
    }
}

/// [`kept`] for a limit asked in MiB and [`on_card`].
#[cfg(test)]
fn kept_for(asked_mb: Option<u64>, card: bool) -> u64 {
    match asked_mb {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if card => 256 << 20,
        None => 768 << 20,
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

static ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIRECT_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame. At least 1 MiB (it was
    // 8: a submission sends ~0.4 MB on average, and every one in the air
    // held 8 MiB of shared memory, 434 of them = 3.4 GB in run t-trust3).
    let size = size.max(1 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

pub(super) fn trim() {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if crate::residency::critical_commit() {
        let dropped = std::mem::take(&mut *spare);
        drop(dropped);
        return;
    }
    // Under moderate host pressure, keep up to 128 MiB of warm upload ring
    // buffers so active frames do not thrash `CreateCommittedResource` across
    // in-flight submissions.
    const WARM_CAP: u64 = 128 << 20;
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    let mut dropped = Vec::new();
    while spare.iter().map(|m| m.size).sum::<u64>() > WARM_CAP {
        dropped.push(spare.remove(0));
    }
    drop(spare);
    drop(dropped);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Source, ranges, byte offset of their pairs in the submission memory, and
/// whether `from` is direct title memory (requiring SEH-safe `copy_mapped`).
type PairWork<'a> = (usize, &'a [(usize, usize)], u64, bool);

/// Plan the long runs and short-word chunks in a single pass. Pair offsets
/// are relative to the start of this copy's pair area until its long runs
/// have been assigned. The layout stays exactly as before: long runs first,
/// followed by the aligned pair area.
fn plan_copy<'a>(
    from: usize,
    direct: bool,
    ranges: &'a [(usize, usize)],
    at: &mut u64,
    work: &mut Vec<PairWork<'a>>,
) -> Copy {
    let mut runs = Vec::new();
    let mut words = 0usize;
    let first_work = work.len();
    for chunk in ranges.chunks(RUNS_AT_A_TIME) {
        let before = words;
        for &(a, b) in chunk {
            let len = b - a;
            if short(a, len) {
                words += len / 4;
            } else {
                runs.push((a, *at, len));
                *at += (len as u64).next_multiple_of(16);
            }
        }
        if words > before {
            work.push((from, chunk, before as u64 * 8, direct));
        }
    }
    let pairs = (*at, words as u32);
    for (_, _, to, _) in &mut work[first_work..] {
        *to += *at;
    }
    *at += (words as u64 * 8).next_multiple_of(16);
    Copy { runs, pairs }
}

/// Takes what `dirty` sends up out of the CPU sides (or safely from title
/// memory for zero-staging direct VRAM windows).
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut work = Vec::new();
    for (shadow, ranges) in dirty {
        let direct = shadow.card_direct();
        let from = if direct { shadow.span().0 as usize } else { shadow.card_data() as usize };
        copies.push(plan_copy(from, direct, ranges, &mut at, &mut work));
    }
    if at == 0 {
        return None;
    }
    let memory = {
        let _p2_sm = crate::phase2_prof::span(crate::phase2_prof::t::SEND_MEM);
        memory(host, at)?
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut direct_moves: Vec<(usize, usize, usize)> = Vec::new();
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        if shadow.card_direct() {
            let from = shadow.span().0 as usize;
            direct_moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        } else {
            let from = shadow.card_data() as usize;
            moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        }
    }
    let one = |i: usize| {
        let (from, ranges, to, direct) = work[i];
        let mut to = (memory.data + to as usize) as *mut [u32; 2];
        let mut scratch = [0u8; SHORT];
        for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
            if direct {
                let len = b - a;
                crate::host::copy_mapped(scratch.as_mut_ptr(), (from + a) as *const u8, len, false);
                for (k, chunk) in scratch[..len].chunks_exact(4).enumerate() {
                    let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    // SAFETY: inside `memory`, room reserved by `plan_copy`.
                    unsafe {
                        to.write([(a + k * 4) as u32, word]);
                        to = to.add(1);
                    }
                }
            } else {
                for offset in (a..b).step_by(4) {
                    // SAFETY: inside the copy's mapping (its CPU side, which
                    // the thread that asked, and waits, alone writes in these
                    // ranges) and inside the memory, which has room for every
                    // pair, a piece of work's behind the last one's.
                    unsafe {
                        let word = ((from + offset) as *const u32).read_unaligned();
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                }
            }
        }
    };
    if !work.is_empty() {
        let _p2_sp = crate::phase2_prof::span(crate::phase2_prof::t::SEND_PAIRS);
        crate::land::each_under(work.len(), &one);
    }
    let total_moved: u64 = moves.iter().chain(&direct_moves).map(|m| m.2 as u64).sum();
    STATS[0].fetch_add(total_moved, Ordering::Relaxed);
    STATS[1].fetch_add((moves.len() + direct_moves.len()) as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    if !moves.is_empty() {
        let _p2_ca = crate::phase2_prof::span(crate::phase2_prof::t::CB_SEND_COPY_ALL);
        crate::shadow::copy_all(moves);
    }
    let direct_total: u64 = direct_moves.iter().map(|m| m.2 as u64).sum();
    if !direct_moves.is_empty() {
        let _p2_sd = crate::phase2_prof::span(crate::phase2_prof::t::SEND_DIRECT);
        const CHUNK: usize = 64 << 10;
        let direct_bytes = direct_total as usize;
        if direct_bytes >= CHUNK || direct_moves.len() >= 16 {
            let mut parts: Vec<(usize, usize, usize)> = Vec::with_capacity(direct_moves.len() + direct_bytes / CHUNK);
            for (src, dst, len) in direct_moves {
                let mut off = 0;
                while off < len {
                    let n = (len - off).min(CHUNK);
                    parts.push((src + off, dst + off, n));
                    off += n;
                }
            }
            if parts.len() > 1 {
                crate::land::each_under(parts.len(), &|i| {
                    let (src, dst, len) = parts[i];
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
                });
            } else if let Some(&(src, dst, len)) = parts.first() {
                crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            for (src, dst, len) in direct_moves {
                crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        }
    }
    let elapsed_us = began.elapsed().as_micros() as u64;
    STATS[3].fetch_add(elapsed_us, Ordering::Relaxed);
    DIRECT_STATS[0].fetch_add(direct_total, Ordering::Relaxed);
    DIRECT_STATS[1].fetch_add(total_moved, Ordering::Relaxed);
    DIRECT_STATS[2].fetch_add(elapsed_us, Ordering::Relaxed);
    static LAST_SEND_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_SEND_LOG.load(Ordering::Relaxed);
    if now.saturating_sub(prev) >= 15_000
        && LAST_SEND_LOG.compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let d_mb = DIRECT_STATS[0].swap(0, Ordering::Relaxed) >> 20;
        let t_mb = DIRECT_STATS[1].swap(0, Ordering::Relaxed) >> 20;
        let ms = DIRECT_STATS[2].swap(0, Ordering::Relaxed) / 1000;
        let allocs = ALLOCS.swap(0, Ordering::Relaxed);
        tracing::debug!(
            direct_mb = d_mb,
            total_mb = t_mb,
            take_ms = ms,
            send_allocs = allocs,
            kept_mb = kept() >> 20,
            "send::take 15s summary"
        );
    }
    Some(Own { memory, copies, used: at })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = from.unwrap_or(&self.memory.buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset, as before: 768 MiB, 256 MiB in the card's memory. An asked
    /// limit wins.
    #[test]
    fn kept_is_as_before_unless_asked() {
        assert_eq!(kept_for(None, false), 768 << 20);
        assert_eq!(kept_for(None, true), 256 << 20);
        for card in [false, true] {
            assert_eq!(kept_for(Some(64), card), 64 << 20);
            assert_eq!(kept_for(Some(0), card), 0);
        }
    }

    // Reference layout from the old multi-pass planner.
    fn reference<'a>(
        from: usize,
        ranges: &'a [(usize, usize)],
        at: &mut u64,
        work: &mut Vec<PairWork<'a>>,
    ) -> Copy {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|&&(a, b)| !short(a, b - a)) {
            runs.push((a, *at, b - a));
            *at += ((b - a) as u64).next_multiple_of(16);
        }
        let words = ranges.iter().filter(|&&(a, b)| short(a, b - a))
            .map(|&(a, b)| (b - a) / 4).sum::<usize>();
        let pairs = (*at, words as u32);
        *at += (words as u64 * 8).next_multiple_of(16);
        let mut to = pairs.0;
        for chunk in ranges.chunks(RUNS_AT_A_TIME) {
            let words = chunk.iter().filter(|&&(a, b)| short(a, b - a))
                .map(|&(a, b)| (b - a) / 4).sum::<usize>();
            if words != 0 {
                work.push((from, chunk, to, false));
                to += words as u64 * 8;
            }
        }
        Copy { runs, pairs }
    }

    #[test]
    fn single_scan_preserves_upload_layout() {
        let mixed: Vec<_> = (0..RUNS_AT_A_TIME * 3 + 7)
            .map(|i| {
                let a = i * 512;
                match i % 6 {
                    0 => (a, a + 256),
                    1 => (a, a + 260),
                    2 => (a + 1, a + 5),
                    3 => (a, a + 3),
                    4 => (a, a + 4),
                    _ => (a, a),
                }
            })
            .collect();
        let only_long = vec![(0, 512); RUNS_AT_A_TIME + 1];
        let only_short = vec![(0, 4); RUNS_AT_A_TIME + 1];
        let cases = [&[][..], &mixed[..], &only_long[..], &only_short[..], &mixed[..]];
        let (mut old_at, mut new_at) = (0, 0);
        let (mut old_work, mut new_work) = (Vec::new(), Vec::new());
        for (i, ranges) in cases.into_iter().enumerate() {
            let old = reference(i, ranges, &mut old_at, &mut old_work);
            let new = plan_copy(i, false, ranges, &mut new_at, &mut new_work);
            assert_eq!(new.runs, old.runs);
            assert_eq!(new.pairs, old.pairs);
            assert_eq!(new_at, old_at);
        }
        assert_eq!(new_work, old_work);
    }
}
