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
    gpu: u64,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]); with
/// `VICTORY_SMALL_HOST` ([`crate::residency::small_host_ram`]) 128 MB, since on
/// a small host the PC's memory runs out first (Neptune).
fn kept() -> u64 {
    if on_card() {
        256 << 20
    } else if crate::residency::small_host_ram() {
        128 << 20
    } else {
        768 << 20
    }
}

/// The size of new send memory for `size` bytes: by doubles from 8 MiB, so
/// that the next of about this size finds it; with `small`
/// ([`crate::residency::small_host_ram`]) from 1 MiB, and past 8 MiB by 4 MiB
/// steps (some 25 submissions a frame send 20-30 MB between them, so most
/// need far less than 8 MiB, and doubling made 32 MB of a 17 MB ask; Neptune).
fn sized(size: u64, small: bool) -> u64 {
    let size = size.max(if small { 1 << 20 } else { 8 << 20 });
    if small && size > 8 << 20 { size.next_multiple_of(4 << 20) } else { size.next_power_of_two() }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
pub(super) fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

/// Whether submission send buffers use CPU write-back (`L0`) memory instead of
/// write-combined upload memory (`VICTORY_SEND_WB=1`; off by default). Large
/// send buffers (16–64 MiB) can evict hotter CPU working sets from L3 when
/// write-back cached, so write-combined upload memory remains the default.
fn writeback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_WB").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame (finer on a small host).
    let size = sized(size, crate::residency::small_host_ram());
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => {
            let (b, d, _) = host.upload_buffer_maybe_wb(size, writeback())?;
            (b, d)
        }
    };
    name(&buffer, || "bytes a submission sends up".into());
    // SAFETY: a live upload/card buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Memory {
        buffer,
        data: data as usize,
        gpu,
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

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides; with [`beside`], bytes
/// copied beside the recording and microseconds the thread that took them
/// waited for (and helped with) those copies before the list went.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether the long runs a submission sends up are copied into its memory
/// by threads kept for it while the submitting thread records the list that
/// sends them (`VICTORY_SEND_BESIDE=1`, or `=<threads>`, 4 by default; off by
/// default: copied before [`take`] returns, as before). The list is sent
/// once they are in ([`Own::wait`]); the submitting thread takes what no
/// helper has begun when it gets there, so it waits at most for copies
/// under way.
///
/// The list's recording reads only where the runs go, not their bytes, and
/// nothing writes the CPU sides they come from until the list is sent (the
/// submitting thread alone writes them, and is recording). Another team
/// measured this on the same line: card copies 5.3-5.8 to 4.9 ms of the
/// submitting thread a frame, +0.65 fps.
fn beside() -> Option<usize> {
    static THREADS: OnceLock<Option<usize>> = OnceLock::new();
    *THREADS.get_or_init(|| beside_of(std::env::var("VICTORY_SEND_BESIDE").ok().as_deref()))
}

/// [`beside`]'s value read.
fn beside_of(value: Option<&str>) -> Option<usize> {
    let value = value?.trim();
    if value.is_empty() || value == "0" {
        return None;
    }
    Some(match value.parse::<usize>() {
        Ok(n) if n > 1 => n.min(16),
        _ => 4,
    })
}

/// Runs shorter than this in all go as before, with the taking.
const BESIDE_MIN_BYTES: u64 = 64 << 10;

/// A submission's long runs, copied beside its recording ([`beside`]): pieces
/// (from, to, bytes) as [`pack_copy_tasks`] cuts them, and its tasks.
struct Job {
    pieces: Vec<(usize, usize, usize)>,
    tasks: Vec<(usize, usize)>,
    /// The next task to begin.
    next: std::sync::atomic::AtomicUsize,
    /// Tasks done.
    done: Mutex<usize>,
    all_done: std::sync::Condvar,
}

impl Job {
    /// Does tasks until none is left to begin.
    fn work(&self) {
        let mut ran = 0;
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(&(lo, hi)) = self.tasks.get(i) else {
                break;
            };
            for &(from, to, len) in &self.pieces[lo..hi] {
                // SAFETY: as in `take`: disjoint pieces of the submission's
                // memory, which `Own` keeps until the job is done, out of CPU
                // sides nothing writes before the list is sent, which waits
                // for this ([`Own::wait`]).
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
            }
            ran += 1;
        }
        if ran > 0 {
            let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
            *done += ran;
            if *done >= self.tasks.len() {
                self.all_done.notify_all();
            }
        }
    }

    /// Helps with what is left, then waits until every task is done.
    fn wait(&self) {
        self.work();
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while *done < self.tasks.len() {
            done = self.all_done.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The threads kept for [`beside`], and the jobs given them.
struct Helpers {
    jobs: Mutex<std::collections::VecDeque<std::sync::Arc<Job>>>,
    more: std::sync::Condvar,
}

/// The process's [`Helpers`], made at the first use with `threads` threads.
fn helpers(threads: usize) -> &'static Helpers {
    static HELPERS: OnceLock<&'static Helpers> = OnceLock::new();
    HELPERS.get_or_init(|| Helpers::new(threads))
}

impl Helpers {
    /// `threads` threads of their own, kept for good.
    fn new(threads: usize) -> &'static Helpers {
        let helpers: &'static Helpers =
            Box::leak(Box::new(Helpers { jobs: Mutex::new(std::collections::VecDeque::new()), more: std::sync::Condvar::new() }));
        for i in 0..threads {
            // (A helper that is not there is only missed: the submitting
            // thread does its share.)
            let _ = std::thread::Builder::new().name(format!("victory-send-{i}")).spawn(move || {
                crate::cores::keep_many_on_fast_cores("victory-send");
                let mut priority = crate::cores::Priority::new();
                loop {
                    let job = {
                        let mut jobs = helpers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            match jobs.front() {
                                Some(job) if job.next.load(Ordering::Relaxed) >= job.tasks.len() => {
                                    jobs.pop_front();
                                }
                                Some(job) => break job.clone(),
                                None => jobs = helpers.more.wait(jobs).unwrap_or_else(|e| e.into_inner()),
                            }
                        }
                    };
                    job.work();
                    priority.keep();
                }
            });
        }
        helpers
    }
}

/// A [`Job`] given to the helpers; waited for when dropped.
struct Beside(std::sync::Arc<Job>);

impl Beside {
    fn start(helpers: &'static Helpers, pieces: Vec<(usize, usize, usize)>, tasks: Vec<(usize, usize)>) -> Beside {
        let job = std::sync::Arc::new(Job {
            pieces,
            tasks,
            next: std::sync::atomic::AtomicUsize::new(0),
            done: Mutex::new(0),
            all_done: std::sync::Condvar::new(),
        });
        helpers.jobs.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
        if job.tasks.len() > 1 {
            helpers.more.notify_all();
        } else {
            helpers.more.notify_one();
        }
        Beside(job)
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.0.wait();
    }
}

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
    used: u64,
    /// The long runs copied beside the recording ([`beside`]), until done.
    beside: Option<Beside>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;

/// [`PARALLEL_COPY_MIN_BYTES`], or `VICTORY_SEND_WIDE_KB=<KiB>` in its place.
/// Neptune's switch of that name (18f49ef02) spread the copies from that many
/// KiB on (its base: 4 MiB, on the submitting thread alone below); this base
/// spreads them from 256 KiB already, Neptune's value, so the switch is only
/// for comparisons (4096: as Neptune's base did).
fn parallel_min() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_SEND_WIDE_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(PARALLEL_COPY_MIN_BYTES, |kb| kb << 10)
    })
}

/// Slices large copy runs into [`COPY_TASK_BYTES`] pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`]
/// so parallel workers fill upload memory concurrently without fine-grained
/// claiming overhead.
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::with_capacity(moves.len());
    let mut tasks = Vec::new();
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > COPY_TASK_BYTES {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, COPY_TASK_BYTES));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += COPY_TASK_BYTES;
            to += COPY_TASK_BYTES;
            len -= COPY_TASK_BYTES;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > COPY_TASK_BYTES {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
    (pieces, tasks)
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut total_run_bytes = 0u64;
    let mut total_pair_words = 0u64;
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            runs.push((a, at, b - a));
            total_run_bytes += (b - a) as u64;
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        total_pair_words += words as u64;
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    // Of copies without a CPU side (`VICTORY_CARD_DIRECT`): title memory, read
    // safely (pages that are not there read as zeros).
    let mut titled: Vec<(usize, usize, usize)> = Vec::new();
    // (EXP-0125, `VICTORY_NATIVE_WINDOWS`) Of such a copy with a reference:
    // the reference's chunks, which go up from the reference as a CPU side's
    // bytes would.
    let mut work: Vec<(usize, &[(usize, usize)], usize, bool, Option<&crate::nativewin::Held>)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        let direct = shadow.direct();
        let held = shadow.native_held();
        if let Some(held) = held {
            use crate::nativewin::CHUNK;
            for &(a, to, n) in &copy.runs {
                let into = memory.data + to as usize;
                let mut at = a;
                while at < a + n {
                    let next = ((at / CHUNK + 1) * CHUNK).min(a + n);
                    if held.holds(at) {
                        moves.push((held.ptr() as usize + at, into + (at - a), next - at));
                    } else {
                        titled.push((from + at, into + (at - a), next - at));
                    }
                    at = next;
                }
            }
        } else {
            let into = if direct { &mut titled } else { &mut moves };
            into.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        }
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to, direct, held));
                to += words * 8;
            }
        }
    }
    let run_scatter = |i: usize| {
        let (from, ranges, to, direct, held) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                let word = if let Some(held) = held.filter(|h| h.holds(offset)) {
                    // SAFETY: a committed chunk of the reference, read as a
                    // CPU side is.
                    unsafe { (held.ptr().add(offset) as *const u32).read_unaligned() }
                } else if direct {
                    let mut word = [0u8; 4];
                    // (Not there: zeros.)
                    crate::host::read_into((from + offset) as *const u8, &mut word);
                    u32::from_le_bytes(word)
                } else {
                    // SAFETY: inside the copy's mapping (its CPU side, which
                    // the thread that asked, and waits, alone writes in these
                    // ranges).
                    unsafe { ((from + offset) as *const u32).read_unaligned() }
                };
                // SAFETY: inside the memory, which has room for every pair, a
                // piece of work's behind the last one's.
                unsafe {
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    // (`parallel_min`: `VICTORY_SEND_WIDE_KB`, EXP-0010; 256 KiB unset, as before.)
    let parallelize_copies = !moves.is_empty() && (!work.is_empty() || total_run_bytes >= parallel_min());
    let mut beside_job = None;
    if let Some(threads) = beside()
        && total_run_bytes >= BESIDE_MIN_BYTES
    {
        // The long runs to the helpers first, the pairs here meanwhile; the
        // list waits for the runs ([`Own::wait`]).
        let (copy_pieces, copy_tasks) = pack_copy_tasks(&moves);
        beside_job = Some(Beside::start(helpers(threads), copy_pieces, copy_tasks));
        STATS[4].fetch_add(total_run_bytes, Ordering::Relaxed);
        if work.len() > 1 {
            crate::land::each_under(work.len(), &run_scatter);
        } else if !work.is_empty() {
            run_scatter(0);
        }
    } else if parallelize_copies {
        let (copy_pieces, copy_tasks) = pack_copy_tasks(&moves);
        let n_scatter = work.len();
        let total_tasks = n_scatter + copy_tasks.len();
        let one = |i: usize| {
            if i < n_scatter {
                run_scatter(i);
            } else {
                let (lo, hi) = copy_tasks[i - n_scatter];
                for &(from, to, len) in &copy_pieces[lo..hi] {
                    // SAFETY: disjoint non-overlapping destination slices in
                    // `memory.data` and read-only CPU-side source mappings.
                    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
                }
            }
        };
        if total_tasks > 1 {
            crate::land::each_under(total_tasks, &one);
        } else if total_tasks == 1 {
            one(0);
        }
    } else {
        if !work.is_empty() {
            if work.len() > 1 {
                crate::land::each_under(work.len(), &run_scatter);
            } else {
                run_scatter(0);
            }
        }
        for &(from, to, len) in &moves {
            // SAFETY: inside the CPU-side mapping and `memory.data`.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
        }
    }
    if !titled.is_empty() {
        let (pieces, tasks) = pack_copy_tasks(&titled);
        let one = |i: usize| {
            let (lo, hi) = tasks[i];
            for &(from, to, len) in &pieces[lo..hi] {
                // (Title memory: copied by the kernel, pages not there as
                // zeros; into `memory.data`, which has room.)
                crate::host::copy_mapped(to as *mut u8, from as *const u8, len, false);
            }
        };
        if tasks.len() > 1 {
            crate::land::each_under(tasks.len(), &one);
        } else if tasks.len() == 1 {
            one(0);
        }
    }
    let runs = moves.len() + titled.len();
    STATS[0].fetch_add(total_run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(runs as u64, Ordering::Relaxed);
    STATS[2].fetch_add(total_pair_words, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, used: at, beside: beside_job })
}

impl Own {
    /// Used extent, including the packed scatter pairs, for the copy queue:
    /// all of it there ([`Own::wait`]).
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        self.wait();
        (&self.memory.buffer, self.used)
    }

    /// Until every byte is in the memory: what is copied beside the
    /// recording ([`beside`]) is done. Before the card may read it.
    pub(super) fn wait(&self) {
        if let Some(beside) = &self.beside {
            let began = std::time::Instant::now();
            beside.0.wait();
            STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// Returns the card sides it left in another state than the common one,
    /// with that state (for `VICTORY_CARD_SEND_ONE_EXECUTE`'s closing barriers;
    /// Neptune 18f49ef02).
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
    ) -> Vec<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
        let mut left = Vec::new();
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
            let hashed = shadow.card_has_before();
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
                state = Some(read);
            }
            if let Some(state) = state {
                left.push((shadow.buffer.clone(), state));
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
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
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
        left
    }

    /// The memory, to be kept until the submission has run (with every byte
    /// in: [`Beside`] is waited for when dropped).
    pub(super) fn memory(self) -> Memory {
        let Own { memory, beside, .. } = self;
        drop(beside);
        memory
    }
}

#[cfg(test)]
mod tests {
    use super::{Beside, COPY_TASK_BYTES, Helpers, beside_of, pack_copy_tasks, sized};

    /// Send memory by doubles from 8 MiB, as before; on a small host
    /// (`VICTORY_SMALL_HOST`) from 1 MiB, and by 4 MiB past 8.
    #[test]
    fn send_memory_is_finer_on_a_small_host() {
        const MIB: u64 = 1 << 20;
        assert_eq!(sized(100, false), 8 * MIB);
        assert_eq!(sized(17 * MIB, false), 32 * MIB);
        assert_eq!(sized(100, true), MIB);
        assert_eq!(sized(3 * MIB, true), 4 * MIB);
        assert_eq!(sized(8 * MIB, true), 8 * MIB);
        assert_eq!(sized(17 * MIB, true), 20 * MIB);
        assert!(sized(17 * MIB, true) >= 17 * MIB);
    }

    #[test]
    fn send_beside_switch_reads_threads() {
        assert_eq!(beside_of(None), None);
        assert_eq!(beside_of(Some("0")), None);
        assert_eq!(beside_of(Some("1")), Some(4));
        assert_eq!(beside_of(Some("6")), Some(6));
        assert_eq!(beside_of(Some("99")), Some(16));
    }

    #[test]
    fn runs_copied_beside_are_all_in_once_waited_for() {
        // Several jobs at once, as two submissions' would be, each with
        // pieces large and small, waited for in the other order. On helpers
        // of the test's own, not the process's.
        let helpers = Helpers::new(2);
        let source: Vec<u8> = (0..3 * COPY_TASK_BYTES + 777).map(|i| (i * 7 + i / 251) as u8).collect();
        let mut out = [vec![0u8; source.len()], vec![0u8; source.len()]];
        let moves = |to: &mut Vec<u8>| -> Vec<(usize, usize, usize)> {
            let (from, to) = (source.as_ptr() as usize, to.as_mut_ptr() as usize);
            let cut = [0, 5, 4096, COPY_TASK_BYTES + 3, source.len()];
            cut.windows(2).map(|w| (from + w[0], to + w[0], w[1] - w[0])).collect()
        };
        let jobs: Vec<Beside> = out
            .iter_mut()
            .map(|to| {
                let (pieces, tasks) = pack_copy_tasks(&moves(to));
                Beside::start(helpers, pieces, tasks)
            })
            .collect();
        for job in jobs.into_iter().rev() {
            job.0.wait();
            drop(job);
        }
        assert!(out.iter().all(|o| *o == source));
    }

    #[test]
    fn pack_copy_tasks_splits_large_and_groups_small() {
        let moves = vec![
            (0x1000, 0x2000, 4096),
            (0x3000, 0x4000, 8192),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES * 2 + 5000),
            (0x90_0000, 0xa0_0000, 1024),
        ];
        let (pieces, tasks) = pack_copy_tasks(&moves);
        assert!(tasks.len() >= 3);
        let mut covered = 0usize;
        let mut reconstructed = Vec::new();
        for &(lo, hi) in &tasks {
            assert!(lo < hi);
            assert_eq!(lo, covered);
            covered = hi;
            for &p in &pieces[lo..hi] {
                reconstructed.push(p);
            }
        }
        assert_eq!(covered, pieces.len());
        let expected_bytes: usize = moves.iter().map(|m| m.2).sum();
        let actual_bytes: usize = reconstructed.iter().map(|m| m.2).sum();
        assert_eq!(actual_bytes, expected_bytes);
        // Verify contiguous reconstruction of the large split move
        assert_eq!(reconstructed[2], (0x10_0000, 0x20_0000, COPY_TASK_BYTES));
        assert_eq!(reconstructed[3], (0x10_0000 + COPY_TASK_BYTES, 0x20_0000 + COPY_TASK_BYTES, COPY_TASK_BYTES));
        assert_eq!(reconstructed[4], (0x10_0000 + COPY_TASK_BYTES * 2, 0x20_0000 + COPY_TASK_BYTES * 2, 5000));
    }

    #[test]
    fn pack_copy_tasks_handles_empty_exact_and_zero_length() {
        let (pieces, tasks) = pack_copy_tasks(&[]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[(0x1000, 0x2000, 0), (0x3000, 0x4000, 0)]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[
            (0x1000, 0x2000, 0),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES),
            (0x30_0000, 0x40_0000, 0),
        ]);
        assert_eq!(pieces, vec![(0x10_0000, 0x20_0000, COPY_TASK_BYTES)]);
        assert_eq!(tasks, vec![(0, 1)]);
    }
}
