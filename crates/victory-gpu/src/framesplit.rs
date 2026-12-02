//! `VICTORY_FRAME_SPLIT=1` (EXP-0123): where a frame goes, by the card's own
//! timestamps, split into the title's work and ours; and where the CPU's
//! time goes, by thread. Off by default; while off, every hook is one load
//! of a flag.
//!
//! A list stamps the time when it begins, each time what it records changes
//! kind (a title draw, a title dispatch, a ray walk, our copies of title
//! memory, our hash passes, ...) or, for the title's draws and dispatches,
//! program, and when it ends. The time between two stamps is the earlier
//! one's kind's (and program's). Stamps are written when the work before
//! them is done, so the intervals between them tile the list's time on the
//! card; work that overlaps a stamp counts in the later interval. What is
//! recorded before a list's first mark of a kind is "other".
//!
//! Stamps come in blocks of [`BLOCK`] from one query heap; a list resolves
//! its blocks into one buffer in PC memory when it closes; [`LATE`] frames
//! later they are read and the blocks go back. A list whose stamps are not
//! there by then (never run, or run later) is counted as lost.
//!
//! Every `VICTORY_FRAME_SPLIT_FRAMES` frames (300) one line "frame split": the
//! wall time a frame, the card's busy time (the union of the stamped lists'
//! spans) and idle time (the rest of the wall time: the card waiting, or
//! running lists that are not stamped), the card's time by kind, the title's
//! ten programs with the most card time, and the CPU's time a frame by
//! thread group (`GetThreadTimes`, as `VICTORY_THREAD_LINE`).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// `VICTORY_FRAME_SPLIT=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_FRAME_SPLIT"))
}

/// Frames a line covers (`VICTORY_FRAME_SPLIT_FRAMES`, 300).
fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| parse_every(std::env::var("VICTORY_FRAME_SPLIT_FRAMES").ok().as_deref()))
}

/// Programs a line names (`VICTORY_FRAME_SPLIT_TOP`, 10; at most 200): the
/// title's work is a long tail, ten programs cover a third of it (EXP-0128).
fn top_n() -> usize {
    static TOP: OnceLock<usize> = OnceLock::new();
    *TOP.get_or_init(|| {
        std::env::var("VICTORY_FRAME_SPLIT_TOP").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(10).clamp(1, 200)
    })
}

fn parse_every(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(300).max(10)
}

/// What a stretch of a list does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Cat {
    /// The title's draws (direct, indirect, mesh).
    Draw,
    /// The title's compute dispatches but the two below.
    Dispatch,
    /// The title's ray walks (its walking programs' dispatches).
    Walk,
    /// The title's own structure builder (its stages' dispatches).
    Builder,
    /// The title's copies, clears and resolves as host commands.
    TitleCopy,
    /// Ours: copies of title memory to and within the card (changed ranges
    /// sent up, card steps, placed copies).
    Up,
    /// Ours: hash passes over the card's copies after ranges were sent up.
    Hash,
    /// Ours: compare passes after a submission's lists (what shaders wrote).
    Compare,
    /// Ours: texture uploads, staging and detiling.
    Upload,
    /// Ours: read-backs (what shaders wrote, back to title memory).
    Back,
    /// Ours: the ray-tracing mirror (decode, load, host builds, top levels).
    Bvh,
    /// Ours: clears and zeroing.
    Clear,
    /// Ours: the indirect arguments' clamps.
    Indirect,
    /// Ours: preludes (barriers before a list), depth twins and planes.
    Prelude,
    /// Ours: the ambient light pass.
    Ambient,
    /// Ours: the present (the copy or compose into the window).
    Present,
    /// Not marked: a list's start before its first mark.
    Other,
}

const KINDS: usize = 17;
/// The first five kinds are the title's.
const TITLE: usize = 5;
const NAMES: [&str; KINDS] = [
    "draws",
    "dispatches",
    "RT walks",
    "title BVH builder",
    "title copies/clears",
    "copies of title memory",
    "hash passes",
    "compare passes",
    "uploads/staging",
    "readbacks",
    "BVH mirror",
    "clears",
    "indirect clamps",
    "preludes/twins",
    "ambient",
    "present",
    "other",
];

/// A program of the title: its last stage's shader hash, and that stage
/// (`p`, `v`, `c`, `m`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Prog {
    hash: u64,
    stage: u8,
}

impl Prog {
    /// Of host pipeline `p`: the pixel shader of a graphics pipeline (its
    /// vertex or mesh shader without one), else the compute shader.
    pub(crate) fn of(p: &crate::pipeline::host::HostPipeline) -> Prog {
        let Some(s) = p.stages.last() else { return Prog::default() };
        let stage = match s.shader.stage {
            "pixel" => b'p',
            "vertex" => b'v',
            "compute" => b'c',
            "mesh" => b'm',
            _ => b'?',
        };
        Prog { hash: u64::from_str_radix(&s.shader.hash, 16).unwrap_or(0), stage }
    }

    fn text(self) -> String {
        let stage = match self.stage {
            b'p' => "ps",
            b'v' => "vs",
            b'c' => "cs",
            b'm' => "ms",
            _ => "?",
        };
        format!("{stage} {:016x}", self.hash)
    }
}

/// Stamps a block.
const BLOCK: u32 = 32;
/// Blocks in the heap.
const BLOCKS: u32 = 16384;
/// Frames after a list's close when its stamps are read.
const LATE: u64 = 16;

struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapping of `back`: one tick count a stamp.
    data: usize,
    ticks_per_ms: f64,
}

// SAFETY: free-threaded objects; the mapping is read only for blocks no
// list holds, under `PENDING`'s reader.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

fn stamps() -> Option<&'static Stamps> {
    static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
    if let Some(s) = STAMPS.get() {
        return s.as_ref();
    }
    // Not before the host is made (and never made from here).
    crate::host::host_made()?;
    STAMPS.get_or_init(make).as_ref()
}

fn make() -> Option<Stamps> {
    let host = crate::host::host()?;
    let count = BLOCKS * BLOCK;
    // SAFETY: plain object creation and a capability query.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        host.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)
            .ok()?;
        let (back, data) = host.shared_buffer_own(8 * u64::from(count))?;
        std::ptr::write_bytes(data, 0, 8 * count as usize);
        let frequency = host.queue().GetTimestampFrequency().ok()?;
        *FREE.lock().unwrap_or_else(|e| e.into_inner()) = (0..BLOCKS).rev().collect();
        tracing::warn!(
            "VICTORY_FRAME_SPLIT=1: the card's time by kind and program and the CPU's by thread, every {} frames (line \"frame split\")",
            every()
        );
        Some(Stamps { heap: heap?, back, data: data as usize, ticks_per_ms: frequency as f64 / 1000.0 })
    }
}

/// Blocks no list holds.
static FREE: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Stamps that found no free block (their stretch went to the one before),
/// since the last line.
static SHORT: AtomicU64 = AtomicU64::new(0);

/// One mark: its stamp, and what the list does from there.
#[derive(Debug, Clone, Copy)]
struct Mark {
    slot: u32,
    cat: Cat,
    prog: Prog,
}

/// A list's stamps from its start to its close.
#[derive(Default)]
pub(crate) struct Rec {
    blocks: Vec<u32>,
    /// Stamps taken in the last block.
    used: u32,
    marks: Vec<Mark>,
    /// What the list does now: kind and program key (0: none).
    now: Option<(Cat, usize)>,
    /// The stamp at the close.
    end: Option<u32>,
}

impl Drop for Rec {
    fn drop(&mut self) {
        if !self.blocks.is_empty() {
            FREE.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.blocks);
        }
    }
}

impl Rec {
    fn stamp(&mut self, s: &Stamps, list: &ID3D12GraphicsCommandList) -> Option<u32> {
        if self.blocks.is_empty() || self.used == BLOCK {
            let Some(block) = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop() else {
                SHORT.fetch_add(1, Relaxed);
                return None;
            };
            self.blocks.push(block);
            self.used = 0;
        }
        let slot = self.blocks.last()? * BLOCK + self.used;
        self.used += 1;
        // SAFETY: an open list; a live query heap of BLOCKS * BLOCK stamps.
        unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot) };
        Some(slot)
    }

    /// From here on `list` does `cat` (with program `key`, 0 for none, whose
    /// [`Prog`] `prog` gives).
    fn mark(&mut self, list: &ID3D12GraphicsCommandList, cat: Cat, key: usize, prog: impl FnOnce() -> Prog) {
        if self.now == Some((cat, key)) {
            return;
        }
        let Some(s) = stamps() else { return };
        let Some(slot) = self.stamp(s, list) else { return };
        let prog = if key != 0 { prog() } else { Prog::default() };
        self.marks.push(Mark { slot, cat, prog });
        self.now = Some((cat, key));
    }

    /// The close of `list`: the last stamp, every block resolved; read
    /// [`LATE`] frames from now.
    fn close(mut self, list: &ID3D12GraphicsCommandList) {
        if self.marks.is_empty() {
            return;
        }
        let Some(s) = stamps() else { return };
        let Some(end) = self.stamp(s, list) else { return };
        self.end = Some(end);
        let n = self.blocks.len();
        for (i, &block) in self.blocks.iter().enumerate() {
            let count = if i + 1 == n { self.used } else { BLOCK };
            // SAFETY: an open list; the heap and the buffer live for the
            // process; the block's stamps are this list's. The buffer is in
            // its common state between submissions; a resolve promotes it.
            unsafe {
                list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, block * BLOCK, count, &s.back, 8 * u64::from(block * BLOCK))
            };
        }
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), self));
    }
}

/// Lists closed and not read yet, with the frame of their close.
static PENDING: Mutex<VecDeque<(u64, Rec)>> = Mutex::new(VecDeque::new());

/// A list of ours just reset (a direct or compute list): its first stamp, `cat`
/// from there. `None` while off.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, cat: Cat) -> Option<Rec> {
    if !on() {
        return None;
    }
    // (A copy list's stamps need a heap of another type: not stamped.)
    // SAFETY: a plain query of a live list.
    let kind = unsafe { list.GetType() };
    if kind != D3D12_COMMAND_LIST_TYPE_DIRECT && kind != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return None;
    }
    let mut rec = Rec::default();
    rec.mark(list, cat, 0, Prog::default);
    Some(rec)
}

/// From here on the list of `rec` does `cat`.
pub(crate) fn to(rec: &mut Option<Rec>, list: &ID3D12GraphicsCommandList, cat: Cat) {
    if let Some(rec) = rec.as_mut() {
        rec.mark(list, cat, 0, Prog::default);
    }
}

/// The list of `rec` closes now.
pub(crate) fn end(rec: Option<Rec>, list: &ID3D12GraphicsCommandList) {
    if let Some(rec) = rec {
        rec.close(list);
    }
}

impl crate::host::HostList {
    /// From here on the list does `cat`, work of ours.
    pub(crate) fn split(&self, cat: Cat) {
        if on() {
            self.split_mark(cat, 0, Prog::default);
        }
    }

    /// From here on the list runs the title's program of host pipeline `p`
    /// as `cat`.
    pub(crate) fn split_title(&self, cat: Cat, p: &crate::pipeline::host::HostPipeline) {
        if on() {
            self.split_mark(cat, std::ptr::from_ref(p) as usize, || Prog::of(p));
        }
    }

    /// As [`HostList::split_title`], the program known already.
    pub(crate) fn split_prog(&self, cat: Cat, prog: Prog) {
        if on() {
            self.split_mark(cat, (prog.hash as usize) | 1, || prog);
        }
    }

    fn split_mark(&self, cat: Cat, key: usize, prog: impl FnOnce() -> Prog) {
        let mut rec = self.split.lock().unwrap_or_else(|e| e.into_inner());
        rec.get_or_insert_with(Rec::default).mark(&self.list, cat, key, prog);
    }

    /// The list was just reset (`left_open`: it was not, it stayed open
    /// and empty as it was).
    pub(crate) fn split_begin(&self, left_open: bool) {
        if !on() {
            return;
        }
        let mut rec = self.split.lock().unwrap_or_else(|e| e.into_inner());
        if left_open && rec.is_some() {
            return;
        }
        let mut fresh = Rec::default();
        fresh.mark(&self.list, Cat::Other, 0, Prog::default);
        *rec = Some(fresh);
    }

    /// The list closes now; `untouched`: nothing it recorded does work.
    pub(crate) fn split_close(&self, untouched: impl FnOnce() -> bool) {
        if !on() {
            return;
        }
        let rec = self.split.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(rec) = rec {
            // A list with nothing in it but its first stamp is mostly one
            // that is closed and never run: not counted.
            if rec.marks.len() == 1 && rec.marks[0].cat == Cat::Other && untouched() {
                return;
            }
            rec.close(&self.list);
        }
    }
}

/// The title's ExecuteCommandLists was called on this thread.
pub(crate) fn title_submits() {
    if on() {
        SUBMITTER.store(crate::host::thread_id(), Relaxed);
    }
}

/// The title presents on this thread.
pub(crate) fn title_presents() {
    if on() {
        PRESENTER.store(crate::host::thread_id(), Relaxed);
    }
}

static SUBMITTER: AtomicU32 = AtomicU32::new(0);
static PRESENTER: AtomicU32 = AtomicU32::new(0);

/// Nanoseconds of our submissions' preparing (the submitting thread's
/// split, `crate::host`'s `SPLIT`), since the last line.
static PREPARING: AtomicU64 = AtomicU64::new(0);

/// The frame-rate line took `ns` of the submitting thread's split.
pub(crate) fn split(ns: &[u64; 16]) {
    if on() {
        let sum: u64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ns[i]).sum();
        PREPARING.fetch_add(sum, Relaxed);
    }
}

/// The card's clock (`crate::host`'s `CARD_CLOCK_US`, microseconds) since
/// the last line: nothing of ours queued on the card; of that, while the
/// thread holding the submission lock was working (the card waiting for the
/// CPU); that thread waiting for the card.
static CLOCK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The frame-rate line took `us` of the card's clock.
pub(crate) fn clock(us: [u64; 3]) {
    if on() {
        for (sum, n) in CLOCK.iter().zip(us) {
            sum.fetch_add(n, Relaxed);
        }
    }
}

/// What the frame under way has done so far, read and zeroed at each
/// present: changes of title memory's mapping, pages, copies.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Did {
    /// Changes of mapping (`crate::watch::title_memory_remapping`): count,
    /// nanoseconds waited for the mapping lock, nanoseconds it was held.
    Remaps,
    RemapWaitNs,
    RemapHeldNs,
    /// Physical pages the title's CPU calls mapped.
    Pages,
    /// The title's `CopyPageMappingsBatchX` (the card's page tables): calls,
    /// pages, nanoseconds in the call.
    GpuRemaps,
    GpuPages,
    GpuRemapNs,
    /// Title memory copied by the submitting thread: microseconds, bytes.
    CopyUs,
    CopyBytes,
    /// Texture refreshes: microseconds, bytes.
    TextureUs,
    TextureBytes,
    /// The submitting thread's planning of steps done on the card
    /// (`crate::host::card_steps`), nanoseconds by part: what is in the way
    /// (the flights' writes against the lists' reads), choosing the steps,
    /// the fills shown a placed copy, where each step's bytes are, the list,
    /// the descriptor slots; and the steps taken.
    StepsWayNs,
    StepsChooseNs,
    StepsShownNs,
    StepsHoldersNs,
    StepsListNs,
    StepsSlotsNs,
    Steps,
    /// Copies in the card's memory before a submission (`card_before`),
    /// nanoseconds: what changed gathered, the sends up recorded (with their
    /// CPU copies), the hash passes recorded.
    CardDirtyNs,
    CardSendNs,
    CardHashNs,
    /// Our passes over copies in the card's memory: hash passes after
    /// sends and the pieces (64 KiB) they hashed; compare passes and theirs.
    HashPasses,
    HashPieces,
    ComparePasses,
    ComparePieces,
}

const DIDS: usize = 25;

static DID: [AtomicU64; DIDS] = [const { AtomicU64::new(0) }; DIDS];

/// The frame under way did `n` more of `what`.
pub(crate) fn did(what: Did, n: u64) {
    if on() {
        DID[what as usize].fetch_add(n, Relaxed);
    }
}

/// Frames by what they did: how many, their milliseconds, and the sums.
#[derive(Default, Clone, Copy)]
struct Frames {
    n: u64,
    ms: f64,
    did: [u64; DIDS],
}

impl Frames {
    fn add(&mut self, ms: f64, did: &[u64; DIDS]) {
        self.n += 1;
        self.ms += ms;
        for (sum, &d) in self.did.iter_mut().zip(did) {
            *sum += d;
        }
    }

    /// Per frame: frame ms; remaps, lock waited and held ms; pages; the
    /// card's page tables: calls, pages, ms; copies ms and MB; texture
    /// refreshes ms and MB.
    fn text(&self) -> String {
        let n = self.n.max(1) as f64;
        let d = |w: Did| self.did[w as usize] as f64 / n;
        format!(
            "{:.0} ms: remaps {:.1} (lock waited {:.2} ms, held {:.2} ms), pages mapped {:.0}, card page-table calls {:.1} ({:.0} pages, \
             {:.2} ms), title memory copies {:.2} ms ({:.1} MB), texture refreshes {:.2} ms ({:.1} MB)",
            self.ms / n,
            d(Did::Remaps),
            d(Did::RemapWaitNs) / 1e6,
            d(Did::RemapHeldNs) / 1e6,
            d(Did::Pages),
            d(Did::GpuRemaps),
            d(Did::GpuPages),
            d(Did::GpuRemapNs) / 1e6,
            d(Did::CopyUs) / 1e3,
            d(Did::CopyBytes) / 1048576.0,
            d(Did::TextureUs) / 1e3,
            d(Did::TextureBytes) / 1048576.0,
        )
    }

    /// Per frame: the planning of steps done on the card by part, and the
    /// copies in the card's memory by part (ms).
    fn steps_text(&self) -> String {
        let n = self.n.max(1) as f64;
        let ms = |w: Did| self.did[w as usize] as f64 / 1e6 / n;
        format!(
            "card steps {:.0} a frame: in the way {:.2} ms, choosing {:.2}, placed {:.2}, holders {:.2}, the list {:.2}, slots {:.2}; \
             card copies: what changed {:.2} ms, sends up {:.2}, hash passes {:.2}; hash passes {:.0} a frame ({:.0} pieces), compare passes {:.0} \n             ({:.0} pieces)",
            self.did[Did::Steps as usize] as f64 / n,
            ms(Did::StepsWayNs),
            ms(Did::StepsChooseNs),
            ms(Did::StepsShownNs),
            ms(Did::StepsHoldersNs),
            ms(Did::StepsListNs),
            ms(Did::StepsSlotsNs),
            ms(Did::CardDirtyNs),
            ms(Did::CardSendNs),
            ms(Did::CardHashNs),
            self.did[Did::HashPasses as usize] as f64 / n,
            self.did[Did::HashPieces as usize] as f64 / n,
            self.did[Did::ComparePasses as usize] as f64 / n,
            self.did[Did::ComparePieces as usize] as f64 / n,
        )
    }
}

/// Times a part of the submitting thread's work: `t` is where it began;
/// adds the nanoseconds since to `what` and moves `t` on.
pub(crate) fn part(t: &mut Option<std::time::Instant>, what: Did) {
    if let Some(at) = t.as_mut() {
        let now = std::time::Instant::now();
        DID[what as usize].fetch_add((now - *at).as_nanos() as u64, Relaxed);
        *at = now;
    }
}

/// Where a timed part begins (`None` while off).
pub(crate) fn clock_start() -> Option<std::time::Instant> {
    on().then(std::time::Instant::now)
}

/// A frame over this long is a freeze (KLBF's).
const FREEZE_MS: f64 = 200.0;

/// What a line adds up.
#[derive(Default)]
struct Window {
    /// The frame and the moment it began.
    since: Option<(u64, std::time::Instant)>,
    ticks: [u64; KINDS],
    progs: HashMap<Prog, (u64, u64)>,
    /// The lists' spans on the card (first and last stamp).
    spans: Vec<(u64, u64)>,
    lists: u64,
    stamps: u64,
    lost: u64,
    /// The CPU's threads at the line before: id, 100 ns units.
    threads: HashMap<u32, u64>,
    /// The last present, and the frames since the line before: all, those
    /// over [`FREEZE_MS`], and the longest.
    presented: Option<std::time::Instant>,
    all: Frames,
    freezes: Frames,
    worst: Frames,
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// The card time of one list's stamps `ticks` (one a mark, then the close)
/// by mark: (kind, program, ticks). `None` if a stamp is missing or out of
/// order, or the list spans more than `most` ticks.
fn stretches(marks: &[(Cat, Prog)], ticks: &[u64], most: u64) -> Option<Vec<(Cat, Prog, u64)>> {
    if ticks.len() != marks.len() + 1 || ticks.contains(&0) {
        return None;
    }
    if ticks.windows(2).any(|w| w[1] < w[0]) || ticks[ticks.len() - 1] - ticks[0] > most {
        return None;
    }
    Some(marks.iter().zip(ticks.windows(2)).map(|(&(cat, prog), w)| (cat, prog, w[1] - w[0])).collect())
}

/// The ticks the union of `spans` covers.
fn union(spans: &mut [(u64, u64)]) -> u64 {
    spans.sort_unstable();
    let mut sum = 0;
    let mut open: Option<(u64, u64)> = None;
    for &(from, to) in spans.iter() {
        match open {
            Some((a, b)) if from <= b => open = Some((a, b.max(to))),
            _ => {
                if let Some((a, b)) = open {
                    sum += b - a;
                }
                open = Some((from, to));
            }
        }
    }
    if let Some((a, b)) = open {
        sum += b - a;
    }
    sum
}

/// Once a frame (at a present): reads the stamps of lists [`LATE`] frames
/// old and writes the line when a window is over.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    // This frame: its time from the present before, what it did.
    let did: [u64; DIDS] = std::array::from_fn(|i| DID[i].swap(0, Relaxed));
    {
        let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let w = window.get_or_insert_with(Window::default);
        let now = std::time::Instant::now();
        if let Some(before) = w.presented.replace(now) {
            let ms = (now - before).as_secs_f64() * 1000.0;
            w.all.add(ms, &did);
            if ms > FREEZE_MS {
                w.freezes.add(ms, &did);
            }
            if ms > w.worst.ms {
                w.worst = Frames::default();
                w.worst.add(ms, &did);
            }
        }
    }
    let Some(s) = stamps() else { return };
    let frame = crate::frame::current();
    let ready: Vec<Rec> = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let mut ready = Vec::new();
        while pending.front().is_some_and(|&(at, _)| at + LATE <= frame) {
            if let Some((_, rec)) = pending.pop_front() {
                ready.push(rec);
            }
        }
        ready
    };
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = window.get_or_insert_with(Window::default);
    for rec in ready {
        let slots: Vec<u32> = rec.marks.iter().map(|m| m.slot).chain(rec.end).collect();
        // SAFETY: the mapping holds a tick count a stamp; these are this
        // list's, which ran LATE frames ago (or never: zeros).
        let ticks: Vec<u64> = slots
            .iter()
            .map(|&slot| unsafe {
                let p = (s.data as *mut u64).add(slot as usize);
                let t = p.read_volatile();
                p.write_volatile(0);
                t
            })
            .collect();
        let marks: Vec<(Cat, Prog)> = rec.marks.iter().map(|m| (m.cat, m.prog)).collect();
        let Some(parts) = stretches(&marks, &ticks, (s.ticks_per_ms * 2000.0) as u64) else {
            w.lost += 1;
            continue;
        };
        for (cat, prog, t) in parts {
            w.ticks[cat as usize] += t;
            if prog.stage != 0 {
                let e = w.progs.entry(prog).or_default();
                e.0 += t;
                e.1 += 1;
            }
        }
        w.spans.push((ticks[0], ticks[ticks.len() - 1]));
        w.lists += 1;
        w.stamps += ticks.len() as u64;
    }
    let now = std::time::Instant::now();
    let Some((since, at)) = w.since else {
        w.since = Some((frame, now));
        w.threads = threads().into_iter().map(|(id, units, _)| (id, units)).collect();
        return;
    };
    if frame < since + every() {
        return;
    }
    line(w, s, frame - since, (now - at).as_secs_f64() * 1000.0);
    let threads = std::mem::take(&mut w.threads);
    *w = Window { since: Some((frame, now)), threads, presented: w.presented, ..Window::default() };
}

/// The process's threads now: id, user + kernel 100 ns units, name.
fn threads() -> Vec<(u32, u64, String)> {
    crate::threadline::times()
}

/// The thread groups of the CPU part: by name, and the title's submitting
/// and presenting threads by id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Group {
    Submit,
    Lists,
    Ours,
    Title,
}

fn group(name: &str) -> Group {
    if name == "victory-submit" {
        Group::Submit
    } else if name.starts_with("victory-list-") {
        Group::Lists
    } else if name.starts_with("victory-")
        || name.starts_with("uploads ahead")
        || name.starts_with("mapping ")
        || name.starts_with("dstorage ")
        || name.starts_with("klbf-")
    {
        Group::Ours
    } else {
        Group::Title
    }
}

fn line(w: &mut Window, s: &Stamps, frames: u64, wall_ms: f64) {
    let frames = frames.max(1) as f64;
    let ms = |t: u64| t as f64 / s.ticks_per_ms / frames;
    let frame_ms = wall_ms / frames;
    let listed: u64 = w.ticks.iter().sum();
    let busy = union(&mut w.spans);
    // The card's time between the first stamped list and the last one's
    // end with none of them running: the card waiting (for us, or for the
    // title's next submission) or running lists that are not stamped.
    let reach = w.spans.first().map(|f| f.0).zip(w.spans.iter().map(|s| s.1).max()).map_or(0, |(a, b)| b.saturating_sub(a));
    let gaps = reach.saturating_sub(busy);
    let title: u64 = w.ticks[..TITLE].iter().sum();
    let ours: u64 = w.ticks[TITLE..].iter().sum();
    let kinds = |range: std::ops::Range<usize>| -> String {
        range.map(|k| format!("{} {:.2}", NAMES[k], ms(w.ticks[k]))).collect::<Vec<_>>().join(", ")
    };
    let mut progs: Vec<(&Prog, &(u64, u64))> = w.progs.iter().collect();
    progs.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.hash.cmp(&b.0.hash)));
    let top: Vec<String> = progs
        .iter()
        .take(top_n())
        .enumerate()
        .map(|(i, &(p, &(t, n)))| format!("{}) {} {:.2} ms ({:.1} stretches)", i + 1, p.text(), ms(t), n as f64 / frames))
        .collect();
    // The CPU: each thread's time since the line before, by group.
    let now = threads();
    let units: Vec<(u32, u64, &str)> = now
        .iter()
        .map(|(id, u, name)| (*id, u.saturating_sub(w.threads.get(id).copied().unwrap_or(0)), name.as_str()))
        .filter(|t| t.1 > 0)
        .collect();
    w.threads = now.iter().map(|(id, u, _)| (*id, *u)).collect();
    let cpu = |u: u64| u as f64 / 1e4 / frames;
    let (submitter, presenter) = (SUBMITTER.load(Relaxed), PRESENTER.load(Relaxed));
    let mut by = [0u64; 4];
    let mut counted = [0u32; 4];
    let mut title_top: Vec<(u32, u64, &str)> = Vec::new();
    for &(id, u, name) in &units {
        let g = group(name);
        by[g as usize] += u;
        counted[g as usize] += 1;
        if g == Group::Title {
            title_top.push((id, u, name));
        }
    }
    title_top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let of = |id: u32| units.iter().find(|t| t.0 == id).map_or(0.0, |t| cpu(t.1));
    let all: u64 = units.iter().map(|t| t.1).sum();
    let named: Vec<String> = title_top
        .iter()
        .take(4)
        .map(|&(id, u, name)| {
            let role = if id == submitter {
                " (submits)"
            } else if id == presenter {
                " (presents)"
            } else {
                ""
            };
            format!("#{id}{role} {name} {:.1}", cpu(u))
        })
        .collect();
    // The busiest threads of all, by name: ms a frame and share of a core.
    let mut busiest: Vec<&(u32, u64, &str)> = units.iter().collect();
    busiest.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let busiest: Vec<String> = busiest
        .iter()
        .take(8)
        .map(|&&(id, u, name)| {
            let role = if id == submitter {
                " (title submits)"
            } else if id == presenter {
                " (title presents)"
            } else {
                ""
            };
            format!("{name} #{id}{role} {:.1} ({:.0} %)", cpu(u), u as f64 / 1e4 * 100.0 / wall_ms.max(1e-9))
        })
        .collect();
    let preparing = PREPARING.swap(0, Relaxed) as f64 / 1e6 / frames;
    let [idle, behind, stood] = std::array::from_fn(|i| CLOCK[i].swap(0, Relaxed) as f64 / 1e3 / frames);
    tracing::warn!(
        target: "framesplit",
        "frame split: {:.0} frames, {frame_ms:.2} ms a frame ({:.2} fps); card per frame: busy {:.2} ms, idle or not stamped {:.2} ms \
         (gaps between stamped lists {:.2}; stamped {:.2}, overlap {:.2}); card clock per frame: nothing of ours queued {idle:.2} ms, \
         {behind:.2} of it while our submitting thread worked, that thread waiting for the card {stood:.2}; title {:.2} ms: {}; ours \
         {:.2} ms: {}; lists {:.1} a frame, stamps {:.0} a frame, lists lost {}, stamps short {}; top programs: {}; CPU ms per frame: \
         process {:.1} ({:.2} cores), submission preparing {preparing:.2}, title's submitting thread #{submitter} {:.2}, presenting \
         thread #{presenter} {:.2}, list workers {:.2} ({} threads), victory-submit {:.2}, other ours {:.2} ({} threads), title and \
         driver threads {:.2} ({} threads; top: {}); busiest threads (ms a frame, % of a core): {}; {}; frames: all {} {}; over 200 ms {} \
         {}; longest {}",
        frames,
        1000.0 / frame_ms.max(1e-9),
        ms(busy),
        (frame_ms - ms(busy)).max(0.0),
        ms(gaps),
        ms(listed),
        (ms(listed) - ms(busy)).max(0.0),
        ms(title),
        kinds(0..TITLE),
        ms(ours),
        kinds(TITLE..KINDS),
        w.lists as f64 / frames,
        w.stamps as f64 / frames,
        w.lost,
        SHORT.swap(0, Relaxed),
        if top.is_empty() { "none".to_string() } else { top.join(", ") },
        cpu(all),
        cpu(all) / frame_ms.max(1e-9),
        of(submitter),
        of(presenter),
        cpu(by[Group::Lists as usize]),
        counted[Group::Lists as usize],
        cpu(by[Group::Submit as usize]),
        cpu(by[Group::Ours as usize]),
        counted[Group::Ours as usize],
        cpu(by[Group::Title as usize]),
        counted[Group::Title as usize],
        if named.is_empty() { "none".to_string() } else { named.join(", ") },
        busiest.join(", "),
        w.all.steps_text(),
        w.all.n,
        w.all.text(),
        w.freezes.n,
        if w.freezes.n > 0 { w.freezes.text() } else { "none".to_string() },
        if w.worst.n > 0 { w.worst.text() } else { "none".to_string() },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_read_as_a_count_of_at_least_ten() {
        assert_eq!(parse_every(None), 300);
        assert_eq!(parse_every(Some("600")), 600);
        assert_eq!(parse_every(Some("3")), 10);
        assert_eq!(parse_every(Some("x")), 300);
    }

    #[test]
    fn each_stretch_is_its_marks_until_the_next_stamp() {
        let p = Prog { hash: 0xabc, stage: b'p' };
        let marks = [(Cat::Other, Prog::default()), (Cat::Draw, p), (Cat::Up, Prog::default())];
        let parts = stretches(&marks, &[100, 110, 160, 175], 1000).unwrap();
        assert_eq!(parts, vec![(Cat::Other, Prog::default(), 10), (Cat::Draw, p, 50), (Cat::Up, Prog::default(), 15)]);
    }

    #[test]
    fn a_list_with_a_missing_or_backward_stamp_is_lost() {
        let marks = [(Cat::Draw, Prog::default())];
        assert!(stretches(&marks, &[0, 10], 1000).is_none());
        assert!(stretches(&marks, &[20, 10], 1000).is_none());
        assert!(stretches(&marks, &[10], 1000).is_none());
        assert!(stretches(&marks, &[10, 5000], 1000).is_none());
    }

    #[test]
    fn the_card_is_busy_for_the_union_of_the_spans() {
        assert_eq!(union(&mut []), 0);
        assert_eq!(union(&mut [(10, 20), (15, 30), (40, 50)]), 30);
        assert_eq!(union(&mut [(40, 50), (10, 20), (20, 25)]), 25);
        assert_eq!(union(&mut [(10, 100), (20, 30)]), 90);
    }

    #[test]
    fn threads_group_by_name() {
        assert_eq!(group("victory-submit"), Group::Submit);
        assert_eq!(group("victory-list-3"), Group::Lists);
        assert_eq!(group("victory-wide-0"), Group::Ours);
        assert_eq!(group("mapping 2"), Group::Ours);
        assert_eq!(group("?"), Group::Title);
        assert_eq!(group("0x7ff6e0000000+0x1234"), Group::Title);
    }

    #[test]
    fn a_program_reads_as_its_stage_and_hash() {
        assert_eq!(Prog { hash: 0xa467d848ace5810d, stage: b'p' }.text(), "ps a467d848ace5810d");
        assert_eq!(Prog { hash: 1, stage: b'c' }.text(), "cs 0000000000000001");
    }
}
