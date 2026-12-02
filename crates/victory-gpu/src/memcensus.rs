//! The memory census (EXP-0127): who holds the process's commit, the PC's
//! memory the card uses and the card's own, by owner, in release builds.
//! `VICTORY_MEM_CENSUS=1` (or a number of seconds, 5 at least): two warn
//! lines every 10 s (or that many), off unless set.
//!
//! - **Owners** (every line): the process's private bytes and working set,
//!   the card's two memory groups, then each owner of ours that keeps a
//!   count: D3D12 buffers of ours alive by the place they were made
//!   ([`track`]: a release notice on each counts them out again), the
//!   pool's blocks, host copies of title memory, texture staging, host lists
//!   (each holds two command allocators at most) and their scratch, the
//!   process heap's blocks that our code holds ([`heap_alloc`]), the title's
//!   blocks of `XMemAllocDefault` ([`title_heap`]), the pipeline table, the
//!   memory below 2^37 for shaders that read by address, and the ray-tracing
//!   mirror.
//! - **Map** (every third line, on a thread of its own: about half a second):
//!   the address space walked, committed bytes by kind and how much of each
//!   is in physical memory (one page of each 64 KiB asked); the host's
//!   private allocations by owner where a mapped buffer of ours lies in
//!   them, and the rest (the driver's and the runtime's: command memory,
//!   pipelines, descriptor heaps) grouped by size.
//!
//! The diagnostics build's memory map (`crate::copystat`) has the same walk;
//! bench builds have no copystat.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Milliseconds between lines: 0 for none.
fn every_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| every_of(std::env::var("VICTORY_MEM_CENSUS").ok().as_deref()))
}

fn every_of(value: Option<&str>) -> u64 {
    match value.map(str::trim).and_then(|v| v.parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(1) => 10_000,
        Some(s) => s.max(5) * 1000,
    }
}

/// Whether the census is kept.
pub(crate) fn on() -> bool {
    every_ms() != 0
}

/// Owners of D3D12 buffers of ours ([`track`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    /// `Host::upload_buffer_own`: staging, list scratch, upload memory (write-combined).
    Upload,
    /// `Host::writeback_upload_buffer`: CPU-cached upload memory.
    WriteBack,
    /// `Host::shared_buffer_own`: the PC's memory shaders read and write (host copies' CPU sides).
    Shared,
    /// `Host::read_back_buffer`.
    ReadBack,
    /// `Host::uav_buffer`: the card's own.
    Card,
    /// Cut from a block of upload memory (`crate::pool::cpu_buffer`).
    PoolUpload,
    /// Cut from a block of shared memory (`crate::pool::cpu_buffer`).
    PoolShared,
    /// The ray-tracing mirror's buffers on the card (`crate::hwrt`).
    Hwrt,
}

const OWNERS: usize = 8;
const NAMES: [&str; OWNERS] =
    ["upload", "write-back upload", "shared (PC)", "read-back", "card uav", "pool upload", "pool shared", "hwrt card"];

/// Per owner: buffers alive, their bytes.
static ALIVE: [[AtomicU64; 2]; OWNERS] = [const { [const { AtomicU64::new(0) }; 2] }; OWNERS];
/// Per owner: buffers made since the start, their bytes.
static MADE: [[AtomicU64; 2]; OWNERS] = [const { [const { AtomicU64::new(0) }; 2] }; OWNERS];
/// Mapped CPU addresses of buffers alive: owner and bytes (the map walk names
/// the allocations they lie in).
static TAGS: Mutex<BTreeMap<usize, (u8, u64)>> = Mutex::new(BTreeMap::new());

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    owner: u8,
    bytes: u64,
    at: usize,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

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
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            gone_now(gone.owner as usize, gone.bytes, gone.at);
        }
        left
    }
}

fn gone_now(owner: usize, bytes: u64, at: usize) {
    ALIVE[owner][0].fetch_sub(1, Relaxed);
    ALIVE[owner][1].fetch_sub(bytes, Relaxed);
    if at != 0 {
        let mut tags = TAGS.lock().unwrap_or_else(|e| e.into_inner());
        if tags.get(&at).is_some_and(|t| t.0 as usize == owner) {
            tags.remove(&at);
        }
    }
}

/// The census's private data key on a buffer.
const KEY: GUID = GUID::from_u128(0x5b1d_0127_3c4e_4a8f_9d21_6e0a_7c3f_e127);

/// `resource` of `bytes` was made for `owner`, mapped at `mapped` (null: not
/// mapped); counted alive until its last reference goes. Nothing without
/// the census.
pub(crate) fn track(resource: &ID3D12Resource, owner: Owner, bytes: u64, mapped: *mut u8) {
    if !on() {
        return;
    }
    let o = owner as usize;
    let at = mapped as usize;
    ALIVE[o][0].fetch_add(1, Relaxed);
    ALIVE[o][1].fetch_add(bytes, Relaxed);
    MADE[o][0].fetch_add(1, Relaxed);
    MADE[o][1].fetch_add(bytes, Relaxed);
    if at != 0 {
        TAGS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, (o as u8, bytes));
    }
    let made = Box::into_raw(Box::new(Notice { methods: &NOTICE.0, references: AtomicU32::new(1), owner: o as u8, bytes, at }));
    // SAFETY: a COM object of ours with one reference, which this drops at
    // the end; the resource takes its own.
    unsafe {
        let notice = IUnknown::from_raw(made.cast());
        if resource.SetPrivateDataInterface(&KEY, &notice).is_err() {
            // Not told when it goes: counted out now, so the count stays true
            // of what is told.
            drop(notice);
        }
    }
}

/// The process heap's blocks our code holds (`crate::port_heap`, with the
/// census): bytes, and bytes in blocks of [`BIG_BLOCK`] and more (the heap
/// makes each of those an allocation of its own, which the map shows among
/// "other private allocations"). Sets per thread, summed.
static HEAP: [[AtomicI64; 2]; 32] = [const { [const { AtomicI64::new(0) }; 2] }; 32];
const BIG_BLOCK: usize = 512 << 10;

#[inline]
fn bank() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local!(static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) });
    // (Asked by the allocator: nothing here allocates.)
    MINE.try_with(|mine| {
        if mine.get() == usize::MAX {
            mine.set(NEXT.fetch_add(1, Relaxed) % 32);
        }
        mine.get()
    })
    .unwrap_or(0)
}

/// A block of `size` bytes of the process heap was made (`made`) or given back.
#[inline]
pub(crate) fn heap_block(size: usize, made: bool) {
    let bank = &HEAP[bank()];
    let delta = if made { size as i64 } else { -(size as i64) };
    bank[0].fetch_add(delta, Relaxed);
    if size >= BIG_BLOCK {
        bank[1].fetch_add(delta, Relaxed);
        if made && size >= NAMED_BLOCK {
            name_big(size);
        }
    }
}

/// From this size on, where a block of ours is made is logged (the first
/// [`NAMED_MOST`]).
const NAMED_BLOCK: usize = 32 << 20;
const NAMED_MOST: u64 = 24;

thread_local! {
    /// Set while [`name_big`] logs: what it allocates is not named again.
    static NAMING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Logs where a heap block of ours of [`NAMED_BLOCK`] or more is made, with
/// a stack (the release build has its symbols in the pdb).
#[cold]
#[inline(never)]
fn name_big(size: usize) {
    static NAMED: AtomicU64 = AtomicU64::new(0);
    if NAMED.load(Relaxed) >= NAMED_MOST || NAMING.try_with(|n| n.replace(true)).unwrap_or(true) {
        return;
    }
    if NAMED.fetch_add(1, Relaxed) < NAMED_MOST {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        // Frames of our crates only, at most 12: the line stays short.
        let ours: Vec<&str> = trace
            .lines()
            .map(str::trim)
            .filter(|l| l.contains("victory") && !l.starts_with("at ") && !l.contains("memcensus") && !l.contains("port_heap"))
            .take(12)
            .collect();
        tracing::warn!("mem census: a heap block of ours of {} MB made at: {}", size >> 20, ours.join(" <- "));
    }
    let _ = NAMING.try_with(|n| n.set(false));
}

fn heap_bytes() -> [i64; 2] {
    let mut sum = [0i64; 2];
    for bank in &HEAP {
        sum[0] += bank[0].load(Relaxed);
        sum[1] += bank[1].load(Relaxed);
    }
    sum
}

/// The title's blocks of `XMemAllocDefault` alive (bytes; part of the heap
/// counted above, as the title's own memory on the console).
static TITLE_HEAP: [AtomicI64; 2] = [const { AtomicI64::new(0) }; 2];

/// `XMemAllocDefault` made (`delta` > 0) or freed a block of the host heap.
pub fn title_heap(delta: i64) {
    if !on() {
        return;
    }
    TITLE_HEAP[0].fetch_add(delta, Relaxed);
    if delta > 0 {
        TITLE_HEAP[1].fetch_add(1, Relaxed);
    }
}

/// Called once a second (`crate::host`'s sweep).
pub(crate) fn tick() {
    let every = every_ms();
    if every == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + every || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    owners_line();
    static LINES: AtomicU64 = AtomicU64::new(0);
    static WALKING: AtomicBool = AtomicBool::new(false);
    if LINES.fetch_add(1, Relaxed) % 3 == 0 && !WALKING.swap(true, Relaxed) {
        let walk = std::thread::Builder::new().name("victory-mem-census".into()).spawn(|| {
            map_line();
            WALKING.store(false, Relaxed);
        });
        if walk.is_err() {
            WALKING.store(false, Relaxed);
        }
    }
}

fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

fn mbi(bytes: i64) -> i64 {
    bytes / (1 << 20)
}

/// The process's private bytes, working set, private working set and the
/// commit of shared memory it maps (sections: the title's page pool and its
/// views); the PC's commit left.
fn process() -> [u64; 5] {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX2};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the calls fill in, our own process.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX2 = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb);
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut m);
        [c.PagefileUsage as u64, c.WorkingSetSize as u64, c.PrivateWorkingSetSize as u64, c.SharedCommitUsage, m.ullAvailPageFile]
    }
}

fn owners_line() {
    let [private, working, private_working, shared_commit, commit_left] = process();
    let groups = crate::host::host().and_then(|h| h.video_memory_groups()).unwrap_or_default();
    let ours: Vec<String> = (0..OWNERS)
        .filter(|&o| MADE[o][0].load(Relaxed) > 0)
        .map(|o| {
            format!(
                "{} {} {} MB (made {} {} MB)",
                NAMES[o],
                ALIVE[o][0].load(Relaxed),
                mb(ALIVE[o][1].load(Relaxed)),
                MADE[o][0].load(Relaxed),
                mb(MADE[o][1].load(Relaxed))
            )
        })
        .collect();
    let pool = crate::pool::census();
    let copies = crate::shadow::memory();
    let (direct, direct_bytes) = crate::shadow::direct_copies();
    let staging = crate::texture::memory();
    let alive: Vec<u64> = crate::host::ALIVE.iter().map(|a| a.load(Relaxed)).collect();
    let lists: Vec<u64> = crate::host::LISTS.iter().map(|l| l.load(Relaxed)).collect();
    let trims: Vec<u64> = crate::host::ALLOCATOR_TRIMS.iter().map(|t| t.load(Relaxed)).collect();
    let (idle, idle_bytes) = crate::list::idle_lists();
    let affine = crate::list::AFFINE_TAKES.each_ref().map(|a| a.load(Relaxed));
    let heap = heap_bytes();
    // (Only where the runtime tells of the title's default blocks.)
    let title = match TITLE_HEAP[1].load(Relaxed) {
        0 => String::new(),
        made => format!(", of them the title's XMemAllocDefault {} MB ({made} made)", mbi(TITLE_HEAP[0].load(Relaxed))),
    };
    let kept = crate::pipeline::kept();
    let low = crate::upload::reserved_bytes();
    let (arena_card, arena_pc, _) = crate::shadow::arena_bytes();
    let rt = crate::hwrt::host::held().unwrap_or_default();
    // The card by what keeps a count: host textures (the pooled ones lie in
    // the texture blocks), copies of title buffers and windows on the card
    // (with the arenas), our unordered-access buffers and the mirror's. The
    // rest of what the card's group says is in use is what keeps none: the
    // texture blocks' free room, render targets of the swap chain, the
    // driver's own (shader scratch: a program whose threads each reserve
    // kilobytes takes that for every thread the card can hold), descriptor
    // heaps, query heaps.
    let textures = crate::resource::HOST_TEXTURES.each_ref().map(|t| t.load(Relaxed));
    let span = crate::shadow::live_span_bytes();
    let counted = textures[1] + span + ALIVE[Owner::Card as usize][1].load(Relaxed) + ALIVE[Owner::Hwrt as usize][1].load(Relaxed);
    let card_rest = groups[0][1] as i64 - counted as i64;
    tracing::warn!(
        "mem census (EXP-0127): private {} MB, working set {} MB (private {} MB), shared commit mapped {} MB, PC commit left {} MB; card {} of {} MB, PC memory the card uses {} of {} MB; \
         D3D12 buffers of ours alive: {}; pool blocks (free in them): textures {} ({}) MB, staging {} ({}) MB, upload {} ({}) MB, shared {} ({}) MB; \
         host copies {} {} MB (windows {} {} MB, card only {} {} MB); texture staging {} {} MB; \
         host lists alive {} (preludes alive {}, idle {} keeping {} MB, made {}, never reset {}, allocators renewed {} + {}, idle lists trimmed {}, taken back by their title list {} / by another {}); \
         list scratch chunks {} {} MB (spare {} {} MB), list upload buffers {} {} MB; \
         heap blocks of ours {} MB ({} MB in blocks of 512 KiB and more){}; \
         pipeline table {} containers {} MB, {} translations {} MB, library file {} MB, host pipelines made {} loaded {}; \
         memory below 2^37 for shaders by address {} MB (arenas card {} MB, PC {} MB); hwrt mirror {} BLAS {} TLAS {} MB;          the card by count: host textures {} {} MB, buffer copies and windows on the card {} MB, our card buffers {} MB, hwrt {} MB; in use and counted by none {} MB",
        mb(private),
        mb(working),
        mb(private_working),
        mb(shared_commit),
        mb(commit_left),
        mb(groups[0][1]),
        mb(groups[0][0]),
        mb(groups[1][1]),
        mb(groups[1][0]),
        if ours.is_empty() { "none".to_string() } else { ours.join(", ") },
        mb(pool[0]),
        mb(pool[4]),
        mb(pool[1]),
        mb(pool[5]),
        mb(pool[2]),
        mb(pool[6]),
        mb(pool[3]),
        mb(pool[7]),
        copies[0],
        mb(copies[1]),
        copies[2],
        mb(copies[3]),
        direct,
        mb(direct_bytes),
        staging[0],
        mb(staging[1]),
        alive[0],
        crate::host::PRELUDES_ALIVE.load(Relaxed),
        idle,
        mb(idle_bytes),
        lists[0],
        lists[3],
        trims[0],
        trims[1],
        crate::list::TRIMMED_LISTS.load(Relaxed),
        affine[0],
        affine[1],
        alive[1],
        mb(alive[2]),
        alive[3],
        mb(alive[4]),
        alive[6],
        mb(alive[7]),
        mbi(heap[0]),
        mbi(heap[1]),
        title,
        kept[0],
        mb(kept[1]),
        kept[2],
        mb(kept[3]),
        mb(kept[4]),
        crate::pipeline::made(),
        crate::pipeline::loaded(),
        mb(low),
        mb(arena_card),
        mb(arena_pc),
        rt[0],
        rt[1],
        mb(rt[2]),
        textures[0],
        mb(textures[1]),
        mb(span),
        mb(ALIVE[Owner::Card as usize][1].load(Relaxed)),
        mb(ALIVE[Owner::Hwrt as usize][1].load(Relaxed)),
        mbi(card_rest),
    );
}

/// Kinds of committed memory in the map.
const KINDS: [&str; 10] = [
    "title private (console addresses)",
    "title views (mapped, console addresses)",
    "title page pool (mapped, 1 GB and more)",
    "process heap segments",
    "4 MiB allocations",
    "write-combined private",
    "other private 1 MB and more",
    "other private under 1 MB",
    "mapped at host addresses (files, shared sections)",
    "images",
];

/// The kind of a committed region: allocation base, its whole size, type,
/// protection.
fn kind_of(base: usize, whole: usize, ty: u32, protect: u32) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED, PAGE_WRITECOMBINE};
    /// Console addresses lie below this.
    const HOST: usize = 1 << 40;
    let console = base < HOST;
    if ty == MEM_IMAGE {
        9
    } else if ty == MEM_MAPPED {
        match (console, whole >= 1 << 30) {
            (false, _) => 8,
            (true, true) => 2,
            (true, false) => 1,
        }
    } else if console {
        0
    } else if whole == 0xfd_0000 {
        3
    } else if whole == 4 << 20 {
        4
    } else if protect & PAGE_WRITECOMBINE != 0 {
        5
    } else if whole >= 1 << 20 {
        6
    } else {
        7
    }
}

/// Asks which pages of `asked` are in physical memory and adds the bytes each
/// stands for to its slot of `present`.
fn in_memory(asked: &mut Vec<[usize; 2]>, stands: &mut Vec<(usize, u64)>, present: &mut [u64]) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: our own process; `asked` holds that many entries of two words.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32) } != 0;
    if ok {
        for (a, &(slot, bytes)) in asked.iter().zip(stands.iter()) {
            if a[1] & 1 != 0 {
                present[slot] += bytes;
            }
        }
    }
    asked.clear();
    stands.clear();
}

/// Walks the address space and logs the map line.
fn map_line() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let started = std::time::Instant::now();
    // Allocation base, start, bytes, committed, type, protection.
    type Region = (usize, usize, usize, bool, u32, u32);
    let mut regions: Vec<Region> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push((m.AllocationBase as usize, m.BaseAddress as usize, m.RegionSize, m.State == MEM_COMMIT, m.Type, m.Protect));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    let mut whole: HashMap<usize, usize> = HashMap::new();
    for r in &regions {
        *whole.entry(r.0).or_default() += r.2;
    }
    // Owner of each allocation that holds a mapped buffer of ours.
    let owner_of: HashMap<usize, u8> = {
        let tags = TAGS.lock().unwrap_or_else(|e| e.into_inner());
        whole
            .iter()
            .filter_map(|(&base, &size)| tags.range(base..base + size).next().map(|(_, t)| (base, t.0)))
            .collect()
    };
    // Slots: kinds, then owners (host private, tagged).
    let mut committed = [0u64; KINDS.len() + OWNERS];
    let mut present = [0u64; KINDS.len() + OWNERS];
    // Untagged host allocations, private or mapped: (kind, whole size) -> (count, committed).
    let mut groups: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
    let mut counted: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let mut stands: Vec<(usize, u64)> = Vec::with_capacity(4096);
    const STEP: usize = 64 << 10;
    for r in regions.iter().filter(|r| r.3) {
        let size = whole.get(&r.0).copied().unwrap_or(0);
        let kind = kind_of(r.0, size, r.4, r.5);
        committed[kind] += r.2 as u64;
        let owner = owner_of.get(&r.0).map(|&o| KINDS.len() + o as usize);
        if let Some(slot) = owner {
            committed[slot] += r.2 as u64;
        } else if matches!(kind, 3..=8) {
            let g = groups.entry((kind, size)).or_default();
            if counted.insert(r.0) {
                g.0 += 1;
            }
            g.1 += r.2 as u64;
        }
        let mut offset = 0;
        while offset < r.2 {
            let bytes = STEP.min(r.2 - offset) as u64;
            asked.push([r.1 + offset, 0]);
            stands.push((kind, bytes));
            if let Some(slot) = owner {
                asked.push([r.1 + offset, 0]);
                stands.push((slot, bytes));
            }
            if asked.len() >= 4094 {
                in_memory(&mut asked, &mut stands, &mut present);
            }
            offset += STEP;
        }
    }
    if !asked.is_empty() {
        in_memory(&mut asked, &mut stands, &mut present);
    }
    let kinds: Vec<String> = (0..KINDS.len())
        .filter(|&k| committed[k] > 0)
        .map(|k| format!("{} {} MB ({} in memory)", KINDS[k], mb(committed[k]), mb(present[k])))
        .collect();
    let owners: Vec<String> = (0..OWNERS)
        .filter(|&o| committed[KINDS.len() + o] > 0)
        .map(|o| format!("{} {} MB ({} in memory)", NAMES[o], mb(committed[KINDS.len() + o]), mb(present[KINDS.len() + o])))
        .collect();
    let mut groups: Vec<((usize, usize), (u64, u64))> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.1));
    // (kind letters: h heap segment, 4 a 4 MiB allocation, w write-combined, p other private, m mapped)
    let letter = |kind: usize| match kind {
        3 => "h",
        4 => "4",
        5 => "w",
        8 => "m",
        _ => "p",
    };
    let biggest: Vec<String> = groups
        .iter()
        .take(20)
        .map(|&((kind, size), (n, bytes))| format!("{n} of {:.2} MB {}: {} MB", size as f64 / (1 << 20) as f64, letter(kind), mb(bytes)))
        .collect();
    let rest: u64 = groups.iter().skip(20).map(|g| g.1.1).sum();
    tracing::warn!(
        "mem census map ({} regions, {} ms): {}; host allocations holding buffers of ours: {}; the others by size and kind (h heap segment, 4 a 4 MiB allocation, w write-combined, p other private, m mapped; no buffer of ours mapped in them: the driver's, the runtime's, the heap's big blocks), {} groups: {}; the rest {} MB",
        regions.len(),
        started.elapsed().as_millis(),
        kinds.join("; "),
        if owners.is_empty() { "none".to_string() } else { owners.join(", ") },
        groups.len(),
        biggest.join("; "),
        mb(rest),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_seconds() {
        assert_eq!(every_of(None), 0);
        assert_eq!(every_of(Some("0")), 0);
        assert_eq!(every_of(Some("1")), 10_000);
        assert_eq!(every_of(Some("3")), 5_000);
        assert_eq!(every_of(Some(" 30 ")), 30_000);
        assert_eq!(every_of(Some("x")), 0);
    }

    #[test]
    fn kinds_tell_title_memory_from_ours() {
        use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, PAGE_READWRITE, PAGE_WRITECOMBINE};
        assert_eq!(kind_of(0x10_0000_0000, 64 << 10, MEM_PRIVATE, PAGE_READWRITE), 0);
        assert_eq!(kind_of(0x10_0000_0000, 2 << 30, MEM_MAPPED, PAGE_READWRITE), 2);
        assert_eq!(kind_of(0x10_0000_0000, 64 << 10, MEM_MAPPED, PAGE_READWRITE), 1);
        let host = 0x7ff0_0000_0000;
        assert_eq!(kind_of(host, 0xfd_0000, MEM_PRIVATE, PAGE_READWRITE), 3);
        assert_eq!(kind_of(host, 4 << 20, MEM_PRIVATE, PAGE_READWRITE), 4);
        assert_eq!(kind_of(host, 64 << 20, MEM_PRIVATE, PAGE_READWRITE | PAGE_WRITECOMBINE), 5);
        assert_eq!(kind_of(host, 64 << 20, MEM_PRIVATE, PAGE_READWRITE), 6);
        assert_eq!(kind_of(host, 64 << 10, MEM_PRIVATE, PAGE_READWRITE), 7);
        assert_eq!(kind_of(host, 64 << 10, MEM_MAPPED, PAGE_READWRITE), 8);
        assert_eq!(kind_of(host, 64 << 10, MEM_IMAGE, PAGE_READWRITE), 9);
    }

    #[test]
    fn heap_counts_sum_over_threads() {
        let before = heap_bytes();
        heap_block(100, true);
        let t = std::thread::spawn(|| heap_block(100, false));
        t.join().unwrap();
        heap_block(1 << 20, true);
        heap_block(1 << 20, false);
        assert_eq!(heap_bytes(), before);
    }
}
