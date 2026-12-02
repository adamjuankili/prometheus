//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ahead;
#[cfg(windows)]
mod alias_rt;
#[cfg(windows)]
mod backing;
#[cfg(windows)]
mod classes;
#[cfg(windows)]
pub use classes::title_memory_class;
/// Whether title memory `[at, at + len)` lies in one reservation the title
/// asked for without CPU access (EXP-0125).
#[cfg(windows)]
pub fn title_memory_gpu_only(at: usize, len: usize) -> bool {
    classes::gpu_only(at, len)
}
#[cfg(windows)]
mod rebar;
#[cfg(windows)]
mod lazyback;
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
mod dropstats;
#[cfg(windows)]
pub mod dxr;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod gpudetile;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod hlsl;
/// Native hardware ray tracing by candidate injection (`VICTORY_HWRT*`).
mod hwrt;
mod mesh_rest;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
/// The process heap: the system's, or mimalloc with `VICTORY_PORT_HEAP=1`.
#[cfg(windows)]
mod port_heap;
/// KLBF Lab Bench BM-v1 (`KLBF_BENCH=bm-v1`; inert otherwise), the klbf-lab v26.11.15 file.
#[cfg(windows)]
pub mod klbf_bench;
/// What the bench reads of this tree: drop counts, ray tracing, upscaler, frame generation.
#[cfg(windows)]
mod klbf_tree;
/// The bench's memory trend (klbf-lab v26.11.15), fed by the bench's thread only.
#[cfg(windows)]
mod memtrend;
/// What the bench draws its card and label with.
#[cfg(windows)]
mod pixels;
/// What the KLBF bench of klbf-lab (v26.11.15) expects beside it.
#[cfg(windows)]
pub(crate) mod shell {
    /// The window title with "<sep>compiling N shaders" after it while pipelines are being made.
    pub(crate) fn compiling(text: String, sep: &str, making: u64) -> String {
        match making {
            0 => text,
            1 => format!("{text}{sep}compiling 1 shader"),
            n => format!("{text}{sep}compiling {n} shaders"),
        }
    }
}
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
/// Where the title waits while it shows nothing, and which submission the
/// line stands at (`VICTORY_PAUSE_REPORT`, `VICTORY_STALL_REPORT`; off).
pub mod pause;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod save_share;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
mod sampled;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod memline;
/// The memory census by owner (`VICTORY_MEM_CENSUS`, EXP-0127).
#[cfg(windows)]
mod memcensus;
#[cfg(windows)]
mod native;
#[cfg(windows)]
mod nativewin;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod snap;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
mod pix;
#[cfg(windows)]
pub mod streamline;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod threadline;
#[cfg(windows)]
mod framesplit;
/// `VICTORY_FRAME_SPLIT` (EXP-0123): a call of the title's mapped `pages` physical pages
/// (counted for the frame under way).
#[cfg(windows)]
pub fn frame_split_pages(pages: usize) {
    framesplit::did(framesplit::Did::Pages, pages as u64);
}
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;
pub use host::log_defrag_counters;
/// The counts of work not run since the start (`dropstats`, EXP-0040), logged once at the title's end.
pub use dropstats::at_exit as log_drop_stats;
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;
/// The title's `XMemAllocDefault` blocks, for the memory census (EXP-0127).
#[cfg(windows)]
pub use memcensus::title_heap as census_title_heap;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// For a run of the title, not for the tools: the process on the cores with the larger
/// last-level cache, where a processor has them on one half (`VICTORY_CACHE_CORES`).
#[cfg(windows)]
pub fn place_process() {
    cores::place_process();
}

/// For a thread of another crate below the frame's in priority (DirectStorage's): on the
/// half the process was not placed on ([`place_process`]); nothing where it was not.
#[cfg(windows)]
pub fn keep_off_the_frames_cores(what: &str) {
    cores::keep_off_the_frames_cores(what);
}

/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    #[cfg(windows)]
    {
        cores::off_the_frames_cores()
    }
    #[cfg(not(windows))]
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Tests of what keeps track of title memory (the guards and their bits, the
/// views of physical pages, the write-watch journal, host copies found by
/// address) share that state, which is the process's, one title's: those
/// tests run one at a time ([`test_serial`]). Run side by side, one test's
/// notes of an address (or a range it opens, or an asking it holds) met
/// another's view or copy at the same or a reused address: the full suite
/// failed in 4 of 20 runs before any of the submit-thread work, in tests of
/// `watch` and of `descriptor::host` that pass alone.
#[cfg(test)]
pub(crate) struct TestSerial(#[allow(dead_code)] Option<std::sync::MutexGuard<'static, ()>>);

#[cfg(test)]
thread_local! {
    /// This thread holds the lock of [`test_serial`] (a test that runs
    /// others in it holds it once).
    static TEST_SERIAL_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Until dropped, no other test that takes it runs (see [`TestSerial`]).
#[cfg(test)]
pub(crate) fn test_serial() -> TestSerial {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if TEST_SERIAL_HELD.get() {
        return TestSerial(None);
    }
    // (A test that failed holding it poisoned it: the next goes on.)
    let held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    TEST_SERIAL_HELD.set(true);
    TestSerial(Some(held))
}

#[cfg(test)]
impl Drop for TestSerial {
    fn drop(&mut self) {
        if self.0.is_some() {
            TEST_SERIAL_HELD.set(false);
        }
    }
}

/// For tests: `len` bytes (rounded up to 64 KiB), zeroed and read-write, at
/// addresses no other test has had or will have: taken in turn from one
/// reservation the process keeps. What keeps track of title memory by address
/// (host copies, guards) outlives a test's own memory, and memory one test
/// frees is the next one's at the same address, which running them one at a
/// time ([`TestSerial`]) does not help with.
#[cfg(all(test, windows))]
pub(crate) fn test_fresh_memory(len: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc};
    const ROOM: usize = 1 << 30;
    static NEXT: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));
    let len = len.max(1).next_multiple_of(64 << 10);
    let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
    if next.0 == 0 {
        // SAFETY: a reservation of our own, kept for the process.
        next.0 = unsafe { VirtualAlloc(std::ptr::null(), ROOM, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(next.0, 0, "no room for test memory");
    }
    assert!(next.1 + len <= ROOM, "test memory used up");
    let at = next.0 + next.1;
    next.1 += len;
    // SAFETY: a part of that reservation, given out once.
    let made = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_eq!(made, at, "test memory not committed");
    at
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use shadow::{title_memory_gpu_readonly, title_memory_gpu_writable, title_memory_write_combined};
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_freed, title_memory_made_real,
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_splitting, title_memory_unmapping,
    title_memory_written, use_lazy_views, use_soft_views, writing as kernel_will_write,
};
