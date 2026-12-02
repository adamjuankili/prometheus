//! What this PC gives for card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`,
//! a resizable BAR), asked once at the first sweep with `VICTORY_REBAR_PROBE=1`
//! (off unless set), for EXP-0005: whether the title's write-combined class
//! could live in the card's memory with the CPU's mapping as the title's own
//! address. Everything is said at warn level, nothing is kept.
//!
//! Asked: whether the heaps are offered at all; where a mapping lands, and
//! whether it lies where the title's 40-bit graphics memory must
//! (`[4 GiB, 2^40)`); what the system says the mapping is; how fast the CPU
//! writes and reads it; whether write watching or a change of protection
//! takes on it (the layer finds the title's writes by both); and where a
//! new mapping lands while every free range above 2^40 is reserved for the
//! moment (another team's way of placing it, unverified on this PC).

use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::System::Memory as mem;

const MIB: usize = 1 << 20;
const K64: usize = 64 << 10;
/// Where the title's graphics memory without an address field must lie.
const LOW: usize = 1 << 32;
const HIGH: usize = 1 << 40;

fn asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REBAR_PROBE").is_some_and(|v| v == "1"))
}

/// Once a second (`crate::host`'s sweep): the probe, the first time.
pub(crate) fn tick() {
    if !asked() {
        return;
    }
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    probe();
}

fn in_window(at: usize, len: usize) -> bool {
    at >= LOW && at.saturating_add(len) <= HIGH
}

/// What the system says of the memory at `at`.
fn query(at: usize) -> String {
    // SAFETY: plain data the call fills in.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space.
    if unsafe { mem::VirtualQuery(at as *const std::ffi::c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>()) } == 0 {
        return "no answer".into();
    }
    let kind = match info.Type {
        mem::MEM_PRIVATE => "private",
        mem::MEM_MAPPED => "mapped",
        mem::MEM_IMAGE => "image",
        _ => "?",
    };
    format!(
        "state {:#x}, type {kind}, protection {:#x} (asked at allocation {:#x}), region {} KiB from {:p}, allocation from {:p}",
        info.State,
        info.Protect,
        info.AllocationProtect,
        info.RegionSize >> 10,
        info.BaseAddress,
        info.AllocationBase
    )
}

/// MB/s of `bytes` in `took`.
fn rate(bytes: usize, took: std::time::Duration) -> f64 {
    bytes as f64 / (1 << 20) as f64 / took.as_secs_f64().max(1e-9)
}

fn probe() {
    let Some(host) = crate::host::host() else {
        tracing::warn!("rebar probe (VICTORY_REBAR_PROBE): no host device");
        return;
    };
    if !host.mapped_card_memory() {
        tracing::warn!(
            "rebar probe (VICTORY_REBAR_PROBE): the system and driver offer no card memory the CPU maps (GPUUploadHeapSupported is false): \
             no zero-copy placement of write-combined title memory on this PC"
        );
        return;
    }
    let budget = host.video_memory().map(|[budget, used, ..]| (budget >> 20, used >> 20));
    const LEN: usize = 64 * MIB;
    let Some((buffer, data)) = host.mapped_card_buffer(LEN as u64, true) else {
        tracing::warn!(?budget, "rebar probe (VICTORY_REBAR_PROBE): offered, but a buffer of 64 MiB could not be made");
        return;
    };
    let at = data as usize;
    // The CPU's writes, twice (the first may take the pages' first touch).
    let mut writes = Vec::new();
    for value in [0x5au8, 0xa5] {
        let started = std::time::Instant::now();
        // SAFETY: the buffer's mapping, `LEN` bytes, ours alone.
        unsafe { std::ptr::write_bytes(data, value, LEN) };
        writes.push(rate(LEN, started.elapsed()));
    }
    // The CPU's reads: plain loads of 1 MiB, word by word.
    const READ: usize = MIB;
    let started = std::time::Instant::now();
    let mut sum = 0u64;
    for i in 0..READ / 8 {
        // SAFETY: inside the mapping; aligned words.
        sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(data.cast::<u64>().add(i)) });
    }
    let read = rate(READ, started.elapsed());
    let read_right = sum == (READ as u64 / 8).wrapping_mul(0xa5a5_a5a5_a5a5_a5a5);
    // Write watching: only memory made with it can be asked.
    let mut pages = [std::ptr::null_mut::<std::ffi::c_void>(); 16];
    let (mut count, mut granularity) = (pages.len(), 0u32);
    // SAFETY: room for `count` addresses.
    let watched = unsafe { mem::GetWriteWatch(0, data.cast(), K64, pages.as_mut_ptr(), &mut count, &mut granularity) } == 0;
    // A change of protection, and back.
    let mut old = 0u32;
    // SAFETY: our own mapping; set back at once, nothing else touches it.
    let protected = unsafe { mem::VirtualProtect(data.cast(), K64, mem::PAGE_READONLY, &mut old) } != 0;
    let restored = protected && {
        let mut was = 0u32;
        // SAFETY: as above.
        unsafe { mem::VirtualProtect(data.cast(), K64, old, &mut was) != 0 }
    };
    tracing::warn!(
        "rebar probe (VICTORY_REBAR_PROBE): card budget and use {budget:?} MB; a 64 MiB buffer is mapped at {at:#x} ({} the title's 40-bit window \
         [4 GiB, 2^40)); the system says: {}; CPU writes {:.0} then {:.0} MB/s, plain reads {:.1} MB/s ({}); write watching on it {}; \
         read-only protection {} (set back: {})",
        if in_window(at, LEN) { "inside" } else { "outside" },
        query(at),
        writes[0],
        writes[1],
        read,
        if read_right { "the bytes written" } else { "OTHER BYTES" },
        if watched { "answers" } else { "refused" },
        if protected { "taken" } else { "refused" },
        restored,
    );
    drop(buffer);
    placed_low(host);
}

/// A new mapping made while every free range from 2^40 to the top of the
/// address space is reserved: where does it land, and what did it take.
fn placed_low(host: &crate::host::Host) {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    // SAFETY: plain data the call fills in.
    let mut si: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: as above.
    unsafe { GetSystemInfo(&mut si) };
    let top = si.lpMaximumApplicationAddress as usize;
    let started = std::time::Instant::now();
    let mut blocks: Vec<usize> = Vec::new();
    let (mut blocked, mut here) = (0usize, HIGH);
    while here < top && blocks.len() < 1 << 16 {
        // SAFETY: plain data the call fills in.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { mem::VirtualQuery(here as *const std::ffi::c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (base, end) = (info.BaseAddress as usize, (info.BaseAddress as usize).saturating_add(info.RegionSize));
        if info.State == mem::MEM_FREE {
            let (from, to) = (base.next_multiple_of(K64), end & !(K64 - 1));
            if to > from {
                // SAFETY: a reservation of free address space, ours, given back below.
                let got = unsafe { mem::VirtualAlloc(from as *const std::ffi::c_void, to - from, mem::MEM_RESERVE, mem::PAGE_NOACCESS) } as usize;
                if got != 0 {
                    blocks.push(got);
                    blocked += to - from;
                }
            }
        }
        if end <= here {
            break;
        }
        here = end;
    }
    let made = host.mapped_card_buffer((64 * MIB) as u64, true);
    let at = made.as_ref().map_or(0, |(_, data)| *data as usize);
    let n = blocks.len();
    for block in blocks {
        // SAFETY: our own reservations of a moment ago.
        unsafe { mem::VirtualFree(block as *mut std::ffi::c_void, 0, mem::MEM_RELEASE) };
    }
    let took = started.elapsed();
    drop(made);
    tracing::warn!(
        "rebar probe (VICTORY_REBAR_PROBE): with {n} free ranges above 2^40 reserved ({} GiB), a new 64 MiB mapping lands at {at:#x} ({}); \
         {:.1} ms with the ranges reserved",
        blocked >> 30,
        if at == 0 {
            "not made"
        } else if in_window(at, 64 * MIB) {
            "inside the title's 40-bit window"
        } else {
            "outside the title's 40-bit window"
        },
        took.as_secs_f64() * 1000.0,
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_window_is_the_title_graphics_memory_range() {
        assert!(super::in_window(1 << 32, 64 << 20));
        assert!(!super::in_window((1 << 32) - 1, 1));
        assert!(super::in_window((1 << 40) - (64 << 20), 64 << 20));
        assert!(!super::in_window((1 << 40) - (64 << 20) + 1, 64 << 20));
        assert!(!super::in_window(0x7ff0_0000_0000, 64 << 20));
    }
}
