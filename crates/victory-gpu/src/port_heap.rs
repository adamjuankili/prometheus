//! The process heap: the system's (as before) or mimalloc, chosen by
//! `VICTORY_PORT_HEAP=1` at the first allocation and kept for the run
//! (EXP-0106). Ported from lobomfz/VIctory-xmem 9f573f8 (`port_heap.rs`,
//! GPL-3.0-or-later), with the choice made once into an atomic instead of a
//! `OnceLock` on every call.
//!
//! The switch is read with `GetEnvironmentVariableA` into a buffer on the
//! stack: the first allocation comes before the standard library is up, and
//! reading it must not allocate. Every block is given back to the heap that
//! made it, as the choice never changes after the first allocation.
//!
//! In builds without the `diagnostics` feature this is the global allocator;
//! with it, `crate::copystat`'s counting allocator stands in front of it, so
//! its counts of our own blocks (the memory line of diagnostics builds) hold
//! for either heap. The process's commit and working set (the bench's
//! samples, `VICTORY_MEM_LINE`) are the system's numbers and need nothing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub(crate) struct PortHeap;

const UNKNOWN: u8 = 0;
const SYSTEM: u8 = 1;
const MIMALLOC: u8 = 2;
/// Added to [`SYSTEM`] or [`MIMALLOC`]: blocks are counted for the memory
/// census (`crate::memcensus::heap_block`).
const COUNTS: u8 = 4;

/// Which heap the process uses, once the first allocation chose it.
static CHOSEN: AtomicU8 = AtomicU8::new(UNKNOWN);

/// Whether the switch's value turns mimalloc on: `1` only.
fn value_on(value: &[u8]) -> bool {
    value == b"1"
}

/// The heap a variable's value asks for (`None`: unset).
fn chosen_by(value: Option<&[u8]>) -> u8 {
    if value.is_some_and(value_on) { MIMALLOC } else { SYSTEM }
}

/// Reads `VICTORY_PORT_HEAP` without allocating.
fn read_switch() -> u8 {
    unsafe extern "system" {
        fn GetEnvironmentVariableA(name: *const u8, value: *mut u8, size: u32) -> u32;
    }
    let mut value = [0u8; 8];
    // SAFETY: a NUL-terminated name and a buffer of the size passed.
    let n = unsafe { GetEnvironmentVariableA(c"VICTORY_PORT_HEAP".as_ptr().cast(), value.as_mut_ptr(), value.len() as u32) };
    // 0: unset (or empty); not below the size: too long for any value that
    // turns it on.
    let n = n as usize;
    let heap = chosen_by((n > 0 && n < value.len()).then(|| &value[..n]));
    // The memory census (EXP-0127) counts our blocks: `VICTORY_MEM_CENSUS`
    // set to anything but empty or 0.
    let mut census = [0u8; 8];
    // SAFETY: as above.
    let n = unsafe { GetEnvironmentVariableA(c"VICTORY_MEM_CENSUS".as_ptr().cast(), census.as_mut_ptr(), census.len() as u32) } as usize;
    let counts = n > 0 && n < census.len() && &census[..n] != b"0";
    heap | if counts { COUNTS } else { 0 }
}

/// [`CHOSEN`], chosen at the first call.
#[inline]
fn chosen() -> u8 {
    let chosen = CHOSEN.load(Relaxed);
    if chosen != UNKNOWN {
        return chosen;
    }
    let wanted = read_switch();
    // Two first allocations at once read the same value; whichever
    // stores first decides for both.
    let _ = CHOSEN.compare_exchange(UNKNOWN, wanted, Relaxed, Relaxed);
    CHOSEN.load(Relaxed)
}

#[inline]
fn mimalloc_on() -> bool {
    chosen() & MIMALLOC != 0
}

/// Whether blocks are counted for the memory census.
#[inline]
fn counts() -> bool {
    CHOSEN.load(Relaxed) & COUNTS != 0
}

/// The heap in use, for the log.
pub(crate) fn name() -> &'static str {
    if mimalloc_on() { "mimalloc" } else { "the system's" }
}

// SAFETY: every call goes to one of the two allocators, the same one for the
// whole run, with the caller's contract passed on.
unsafe impl GlobalAlloc for PortHeap {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { if mimalloc_on() { mimalloc::MiMalloc.alloc(layout) } else { System.alloc(layout) } };
        if counts() && !at.is_null() {
            crate::memcensus::heap_block(layout.size(), true);
        }
        at
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { if mimalloc_on() { mimalloc::MiMalloc.alloc_zeroed(layout) } else { System.alloc_zeroed(layout) } };
        if counts() && !at.is_null() {
            crate::memcensus::heap_block(layout.size(), true);
        }
        at
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        if counts() {
            crate::memcensus::heap_block(layout.size(), false);
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { if mimalloc_on() { mimalloc::MiMalloc.dealloc(at, layout) } else { System.dealloc(at, layout) } }
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let moved =
            unsafe { if mimalloc_on() { mimalloc::MiMalloc.realloc(at, layout, size) } else { System.realloc(at, layout, size) } };
        if counts() && !moved.is_null() {
            crate::memcensus::heap_block(layout.size(), false);
            crate::memcensus::heap_block(size, true);
        }
        moved
    }
}

#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: PortHeap = PortHeap;

#[cfg(test)]
mod tests {
    use super::{MIMALLOC, SYSTEM, chosen_by};
    use std::alloc::{GlobalAlloc, Layout};

    #[test]
    fn only_one_turns_mimalloc_on() {
        assert_eq!(chosen_by(None), SYSTEM);
        assert_eq!(chosen_by(Some(b"1")), MIMALLOC);
        for other in [&b"0"[..], b"", b"2", b"11", b"true", b" 1"] {
            assert_eq!(chosen_by(Some(other)), SYSTEM, "{other:?}");
        }
    }

    /// The heap chosen for this test process stays the same however often it
    /// is asked.
    #[test]
    fn the_choice_holds_for_the_run() {
        let first = super::name();
        for _ in 0..1000 {
            drop(vec![0u8; 100]);
            assert_eq!(super::name(), first);
        }
    }

    /// mimalloc's blocks, as the port heap hands them out with the switch
    /// on: aligned as asked, zeroed when asked, kept through a move.
    #[test]
    fn mimalloc_blocks_keep_their_contract() {
        let heap = mimalloc::MiMalloc;
        for (size, align) in [(1, 1), (24, 8), (4096, 4096), (100_000, 64), (3 << 20, 65536)] {
            let layout = Layout::from_size_align(size, align).unwrap();
            // SAFETY: a non-zero layout; the block is given back below.
            unsafe {
                let zeroed = heap.alloc_zeroed(layout);
                assert!(!zeroed.is_null());
                assert_eq!(zeroed as usize % align, 0);
                assert!(std::slice::from_raw_parts(zeroed, size).iter().all(|&b| b == 0));
                zeroed.write_bytes(0x5a, size);
                let grown = heap.realloc(zeroed, layout, size * 2);
                assert!(!grown.is_null());
                assert_eq!(grown as usize % align, 0);
                assert!(std::slice::from_raw_parts(grown, size).iter().all(|&b| b == 0x5a));
                heap.dealloc(grown, Layout::from_size_align(size * 2, align).unwrap());
            }
        }
    }
}
