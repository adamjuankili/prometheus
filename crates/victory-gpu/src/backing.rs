//! One host copy of title memory outside buffers, which every window's CPU
//! side is a view of (`VICTORY_SHARED_WINDOWS=1`; off by default).
//!
//! Without it every window of title memory outside buffers
//! (`crate::shadow`'s `loose`) is a host buffer of its own: the long window
//! of a 4 MiB cell reaches 2 MiB into the next cell, finer grids and tails
//! cut more windows over one cell, and each holds its own copy of the bytes
//! it shares with the others (run 60 of the upstream tree: 803 windows held
//! 3.3 GB for 1.6 GB ever asked for).
//!
//! With it, title memory outside buffers has one host copy, page by page:
//! a reservation per GiB of title address space mirrors it (title address
//! `a` of span `s` at `base(s) + a - s GiB`), a 64 KiB page of it is
//! committed while a window lies over it and decommitted when none does
//! any more, and a window is a heap opened on its part of the reservation
//! (`ID3D12Device13::OpenExistingHeapFromAddress1`, whose parts may overlap)
//! with one buffer placed over all of it. Windows over the same title bytes
//! see the same host bytes, so what one refresh copies the others hold too.
//! A window stays its own buffer, found by its ask as before: only its bytes
//! are shared.
//!
//! What it assumes: what one window's refresh puts into the shared bytes
//! (title memory as it is now) is right for every other window over them.
//! Where shaders of a submission not yet copied back may be writing a
//! window, the others' refreshes leave those bytes alone ([`foreign_pending`]):
//! the copy-back takes every byte that changed under the shaders for theirs.
//! A window whose heap the host refuses gets a buffer of its own, as without
//! the switch.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Heap, ID3D12Resource};
use windows_sys::Win32::System::Memory as mem;

/// The unit pages are committed in, and heaps are opened on.
const PAGE: u64 = 64 << 10;
/// A reservation mirrors this much title address space.
const SPAN_SHIFT: u32 = 30;
const SPAN: u64 = 1 << SPAN_SHIFT;
const SPAN_PAGES: usize = (SPAN / PAGE) as usize;
/// Reservations from the top of the address space down (not in windows-sys'
/// memory module).
const MEM_TOP_DOWN: u32 = 0x10_0000;

/// Whether windows share their bytes (`VICTORY_SHARED_WINDOWS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHARED_WINDOWS").is_some_and(|v| v == "1"))
}

/// A reservation and, by 64 KiB page, the windows over each page and
/// whether it is committed.
struct Span {
    base: usize,
    refs: Vec<u32>,
    committed: Vec<bool>,
}

static SPANS: Mutex<BTreeMap<u64, Span>> = Mutex::new(BTreeMap::new());

/// Pages no window lies over whose decommit the system refused (a heap over
/// them not yet gone): `(span, first page, pages)`, tried again by [`tick`].
static RETRY: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());

/// Windows whose placed buffer something else still held when the window
/// went (a descriptor slot): their heap and pages stay until it lets go.
static ZOMBIES: Mutex<Vec<Backed>> = Mutex::new(Vec::new());

/// What the memory line says ([`stats`]): windows alive on the backing and
/// the bytes they span; bytes committed; windows that got a buffer of their
/// own (span crossed, host refused, no room); of those, the host's
/// refusals; pages waiting for their decommit; windows declared written by
/// shaders since the start; windows gone whose buffer was still held.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const ALIVE: usize = 0;
const ALIVE_BYTES: usize = 1;
const COMMITTED: usize = 2;
const OWN: usize = 3;
const REFUSED: usize = 4;
const WAITING: usize = 5;
const WRITTEN: usize = 6;
const HELD: usize = 7;

/// `[windows, their bytes, committed bytes, own buffers, refused by the
/// host, bytes waiting for decommit, written by shaders, held when gone]`.
pub(crate) fn stats() -> [u64; 8] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

/// A window's part of the backing: its heap, and the title memory it lies
/// over. Its pages go when it does (dropped after the buffers placed over
/// it, and once no submission running may read it: the copy is retired).
pub(crate) struct Backed {
    /// The placed buffer, kept only when something else still held it as the
    /// window went ([`Backed::still_held`]).
    placed: Option<ID3D12Resource>,
    heap: Option<ID3D12Heap>,
    start: u64,
    len: u64,
}

// SAFETY: D3D12 objects are free-threaded; the rest is plain data.
unsafe impl Send for Backed {}
// SAFETY: as above.
unsafe impl Sync for Backed {}

impl Backed {
    /// The window goes; `placed` is the buffer over the backing. If anything
    /// but the window holds it, the backing stays until that lets go.
    pub(crate) fn still_held(&mut self, placed: &ID3D12Resource) {
        if crate::host::references(placed) > 1 {
            self.placed = Some(placed.clone());
        }
    }
}

impl Drop for Backed {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        if let Some(placed) = &self.placed
            && crate::host::references(placed) > 1
        {
            STATS[HELD].fetch_add(1, Ordering::Relaxed);
            let zombie = Backed { placed: self.placed.take(), heap: self.heap.take(), start: self.start, len: self.len };
            self.len = 0;
            ZOMBIES.lock().unwrap_or_else(|e| e.into_inner()).push(zombie);
            return;
        }
        self.placed = None;
        self.heap = None;
        STATS[ALIVE].fetch_sub(1, Ordering::Relaxed);
        STATS[ALIVE_BYTES].fetch_sub(self.len, Ordering::Relaxed);
        release(self.start, self.len);
    }
}

/// Once a second (`crate::host`'s sweep): the decommits refused before are
/// tried again, and the windows whose buffer was held when they went are
/// let go once nothing else holds it.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    let free: Vec<Backed> = {
        let mut zombies = ZOMBIES.lock().unwrap_or_else(|e| e.into_inner());
        let mut free = Vec::new();
        let mut i = 0;
        while i < zombies.len() {
            if zombies[i].placed.as_ref().is_none_or(|p| crate::host::references(p) == 1) {
                free.push(zombies.swap_remove(i));
            } else {
                i += 1;
            }
        }
        free
    };
    for backed in free {
        // (After the submissions running now: one may read it.)
        crate::host::retire(backed);
    }
    let retry = std::mem::take(&mut *RETRY.lock().unwrap_or_else(|e| e.into_inner()));
    if retry.is_empty() {
        return;
    }
    {
        let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        for (span, first, n) in retry {
            if let Some(s) = spans.get_mut(&span) {
                // Only the pages still nobody's: one may have been taken again.
                for (a, m) in runs_where(&s.refs[first..first + n], |r| r == 0) {
                    decommit(span, s, first + a, m);
                }
            }
        }
    }
    note_waiting();
}

/// The runs (first, count) of `refs` whose entry passes `keep`.
fn runs_where(refs: &[u32], keep: impl Fn(u32) -> bool) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut at = 0;
    while at < refs.len() {
        if !keep(refs[at]) {
            at += 1;
            continue;
        }
        let first = at;
        while at < refs.len() && keep(refs[at]) {
            at += 1;
        }
        runs.push((first, at - first));
    }
    runs
}

/// Adds one window to pages `[first, first + n)` of `refs`: the runs that
/// had none before.
fn take_pages(refs: &mut [u32], first: usize, n: usize) -> Vec<(usize, usize)> {
    let fresh = runs_where(&refs[first..first + n], |r| r == 0);
    for r in &mut refs[first..first + n] {
        *r += 1;
    }
    fresh.into_iter().map(|(a, m)| (first + a, m)).collect()
}

/// Takes one window from pages `[first, first + n)` of `refs`: the runs
/// that have none now.
fn give_pages(refs: &mut [u32], first: usize, n: usize) -> Vec<(usize, usize)> {
    for r in &mut refs[first..first + n] {
        *r = r.saturating_sub(1);
    }
    runs_where(&refs[first..first + n], |r| r == 0).into_iter().map(|(a, m)| (first + a, m)).collect()
}

/// The span and its first page of title memory `[start, start + len)`, if
/// it lies in one span on whole pages.
fn place_of(start: u64, len: u64) -> Option<(u64, usize, usize)> {
    if len == 0 || start % PAGE != 0 || len % PAGE != 0 {
        return None;
    }
    let span = start >> SPAN_SHIFT;
    ((start + len - 1) >> SPAN_SHIFT == span).then(|| (span, ((start & (SPAN - 1)) / PAGE) as usize, (len / PAGE) as usize))
}

fn decommit(span: u64, s: &mut Span, first: usize, n: usize) {
    for (a, m) in runs_where(&s.committed[first..first + n].iter().map(|&c| u32::from(c)).collect::<Vec<_>>(), |c| c == 1) {
        let at = s.base + (first + a) * PAGE as usize;
        // SAFETY: committed pages of our own reservation that no window lies
        // over; the system refuses while a heap is open on them.
        let ok = unsafe { mem::VirtualFree(at as *mut std::ffi::c_void, m * PAGE as usize, mem::MEM_DECOMMIT) } != 0;
        if ok {
            s.committed[first + a..first + a + m].iter_mut().for_each(|c| *c = false);
            STATS[COMMITTED].fetch_sub(m as u64 * PAGE, Ordering::Relaxed);
        } else {
            RETRY.lock().unwrap_or_else(|e| e.into_inner()).push((span, first + a, m));
        }
    }
}

/// A window no longer lies over `[start, start + len)`.
fn release(start: u64, len: u64) {
    let Some((span, first, n)) = place_of(start, len) else {
        return;
    };
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = spans.get_mut(&span) else {
        return;
    };
    for (a, m) in give_pages(&mut s.refs, first, n) {
        decommit(span, s, a, m);
    }
    drop(spans);
    note_waiting();
}

/// [`STATS`]' bytes waiting for their decommit, from [`RETRY`].
fn note_waiting() {
    let waiting: usize = RETRY.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|r| r.2).sum();
    STATS[WAITING].store(waiting as u64 * PAGE, Ordering::Relaxed);
}

/// Where title memory `[start, start + len)` is in the backing, its pages
/// committed and counted for one more window; none if it crosses a span or
/// the system has no memory.
fn acquire(start: u64, len: u64) -> Option<usize> {
    let (span, first, n) = place_of(start, len)?;
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if !spans.contains_key(&span) {
        // High in the address space: nothing of the title's is placed there.
        // SAFETY: a plain reservation.
        let base = unsafe {
            mem::VirtualAlloc(std::ptr::null(), SPAN as usize, mem::MEM_RESERVE | MEM_TOP_DOWN, mem::PAGE_READWRITE)
        } as usize;
        if base == 0 {
            return None;
        }
        spans.insert(span, Span { base, refs: vec![0; SPAN_PAGES], committed: vec![false; SPAN_PAGES] });
    }
    let s = spans.get_mut(&span)?;
    let fresh = take_pages(&mut s.refs, first, n);
    for &(a, m) in &fresh {
        let uncommitted = runs_where(&s.committed[a..a + m].iter().map(|&c| u32::from(c)).collect::<Vec<_>>(), |c| c == 0);
        for (b, k) in uncommitted {
            let at = s.base + (a + b) * PAGE as usize;
            // SAFETY: pages of our own reservation.
            let made =
                unsafe { mem::VirtualAlloc(at as *const std::ffi::c_void, k * PAGE as usize, mem::MEM_COMMIT, mem::PAGE_READWRITE) };
            if made.is_null() {
                // Undone: the window gets a buffer of its own.
                for (a, m) in give_pages(&mut s.refs, first, n) {
                    decommit(span, s, a, m);
                }
                return None;
            }
            s.committed[a + b..a + b + k].iter_mut().for_each(|c| *c = true);
            STATS[COMMITTED].fetch_add(k as u64 * PAGE, Ordering::Relaxed);
        }
    }
    Some(s.base + first * PAGE as usize)
}

/// Whether the host opens a heap on a part of our own reservation and
/// places a buffer in it; asked once, the first time a window is made.
fn usable(device: &ID3D12Device) -> bool {
    static USABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USABLE.get_or_init(|| {
        // SAFETY: a reservation of two pages, the first committed.
        let base = unsafe { mem::VirtualAlloc(std::ptr::null(), 2 * PAGE as usize, mem::MEM_RESERVE, mem::PAGE_READWRITE) } as usize;
        if base == 0 {
            return false;
        }
        // SAFETY: the first page of it.
        let ok = unsafe { !mem::VirtualAlloc(base as *const std::ffi::c_void, PAGE as usize, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null() };
        let result = if ok {
            crate::inplace::open(device, crate::inplace::From::Part(base, PAGE as usize))
                .and_then(|heap| crate::inplace::place(device, &heap, 0, PAGE).map(|b| (heap, b)))
        } else {
            Err(windows::core::Error::empty())
        };
        let usable = match result {
            Ok(objects) => {
                drop(objects);
                tracing::warn!("VICTORY_SHARED_WINDOWS: windows of title memory outside buffers share one host copy");
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_SHARED_WINDOWS: the host opens no heap on our own memory; windows get buffers of their own, as without the switch");
                false
            }
        };
        // SAFETY: our own reservation; the heap over it is gone (the system
        // refuses otherwise, and the reservation then stays: 128 KiB).
        unsafe { mem::VirtualFree(base as *mut std::ffi::c_void, 0, mem::MEM_RELEASE) };
        usable
    })
}

/// The CPU side of a window of title memory `[start, start + len)` on the
/// backing: a buffer placed over its part, where the CPU maps that part,
/// and the part itself; none if the switch is off or the window cannot be
/// there (the caller makes a buffer of its own, counted).
pub(crate) fn window(device: &ID3D12Device, start: u64, len: u64) -> Option<(ID3D12Resource, *mut u8, Backed)> {
    if !on() || !usable(device) {
        return None;
    }
    let Some(at) = acquire(start, len) else {
        STATS[OWN].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let made = crate::inplace::open(device, crate::inplace::From::Part(at, len as usize))
        .and_then(|heap| crate::inplace::place(device, &heap, 0, len).map(|buffer| (heap, buffer)));
    match made {
        Ok((heap, buffer)) => {
            STATS[ALIVE].fetch_add(1, Ordering::Relaxed);
            STATS[ALIVE_BYTES].fetch_add(len, Ordering::Relaxed);
            Some((buffer, at as *mut u8, Backed { placed: None, heap: Some(heap), start, len }))
        }
        Err(e) => {
            STATS[OWN].fetch_add(1, Ordering::Relaxed);
            if STATS[REFUSED].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "a window's heap on the shared backing was refused: a buffer of its own");
            }
            release(start, len);
            None
        }
    }
}

/// By copy: the title memory ranges `(from, to)` that shaders of
/// submissions not yet copied back may be writing in windows on the
/// backing.
static PENDING: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
static PENDING_N: AtomicUsize = AtomicUsize::new(0);

/// Copy `id`'s ranges shaders may be writing are now `ranges`.
pub(crate) fn set_pending(id: u64, ranges: &[(usize, usize)]) {
    if ranges.is_empty() && PENDING_N.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let had = pending.iter().any(|p| p.0 == id);
    pending.retain(|p| p.0 != id);
    if !had && !ranges.is_empty() {
        STATS[WRITTEN].fetch_add(1, Ordering::Relaxed);
    }
    pending.extend(ranges.iter().map(|&(a, e)| (id, a, e)));
    PENDING_N.store(pending.len(), Ordering::Release);
}

/// Of `[from, to)`, the parts other windows' shaders may be writing: the
/// shared bytes there are theirs until their copy-back.
pub(crate) fn foreign_pending(id: u64, from: usize, to: usize) -> Vec<(usize, usize)> {
    if PENDING_N.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|p| p.0 != id && p.1 < to && p.2 > from)
        .map(|p| (p.1.max(from), p.2.min(to)))
        .collect()
}

/// For tests: bytes committed now.
#[cfg(test)]
fn committed() -> u64 {
    STATS[COMMITTED].load(Ordering::Relaxed)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_go_when_the_last_window_over_them_does() {
        let mut refs = vec![0u32; 16];
        assert_eq!(take_pages(&mut refs, 2, 4), [(2, 4)]);
        // A window over the second half and two more: only those two are new.
        assert_eq!(take_pages(&mut refs, 4, 4), [(6, 2)]);
        assert_eq!(&refs[..9], [0, 0, 1, 1, 2, 2, 1, 1, 0]);
        assert_eq!(give_pages(&mut refs, 2, 4), [(2, 2)]);
        assert_eq!(give_pages(&mut refs, 4, 4), [(4, 4)]);
        assert!(refs.iter().all(|&r| r == 0));
    }

    #[test]
    fn runs_are_cut_where_pages_differ() {
        assert_eq!(runs_where(&[0, 0, 1, 0, 2, 2, 0], |r| r == 0), [(0, 2), (3, 1), (6, 1)]);
        assert_eq!(runs_where(&[1, 1], |r| r == 0), []);
        assert_eq!(runs_where(&[], |r| r == 0), []);
    }

    #[test]
    fn a_window_lies_in_one_span_on_whole_pages() {
        assert_eq!(place_of(SPAN + 3 * PAGE, 2 * PAGE), Some((1, 3, 2)));
        assert_eq!(place_of(SPAN - PAGE, 2 * PAGE), None);
        assert_eq!(place_of(SPAN - PAGE, PAGE), Some((0, SPAN_PAGES - 1, 1)));
        assert_eq!(place_of(PAGE + 1, PAGE), None);
        assert_eq!(place_of(PAGE, 0), None);
    }

    #[test]
    fn overlapping_windows_share_committed_pages() {
        // Far up the title's space, a span no other test uses.
        let base = 0x7_0000_0000u64 << 4;
        let before = committed();
        let a = acquire(base, 6 * PAGE).expect("reserved");
        let b = acquire(base + 4 * PAGE, 6 * PAGE).expect("reserved");
        assert_eq!(b - a, 4 * PAGE as usize);
        assert_eq!(committed() - before, 10 * PAGE);
        // The same bytes through both.
        // SAFETY: committed pages of the backing.
        unsafe {
            *((a + 5 * PAGE as usize) as *mut u8) = 0x5a;
            assert_eq!(*((b + PAGE as usize) as *const u8), 0x5a);
        }
        release(base, 6 * PAGE);
        assert_eq!(committed() - before, 6 * PAGE);
        release(base + 4 * PAGE, 6 * PAGE);
        assert_eq!(committed(), before);
        let pending = foreign_pending(1, 0, usize::MAX);
        assert!(pending.is_empty());
        set_pending(7, &[(10, 20), (30, 40)]);
        assert_eq!(foreign_pending(1, 15, 35), [(15, 20), (30, 35)]);
        assert!(foreign_pending(7, 0, 100).is_empty());
        set_pending(7, &[]);
        assert!(foreign_pending(1, 0, 100).is_empty());
    }
}
