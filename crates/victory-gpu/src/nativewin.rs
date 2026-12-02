//! EXP-0125 step 2 (RAM): copies in the card's memory of GPU-only title
//! memory without a CPU side (`VICTORY_NATIVE_WINDOWS=1`; off by default).
//!
//! A copy in the card's memory (a window with a card side, a big title
//! buffer) has a CPU side: a whole second copy of the title's bytes in the
//! PC's memory. It is for two things:
//! 1. the refreshes copy title memory into it and the sends take the
//!    changed bytes from it;
//! 2. the landing of shader writes compares what the card holds with it
//!    (`held`), so that only the bytes the shaders changed go into title
//!    memory, where the title's CPU (or the runtime: DirectStorage, file
//!    reads, other copies' landings) may have written meanwhile.
//!
//! `VICTORY_CARD_DIRECT` already drops (1) for write-combined copies whose
//! shader writes stay on the card. Here the same goes for copies of title
//! memory the console's CPU cannot touch (`crate::classes::gpu_only`):
//! the sends read title memory itself. Their shader writes still land.
//! For (2) the copy keeps a reference only where shaders are declared to
//! write: [`Held`] reserves the copy's length and commits 64 KiB chunks
//! the first time a declared range reaches them, filled from title memory
//! (which just went up to the card with the declaration's refresh). From
//! then on the chunk is the CPU side of those bytes, kept as the CPU side
//! is (refreshes, the title's bytes put in under flights, landings).
//!
//! What it saves: the CPU side of every such copy, less the chunks shaders
//! write. What it changes: a chunk's bytes are taken at the declaration,
//! a moment after the refresh; a runtime write into it between the two is
//! taken for the card's (not seen by the refresh, so not sent) and could
//! be undone by the landing of a shader write in the same 64 KiB. A chunk
//! a landing reaches without a declaration first ("late") is filled from
//! title memory as it is then.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::System::Memory as mem;

/// The unit a reference is committed in.
pub(crate) const CHUNK: usize = 64 << 10;

/// Whether copies in the card's memory of GPU-only title memory have no
/// CPU side (`VICTORY_NATIVE_WINDOWS=1`, or 2: see [`every_class`]).
pub(crate) fn on() -> bool {
    level() >= 1
}

/// `VICTORY_NATIVE_WINDOWS=2`: every window and title buffer with a card
/// side is made so, whatever its class (the title's CPU may write it: the
/// reference is kept exactly as a CPU side is where shaders write, and the
/// sends read title memory elsewhere, as for `VICTORY_CARD_DIRECT`). Not the
/// copies of the programs that find memory by address (`shadow.rs`
/// `by_address`), which keep their CPU side.
pub(crate) fn every_class() -> bool {
    level() >= 2
}

fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_NATIVE_WINDOWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0u8).min(2);
        if level > 0 {
            tracing::warn!(level, "copies in the card's memory without a CPU side whose shader writes land (VICTORY_NATIVE_WINDOWS)");
        }
        level
    })
}

/// Now: such copies alive, the bytes they copy, the bytes of references
/// committed. Since the start: copies made, chunks filled at a declaration,
/// chunks filled late (at a merge), reservations refused.
pub(crate) static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the memory line.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::warn!(
        "native windows (VICTORY_NATIVE_WINDOWS): {} copies of GPU-only title memory without a CPU side alive, {} MB; \
         references committed {} MB (CPU sides saved {} MB); since the start: {} made, chunks filled at a declaration {}, \
         late {}, reservations refused {}",
        s[0],
        s[1] >> 20,
        s[2] >> 20,
        s[1].saturating_sub(s[2]) >> 20,
        s[3],
        s[4],
        s[5],
        s[6],
    );
}

/// The reference of such a copy: where shaders write, what the card's side
/// held before they did. Reserved for the copy's length; a chunk is
/// committed and filled once, and lives as long as the copy.
pub(crate) struct Held {
    base: usize,
    len: usize,
    /// One bit a chunk: committed and filled.
    bits: Vec<AtomicU64>,
    /// Held while a chunk is committed and filled.
    filling: Mutex<()>,
    committed: AtomicU64,
}

impl Held {
    /// A reference of `len` bytes, nothing committed. `None` if the PC will
    /// not reserve it.
    pub(crate) fn new(len: usize) -> Option<Held> {
        if len == 0 {
            return None;
        }
        let room = len.next_multiple_of(CHUNK);
        // SAFETY: a plain reservation of our own.
        let base = unsafe { mem::VirtualAlloc(std::ptr::null(), room, mem::MEM_RESERVE, mem::PAGE_READWRITE) } as usize;
        if base == 0 {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let chunks = room / CHUNK;
        Some(Held {
            base,
            len,
            bits: (0..chunks.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            filling: Mutex::new(()),
            committed: AtomicU64::new(0),
        })
    }

    /// The reference's first byte: offset `o` of the copy is at `ptr() + o`
    /// (readable and writable only where [`Held::ensure`] made it so).
    pub(crate) fn ptr(&self) -> *mut u8 {
        self.base as *mut u8
    }

    /// Bytes committed.
    pub(crate) fn committed(&self) -> u64 {
        self.committed.load(Ordering::Relaxed)
    }

    /// Whether offset `at` of the copy is in a committed chunk.
    pub(crate) fn holds(&self, at: usize) -> bool {
        at < self.len && self.has(at / CHUNK)
    }

    fn has(&self, chunk: usize) -> bool {
        self.bits[chunk / 64].load(Ordering::Acquire) & (1 << (chunk % 64)) != 0
    }

    /// The chunks that hold offsets `[from, to)`.
    fn chunks(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        let to = to.min(self.len);
        if from >= to {
            return 0..0;
        }
        from / CHUNK..to.div_ceil(CHUNK)
    }

    /// Offsets `[from, to)` are committed: a chunk that was not is committed
    /// now and `fill(at, offset, bytes)` writes the copy's bytes from
    /// `offset` on into it. `late`: counted as reached without a
    /// declaration. Whether all of them are.
    pub(crate) fn ensure(&self, from: usize, to: usize, late: bool, fill: impl Fn(*mut u8, usize, usize)) -> bool {
        let mut all = true;
        for chunk in self.chunks(from, to) {
            if self.has(chunk) {
                continue;
            }
            let _filling = self.filling.lock().unwrap_or_else(|e| e.into_inner());
            if self.has(chunk) {
                continue;
            }
            let at = chunk * CHUNK;
            let n = CHUNK.min(self.len - at);
            // SAFETY: inside our reservation.
            let made = unsafe { mem::VirtualAlloc((self.base + at) as *const std::ffi::c_void, n, mem::MEM_COMMIT, mem::PAGE_READWRITE) };
            if made.is_null() {
                all = false;
                continue;
            }
            fill((self.base + at) as *mut u8, at, n);
            self.bits[chunk / 64].fetch_or(1 << (chunk % 64), Ordering::Release);
            self.committed.fetch_add(n as u64, Ordering::Relaxed);
            STATS[2].fetch_add(n as u64, Ordering::Relaxed);
            STATS[if late { 5 } else { 4 }].fetch_add(1, Ordering::Relaxed);
        }
        all
    }

    /// The parts of `[from, to)` that are committed, in order, as offsets.
    pub(crate) fn held_parts(&self, from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
        let to = to.min(self.len);
        let mut run: Option<(usize, usize)> = None;
        for chunk in self.chunks(from, to) {
            if !self.has(chunk) {
                if let Some((a, b)) = run.take() {
                    f(a, b);
                }
                continue;
            }
            let (a, b) = ((chunk * CHUNK).max(from), ((chunk + 1) * CHUNK).min(to));
            match &mut run {
                Some(r) if r.1 == a => r.1 = b,
                _ => {
                    if let Some((x, y)) = run.replace((a, b)) {
                        f(x, y);
                    }
                }
            }
        }
        if let Some((a, b)) = run {
            f(a, b);
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        STATS[2].fetch_sub(self.committed(), Ordering::Relaxed);
        // SAFETY: our reservation, which nothing uses any more.
        unsafe { mem::VirtualFree(self.base as *mut std::ffi::c_void, 0, mem::MEM_RELEASE) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn title(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 + i / 4096) as u8).collect()
    }

    #[test]
    fn chunks_are_committed_and_filled_once() {
        let len = 5 * CHUNK + 1000;
        let t = title(len);
        let held = Held::new(len).unwrap();
        let fills = std::cell::Cell::new(0);
        let fill = |at: *mut u8, off: usize, n: usize| {
            fills.set(fills.get() + 1);
            // SAFETY: committed by `ensure`, `n` bytes.
            unsafe { std::ptr::copy_nonoverlapping(t.as_ptr().add(off), at, n) };
        };
        assert!(held.ensure(CHUNK + 10, 2 * CHUNK + 10, false, fill));
        assert_eq!(fills.get(), 2);
        assert_eq!(held.committed(), 2 * CHUNK as u64);
        assert!(held.ensure(CHUNK, 2 * CHUNK, false, fill));
        assert_eq!(fills.get(), 2);
        // SAFETY: committed above.
        let got = unsafe { std::slice::from_raw_parts(held.ptr().add(CHUNK), 2 * CHUNK) };
        assert_eq!(got, &t[CHUNK..3 * CHUNK]);
        // The last chunk is short.
        assert!(held.ensure(len - 1, len, true, fill));
        assert_eq!(held.committed(), 2 * CHUNK as u64 + 1000);
        // SAFETY: committed above.
        let tail = unsafe { std::slice::from_raw_parts(held.ptr().add(5 * CHUNK), 1000) };
        assert_eq!(tail, &t[5 * CHUNK..]);
    }

    #[test]
    fn held_parts_are_the_committed_runs() {
        let len = 6 * CHUNK;
        let held = Held::new(len).unwrap();
        let fill = |_: *mut u8, _: usize, _: usize| {};
        held.ensure(CHUNK, 3 * CHUNK, false, fill);
        held.ensure(4 * CHUNK + 5, 4 * CHUNK + 6, false, fill);
        let mut parts = Vec::new();
        held.held_parts(100, len, |a, b| parts.push((a, b)));
        assert_eq!(parts, vec![(CHUNK, 3 * CHUNK), (4 * CHUNK, 5 * CHUNK)]);
        parts.clear();
        held.held_parts(2 * CHUNK + 3, 4 * CHUNK + 9, |a, b| parts.push((a, b)));
        assert_eq!(parts, vec![(2 * CHUNK + 3, 3 * CHUNK), (4 * CHUNK, 4 * CHUNK + 9)]);
        parts.clear();
        held.held_parts(0, CHUNK, |a, b| parts.push((a, b)));
        assert!(parts.is_empty());
    }
}
