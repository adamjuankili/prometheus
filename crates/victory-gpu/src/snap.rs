//! The memory of a host copy's snapshot (`crate::shadow`'s `before`: the
//! copy's bytes before a submission, for the ranges its shaders write).
//!
//! A snapshot has room for the whole copy, at the copy's offsets, and only
//! the declared ranges' bytes are set and read. As a `Vec` that room is
//! committed whole: a copy of 174 MB whose shaders write a few ranges took
//! 174 MB of commit for its snapshot, and the pool of snapshots kept for
//! reuse (`VICTORY_SNAPSHOT_POOL`, up to 512 MiB) as much again.
//!
//! With `VICTORY_SPARSE_SNAPSHOTS=1` (off by default) the room is reserved,
//! and a 64 KiB piece of it is committed when a declared range first lies
//! in it ([`Snap::ensure`]); a snapshot then commits the pieces its ranges
//! touch, and the pool counts what its snapshots commit, not their room.
//! Every place that sets or reads a snapshot's bytes ensures them first: a
//! read of a piece never committed would be an access violation, so a read
//! outside the declared ranges (none is made) gets zeros.

use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::System::Memory as mem;

/// The unit room is committed in.
const PIECE: usize = 64 << 10;

/// Whether snapshots commit only the pieces their ranges touch.
pub(crate) fn sparse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Snapshots alive (in use or kept for reuse): their room and the bytes of
/// it committed, in bytes.
static ROOM: AtomicU64 = AtomicU64::new(0);
static COMMITTED: AtomicU64 = AtomicU64::new(0);

/// `(room, committed)` of the snapshots alive, in bytes.
pub(crate) fn totals() -> (u64, u64) {
    (ROOM.load(Ordering::Relaxed), COMMITTED.load(Ordering::Relaxed))
}

/// A snapshot's memory.
pub(crate) enum Snap {
    /// Committed whole (as before).
    Whole(Vec<u8>),
    /// Reserved, committed piece by piece.
    Sparse(Sparse),
}

pub(crate) struct Sparse {
    base: usize,
    room: usize,
    /// A bit per piece: committed.
    pieces: Vec<u64>,
    committed: usize,
}

// SAFETY: our own reservation, used under the snapshot's lock.
unsafe impl Send for Sparse {}

impl Snap {
    /// Room for `n` bytes, sparse if [`sparse`] says so.
    pub(crate) fn new(n: usize) -> Snap {
        if sparse()
            && let Some(s) = Sparse::new(n)
        {
            return Snap::Sparse(s);
        }
        let v = Vec::with_capacity(n);
        ROOM.fetch_add(v.capacity() as u64, Ordering::Relaxed);
        COMMITTED.fetch_add(v.capacity() as u64, Ordering::Relaxed);
        Snap::Whole(v)
    }

    pub(crate) fn capacity(&self) -> usize {
        match self {
            Snap::Whole(v) => v.capacity(),
            Snap::Sparse(s) => s.room,
        }
    }

    /// The bytes of it committed.
    pub(crate) fn committed(&self) -> usize {
        match self {
            Snap::Whole(v) => v.capacity(),
            Snap::Sparse(s) => s.committed,
        }
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        match self {
            Snap::Whole(v) => v.as_ptr(),
            Snap::Sparse(s) => s.base as *const u8,
        }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Snap::Whole(v) => v.as_mut_ptr(),
            Snap::Sparse(s) => s.base as *mut u8,
        }
    }

    /// For reuse: nothing of it holds anything any more.
    pub(crate) fn clear(&mut self) {
        if let Snap::Whole(v) = self {
            v.clear();
        }
    }

    /// Offsets `[from, to)` (cut to the room) are memory that can be written
    /// and read.
    pub(crate) fn ensure(&mut self, from: usize, to: usize) {
        if let Snap::Sparse(s) = self {
            s.ensure(from, to.min(s.room));
        }
    }
}

impl Drop for Snap {
    fn drop(&mut self) {
        if let Snap::Whole(v) = self {
            ROOM.fetch_sub(v.capacity() as u64, Ordering::Relaxed);
            COMMITTED.fetch_sub(v.capacity() as u64, Ordering::Relaxed);
        }
    }
}

impl Sparse {
    fn new(n: usize) -> Option<Sparse> {
        let room = n.max(1).next_multiple_of(PIECE);
        // SAFETY: a plain reservation.
        let base = unsafe { mem::VirtualAlloc(std::ptr::null(), room, mem::MEM_RESERVE, mem::PAGE_READWRITE) } as usize;
        if base == 0 {
            return None;
        }
        ROOM.fetch_add(room as u64, Ordering::Relaxed);
        Some(Sparse { base, room, pieces: vec![0; (room / PIECE).div_ceil(64)], committed: 0 })
    }

    fn has(&self, piece: usize) -> bool {
        self.pieces[piece / 64] >> (piece % 64) & 1 != 0
    }

    fn ensure(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        for (first, n) in missing(&self.pieces, from / PIECE, (to - 1) / PIECE + 1) {
            let at = self.base + first * PIECE;
            // SAFETY: pieces of our own reservation.
            let made = unsafe { mem::VirtualAlloc(at as *const std::ffi::c_void, n * PIECE, mem::MEM_COMMIT, mem::PAGE_READWRITE) };
            if made.is_null() {
                // As a `Vec` that could not grow.
                std::alloc::handle_alloc_error(std::alloc::Layout::from_size_align(n * PIECE, PIECE).unwrap_or(std::alloc::Layout::new::<u8>()));
            }
            for piece in first..first + n {
                self.pieces[piece / 64] |= 1 << (piece % 64);
            }
            self.committed += n * PIECE;
            COMMITTED.fetch_add((n * PIECE) as u64, Ordering::Relaxed);
        }
        debug_assert!((from / PIECE..(to - 1) / PIECE + 1).all(|p| self.has(p)));
    }
}

impl Drop for Sparse {
    fn drop(&mut self) {
        ROOM.fetch_sub(self.room as u64, Ordering::Relaxed);
        COMMITTED.fetch_sub(self.committed as u64, Ordering::Relaxed);
        // SAFETY: our own reservation; nothing points into it any more.
        unsafe { mem::VirtualFree(self.base as *mut std::ffi::c_void, 0, mem::MEM_RELEASE) };
    }
}

/// The runs (first, count) of pieces in `[first, end)` whose bit in `bits`
/// is not set.
fn missing(bits: &[u64], first: usize, end: usize) -> Vec<(usize, usize)> {
    let set = |p: usize| bits[p / 64] >> (p % 64) & 1 != 0;
    let mut runs = Vec::new();
    let mut at = first;
    while at < end {
        if set(at) {
            at += 1;
            continue;
        }
        let start = at;
        while at < end && !set(at) {
            at += 1;
        }
        runs.push((start, at - start));
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_pieces_come_in_runs() {
        let bits = [0b1011_0010u64, 0];
        assert_eq!(missing(&bits, 0, 8), [(0, 1), (2, 2), (6, 1)]);
        assert_eq!(missing(&bits, 4, 6), []);
        assert_eq!(missing(&bits, 60, 70), [(60, 10)]);
    }

    #[test]
    fn a_sparse_snapshot_commits_the_pieces_it_is_asked_for() {
        let Some(mut s) = Sparse::new(10 * PIECE + 5) else {
            panic!("no reservation");
        };
        assert_eq!(s.room, 11 * PIECE);
        assert_eq!(s.committed, 0);
        s.ensure(PIECE + 10, 3 * PIECE + 1);
        assert_eq!(s.committed, 3 * PIECE);
        // SAFETY: committed above.
        unsafe {
            *((s.base + 3 * PIECE) as *mut u8) = 7;
            assert_eq!(*((s.base + PIECE + 10) as *const u8), 0);
        }
        // Asked again, and around: only the new pieces.
        s.ensure(0, 4 * PIECE);
        assert_eq!(s.committed, 4 * PIECE);
        // SAFETY: as above.
        unsafe { assert_eq!(*((s.base + 3 * PIECE) as *const u8), 7) };
        s.ensure(5, 5);
        assert_eq!(s.committed, 4 * PIECE);
        let mut snap = Snap::Sparse(s);
        snap.ensure(10 * PIECE, 100 * PIECE);
        assert_eq!(snap.committed(), 5 * PIECE);
        assert_eq!(snap.capacity(), 11 * PIECE);
    }
}
