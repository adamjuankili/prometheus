//! `VICTORY_CARD_LAZY_HASH=1` (EXP-0123; off by default): the hash passes over
//! copies in the card's memory hash again only pieces a compare of this
//! submission will read.
//!
//! Before a submission's lists, the pieces (64 KiB) that ranges were sent up
//! into are hashed again (`Host::card_before`), so that the compare after the
//! lists flags only what shaders wrote. Most pieces sent up are never compared:
//! the title's ring of constants lies in the heap the skinning passes write
//! through, and only the ranges a submission declares written are compared.
//! Here a piece sent up is marked stale instead, and a submission hashes, after
//! its sends and before its lists, the stale pieces its compares will read. The
//! hash a compare reads is then the same as before: the piece's bytes as the
//! lists find them. A piece left stale that a compare reads without a hash
//! (none here) would only be fetched for nothing: the merge takes only bytes
//! that differ from the CPU's side.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::shadow::{CardSpan, Shadow};

/// `VICTORY_CARD_LAZY_HASH=1`.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CARD_LAZY_HASH"))
}

/// A copy's stale pieces, bit per piece.
struct Stale {
    me: Weak<Shadow>,
    bits: Vec<u64>,
}

/// By copy (its address while it lives). Under the submission lock in use;
/// the lock is for the type system.
static STALE: Mutex<Option<HashMap<usize, Stale>>> = Mutex::new(None);

fn with<R>(shadow: &Arc<Shadow>, f: impl FnOnce(&mut Vec<u64>) -> R) -> R {
    let mut map = STALE.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if map.len() > 4096 {
        map.retain(|_, s| s.me.strong_count() > 0);
    }
    let me = Arc::downgrade(shadow);
    let entry = map.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| Stale { me: me.clone(), bits: Vec::new() });
    // Another copy at the address of one that is gone: nothing of it is stale.
    if !entry.me.ptr_eq(&me) {
        *entry = Stale { me, bits: Vec::new() };
    }
    f(&mut entry.bits)
}

fn set(bits: &mut Vec<u64>, first: u32, pieces: u32) {
    for p in first..first.saturating_add(pieces) {
        let (w, b) = (p as usize / 64, p % 64);
        if bits.len() <= w {
            bits.resize(w + 1, 0);
        }
        bits[w] |= 1 << b;
    }
}

/// Of `[first, first + pieces)`, the stale runs, cleared: (first, pieces).
fn take(bits: &mut [u64], first: u32, pieces: u32) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for p in first..first.saturating_add(pieces) {
        let (w, b) = (p as usize / 64, p % 64);
        if w >= bits.len() || bits[w] & (1 << b) == 0 {
            continue;
        }
        bits[w] &= !(1 << b);
        match out.last_mut() {
            Some(last) if last.0 + last.1 == p => last.1 += 1,
            _ => out.push((p, 1)),
        }
    }
    out
}

fn any(bits: &[u64], first: u32, pieces: u32) -> bool {
    (first..first.saturating_add(pieces)).any(|p| bits.get(p as usize / 64).is_some_and(|w| w & (1 << (p % 64)) != 0))
}

/// The pieces of `needed` (this submission's compare spans of `shadow`) in
/// order, without overlaps.
fn needed_runs(needed: &[CardSpan]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = needed.iter().map(|s| (s.first, s.pieces)).collect();
    runs.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (first, pieces) in runs {
        match out.last_mut() {
            Some(last) if first <= last.0 + last.1 => last.1 = last.1.max(first + pieces - last.0),
            _ => out.push((first, pieces)),
        }
    }
    out
}

/// `shadow` had `sent` (offsets) sent up in this submission, whose compares
/// read `needed`: the runs of pieces to hash now (each piece once); the
/// pieces sent up and not hashed are stale.
pub(super) fn runs(shadow: &Arc<Shadow>, sent: &[(usize, usize)], needed: &[CardSpan]) -> Vec<CardSpan> {
    let skew = shadow.card_run(0, 1).skew;
    let spans: Vec<CardSpan> = sent.iter().map(|&(a, b)| shadow.card_run(a, b)).collect();
    with(shadow, |bits| {
        for s in &spans {
            set(bits, s.first, s.pieces);
        }
        needed_runs(needed)
            .into_iter()
            .flat_map(|(first, pieces)| take(bits, first, pieces))
            .map(|(first, pieces)| CardSpan { from: 0, to: 0, first, pieces, skew })
            .collect()
    })
}

/// `shadow` was hashed whole: nothing of it is stale.
pub(super) fn fresh(shadow: &Arc<Shadow>) {
    with(shadow, Vec::clear);
}

/// Whether a compare of `needed` would read a stale piece of `shadow`.
pub(super) fn stale_in(shadow: &Arc<Shadow>, needed: &[CardSpan]) -> bool {
    with(shadow, |bits| needed.iter().any(|s| any(bits, s.first, s.pieces)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_pieces_are_taken_once_in_runs() {
        let mut bits = Vec::new();
        set(&mut bits, 3, 4);
        set(&mut bits, 100, 2);
        assert!(any(&bits, 0, 4));
        assert!(!any(&bits, 7, 90));
        assert_eq!(take(&mut bits, 0, 5), vec![(3, 2)]);
        assert_eq!(take(&mut bits, 0, 200), vec![(5, 2), (100, 2)]);
        assert_eq!(take(&mut bits, 0, 200), Vec::<(u32, u32)>::new());
        assert!(!any(&bits, 0, 200));
    }

    #[test]
    fn needed_spans_join_where_they_overlap_or_touch() {
        let s = |first, pieces| CardSpan { from: 0, to: 0, first, pieces, skew: 0 };
        assert_eq!(needed_runs(&[s(10, 2), s(0, 3), s(11, 5), s(3, 1)]), vec![(0, 4), (10, 6)]);
        assert_eq!(needed_runs(&[]), Vec::<(u32, u32)>::new());
    }
}
