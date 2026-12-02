//! Game-driven native resources (EXP-0125), first slice: textures in memory
//! the title's CPU cannot reach follow the title's own calls
//! (`VICTORY_NATIVE_TEX`; off by default).
//!
//! The title asks for most of its graphics memory as GPU-only (a console
//! protection without CPU access: the 24 GB reservation its page pool is
//! mapped into; the census by class, `crate::classes`, counts nearly every
//! host texture there). Its CPU never writes that memory, so what a texture
//! there shows changes only when the title or the runtime says so:
//!
//! - the title maps or unmaps pages over it (`XMemMapPhysicalPages`, its
//!   scatter form, `CopyPageMappingsBatchX`; `xmem` reports each change);
//! - the runtime writes pages it shows (DirectStorage requests, file reads;
//!   page writes are reported at every address that shows the page);
//! - shader writes land in it (`crate::watch::landing`, `landed_beside`);
//! - it is freed.
//!
//! Each of those is noted here ([`note`]) on every texture whose memory it
//! touches. Today's refresh (`crate::texture`) finds changes by itself: the
//! guards, a hash of the whole texture every eighth frame (and at every
//! check while "hot"), and a read of a partly mapped texture every 30 frames
//! whatever happened. With the switch:
//!
//! - `1`: a texture in GPU-only memory is read only when the guards or an
//!   event say it changed: no blind hash, no timed re-read, and a newly
//!   mapped level is read at once rather than up to 30 frames later.
//! - `2`: audit. Everything as today, and every change the hash finds is
//!   counted as explained (an event or the guards saw it) or not: the
//!   check that `1` loses nothing.
//!
//! A line at warn level every 10 seconds says what it did.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, RwLock};

/// `VICTORY_NATIVE_TEX`: 0 (unset) off, 1 on, 2 audit.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_NATIVE_TEX").ok().as_deref());
        if mode != 0 {
            tracing::warn!(
                mode,
                "VICTORY_NATIVE_TEX: textures in GPU-only title memory follow the title's mapping calls and the runtime's writes (EXP-0125; 1 on, 2 audit)"
            );
        }
        mode
    })
}

fn parse_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Whether a texture's refresh may leave out the blind checks (mode 1).
pub(crate) fn trusted() -> bool {
    mode() == 1
}

/// Textures followed, by `(start, id)`: their end and their event count.
type Followed = BTreeMap<(usize, usize), (usize, Arc<AtomicU64>)>;

static FOLLOWED: RwLock<Followed> = RwLock::new(BTreeMap::new());
/// Ranges longer than [`SHORT`], looked at whole by every note (few).
static LONG: RwLock<Followed> = RwLock::new(BTreeMap::new());
/// The longest followed range up to [`SHORT`]: a search for those touching
/// an address starts this far before it.
static LONGEST: AtomicUsize = AtomicUsize::new(0);
/// Longer ranges go to [`LONG`], so that one big texture does not make every
/// note search far back.
const SHORT: usize = 32 << 20;
static IDS: AtomicUsize = AtomicUsize::new(1);

/// A texture followed by events (in GPU-only memory); unregistered when
/// dropped.
pub(crate) struct Entry {
    key: (usize, usize),
    events: Arc<AtomicU64>,
}

impl Entry {
    /// An entry for a texture at `[start, start + len)`, if the switch is on
    /// and the memory is GPU-only.
    pub(crate) fn for_texture(start: usize, len: usize) -> Option<Entry> {
        if mode() == 0 || len == 0 || !crate::classes::gpu_only(start, len) {
            return None;
        }
        Some(Entry::register(start, len))
    }

    fn register(start: usize, len: usize) -> Entry {
        let key = (start, IDS.fetch_add(1, Relaxed));
        let events = Arc::new(AtomicU64::new(0));
        let map = if len > SHORT {
            &LONG
        } else {
            LONGEST.fetch_max(len, Relaxed);
            &FOLLOWED
        };
        map.write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, (start.saturating_add(len), events.clone()));
        STATS[ALIVE].fetch_add(1, Relaxed);
        Entry { key, events }
    }

    /// The events noted on this texture so far.
    pub(crate) fn events(&self) -> u64 {
        self.events.load(Relaxed)
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        if FOLLOWED.write().unwrap_or_else(|e| e.into_inner()).remove(&self.key).is_none() {
            LONG.write().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
        }
        STATS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// Title memory `[at, at + len)` changed by the title's or the runtime's
/// hand (a mapping, a write of the runtime's, landed shader writes, a free):
/// every followed texture that touches it has an event more.
pub(crate) fn note(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    if copies_mode() != 0 {
        blocks_note(at, len);
        // The same pages at other addresses (a CPU view and a GPU-only view of
        // one physical page): what changed there changed here too.
        for (_, others) in crate::inplace::shown_elsewhere(at, at.saturating_add(len)) {
            for other in others {
                blocks_note(other, BLOCK);
            }
        }
    }
    if mode() == 0 {
        return;
    }
    let hit = touch(&FOLLOWED, at, len, LONGEST.load(Relaxed)) + touch(&LONG, at, len, usize::MAX);
    STATS[NOTES].fetch_add(1, Relaxed);
    STATS[HITS].fetch_add(hit, Relaxed);
}

/// `VICTORY_NATIVE_COPIES` (EXP-0125): 0 (unset) off; 1: a window or title
/// buffer copy of GPU-only memory asks what changed (the write watch, the
/// guards) only for the 64 KiB blocks an event touched since it last did
/// ([`block_counts`]), plus one settling look after each such event (a note
/// may come just before its write); 2: audit, it asks for every block as
/// today and counts what changed in blocks no event touched.
pub(crate) fn copies_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_NATIVE_COPIES").ok().as_deref());
        if mode != 0 {
            tracing::warn!(mode, "VICTORY_NATIVE_COPIES: copies of GPU-only title memory look only where game events happened (EXP-0125; 1 on, 2 audit)");
        }
        mode
    })
}

/// The unit of [`BLOCKS`].
pub(crate) const BLOCK: usize = 64 << 10;

/// Per GPU-only reservation: its start and end, and per 64 KiB block the
/// events noted there (wrapping; only compared for equality).
struct Blocks {
    start: usize,
    end: usize,
    counts: Box<[std::sync::atomic::AtomicU32]>,
}

static BLOCKS: RwLock<Vec<Blocks>> = RwLock::new(Vec::new());

/// The table of the GPU-only reservation that holds `at`, made if it is
/// not yet: its index.
fn table_for(at: usize) -> Option<usize> {
    {
        let t = BLOCKS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = t.iter().position(|b| b.start <= at && at < b.end) {
            return Some(i);
        }
    }
    let (start, end) = crate::classes::gpu_only_region(at)?;
    let mut t = BLOCKS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = t.iter().position(|b| b.start == start) {
        return Some(i);
    }
    t.push(Blocks {
        start,
        end,
        counts: (0..(end - start).div_ceil(BLOCK)).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
    });
    Some(t.len() - 1)
}

/// An event over `[at, at + len)`: the GPU-only blocks it touches count one
/// more.
pub(crate) fn blocks_note(at: usize, len: usize) {
    let end = at.saturating_add(len);
    let mut from = at;
    while from < end {
        let Some(i) = table_for(from) else {
            // Not GPU-only here: on to the next block.
            from = (from / BLOCK + 1) * BLOCK;
            continue;
        };
        let t = BLOCKS.read().unwrap_or_else(|e| e.into_inner());
        let b = &t[i];
        let stop = end.min(b.end);
        for k in (from - b.start) / BLOCK..(stop - b.start).div_ceil(BLOCK) {
            b.counts[k].fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        from = stop;
    }
}

/// The event counts of the blocks of `[from, to)` (by absolute 64 KiB block,
/// the first being `from / BLOCK`), into `out`; `false` if not all of it is
/// GPU-only memory.
pub(crate) fn block_counts(from: usize, to: usize, out: &mut Vec<u32>) -> bool {
    out.clear();
    let Some(i) = table_for(from) else {
        return false;
    };
    let t = BLOCKS.read().unwrap_or_else(|e| e.into_inner());
    let b = &t[i];
    if to > b.end {
        return false;
    }
    out.extend((from / BLOCK..to.div_ceil(BLOCK)).map(|k| b.counts[k - b.start / BLOCK].load(std::sync::atomic::Ordering::Acquire)));
    true
}

/// [`copies_mode`]: since the start, blocks a refresh looked at after an
/// event (or to settle), blocks it left alone, their bytes, and (audit)
/// bytes of title memory that differed from the copy in blocks no event
/// touched, in copies shaders never wrote and in copies they write.
pub(crate) static COPIES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// For the memory line ([`copies_mode`]).
pub(crate) fn copies_line() {
    if copies_mode() == 0 {
        return;
    }
    let c: Vec<u64> = COPIES.iter().map(|s| s.load(Relaxed)).collect();
    tracing::warn!(
        "native copies (VICTORY_NATIVE_COPIES={}), since the start: blocks looked at {} (settling {}), left alone {} ({} MB); \
         bytes changed in blocks no event touched {} in copies shaders never wrote, {} in copies they write (audit)",
        copies_mode(),
        c[0],
        c[1],
        c[2],
        c[3] >> 20,
        c[4],
        c[5],
    );
}

/// Counts an event on the ranges of `map` that touch `[at, at + len)`, of
/// which none is longer than `longest`; how many.
fn touch(map: &RwLock<Followed>, at: usize, len: usize, longest: usize) -> u64 {
    let end = at.saturating_add(len);
    let from = at.saturating_sub(longest);
    let followed = map.read().unwrap_or_else(|e| e.into_inner());
    let mut hit = 0;
    for (_, (stop, events)) in followed.range((from, 0)..(end, 0)) {
        if *stop > at {
            events.fetch_add(1, Relaxed);
            hit += 1;
        }
    }
    hit
}

/// Counters, since the start.
pub(crate) static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
/// Followed textures alive.
const ALIVE: usize = 0;
/// Refreshes of followed textures asked for.
pub(crate) const ASKED: usize = 1;
/// Of them, read after an event.
pub(crate) const BY_EVENT: usize = 2;
/// Blind checks left out (mode 1): a hash turn, a hot check, or a timed
/// re-read of a partly mapped texture that today's path would have made.
pub(crate) const LEFT_OUT: usize = 3;
/// Their bytes.
pub(crate) const LEFT_OUT_BYTES: usize = 4;
/// Changes the read found in followed textures.
pub(crate) const CHANGED: usize = 5;
/// Of them, with no event and no guard seeing a write.
pub(crate) const UNEXPLAINED: usize = 6;
/// Their bytes.
pub(crate) const UNEXPLAINED_BYTES: usize = 7;
/// Bytes read (and hashed) of followed textures.
pub(crate) const READ_BYTES: usize = 8;
/// Calls of [`note`].
const NOTES: usize = 9;
/// Textures they touched.
const HITS: usize = 10;
/// Reads of partly mapped followed textures.
pub(crate) const PARTIAL: usize = 11;
/// Refreshes asked for of textures not followed (outside GPU-only memory).
pub(crate) const OTHERS: usize = 12;

pub(crate) fn add(what: usize, n: u64) {
    STATS[what].fetch_add(n, Relaxed);
}

/// The line, at most every 10 seconds (called from refreshes).
pub(crate) fn line() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static NEXT_S: AtomicU64 = AtomicU64::new(10);
    static BEFORE: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
    static FRAME_BEFORE: AtomicU64 = AtomicU64::new(0);
    if mode() == 0 {
        return;
    }
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let due = NEXT_S.load(Relaxed);
    if now < due || NEXT_S.compare_exchange(due, now + 10, Relaxed, Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAME_BEFORE.swap(frame, Relaxed)).max(1) as f64;
    let d: Vec<u64> = (0..STATS.len())
        .map(|i| {
            let all = STATS[i].load(Relaxed);
            if i == ALIVE { all } else { all.saturating_sub(BEFORE[i].swap(all, Relaxed)) }
        })
        .collect();
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / frames / (1 << 20) as f64;
    tracing::warn!(
        "native textures (VICTORY_NATIVE_TEX={}, EXP-0125) over {} frames, per frame: {:.1} refreshes of textures in GPU-only memory \
         ({} followed), {:.1} of others; {:.2} read after a game event, {:.2} partly mapped ones read; {:.2} MB read and hashed; \
         {:.2} changes found, {:.3} not explained by an event or a guard ({:.3} MB); blind checks left out {:.1} ({:.2} MB); \
         events {:.1} touching {:.1} textures",
        mode(),
        frames as u64,
        per(ASKED),
        d[ALIVE],
        per(OTHERS),
        per(BY_EVENT),
        per(PARTIAL),
        mb(READ_BYTES),
        per(CHANGED),
        per(UNEXPLAINED),
        mb(UNEXPLAINED_BYTES),
        per(LEFT_OUT),
        mb(LEFT_OUT_BYTES),
        per(NOTES),
        per(HITS),
    );
    if d[UNEXPLAINED] != 0 {
        static TOTAL: AtomicU64 = AtomicU64::new(0);
        let total = TOTAL.fetch_add(d[UNEXPLAINED], Relaxed) + d[UNEXPLAINED];
        tracing::warn!(
            total,
            "native textures: changes in GPU-only memory no event explained (with VICTORY_NATIVE_TEX=1 such a texture would show old contents)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_one_and_two_only() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some(" 1 ")), 1);
        assert_eq!(parse_mode(Some("2")), 2);
        assert_eq!(parse_mode(Some("yes")), 0);
    }

    #[test]
    fn a_note_reaches_the_textures_it_touches_only() {
        // Registered by hand: the switch is read once per process.
        let a = Entry::register(0x10_0000_0000, 0x40000);
        let b = Entry::register(0x10_0004_0000, 0x10000);
        let c = Entry::register(0x10_0100_0000, 0x400000);
        // Inside `a` only.
        note_always(0x10_0001_0000, 0x1000);
        // Over the end of `a` and into `b`.
        note_always(0x10_0003_f000, 0x2000);
        // Into `c` from before it (its start lies after the note's start).
        note_always(0x10_00ff_0000, 0x20000);
        // Nothing: between `b` and `c`.
        note_always(0x10_0080_0000, 0x10000);
        assert_eq!(a.events(), 2);
        assert_eq!(b.events(), 1);
        assert_eq!(c.events(), 1);
        drop(b);
        note_always(0x10_0004_0000, 0x10000);
        assert_eq!(a.events(), 2);
    }

    /// [`note`] without the switch.
    fn note_always(at: usize, len: usize) {
        touch(&FOLLOWED, at, len, LONGEST.load(Relaxed));
        touch(&LONG, at, len, usize::MAX);
    }

    #[test]
    fn a_long_range_does_not_widen_the_search_of_short_ones() {
        let long = Entry::register(0x20_0000_0000, SHORT + 0x10000);
        let short = Entry::register(0x20_1000_0000, 0x10000);
        note_always(0x20_0100_0000, 0x1000);
        assert_eq!(long.events(), 1);
        assert_eq!(short.events(), 0);
        assert!(LONGEST.load(Relaxed) <= SHORT);
        drop(long);
        assert!(LONG.read().unwrap().is_empty());
    }
}
