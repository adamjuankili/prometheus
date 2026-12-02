//! Copy-back on demand (EXP-0007, `VICTORY_LAZY_BACK=1`; off by default).
//!
//! Some of what the card writes is copied into title memory after every list
//! that writes it, whether or not the title's CPU ever reads it (the textures
//! of `crate::texback`'s kinds; "about a megabyte per such list", textures of
//! those kinds the title never reads included). With the switch such a range
//! becomes the card's when its list has run: its pages are made inaccessible
//! and the copy that would have gone in is kept, to be done when the memory
//! is touched:
//!
//! - by the title's CPU: the access faults, the handler of `crate::watch`
//!   asks [`fault`], the copy goes in, the pages are what they were and the
//!   access is made again;
//! - by the layer's own reads and writes of title memory (`crate::host`'s
//!   `read`, `copy_mapped`, `write_mapped`): [`resolve`] first;
//! - by a newer copy of the same range: the older one is dropped, never done
//!   (what this saves).
//!
//! The states of a page, after the unified-memory report's protocol: the
//! CPU's (as today: readable and writable, the card's copies refreshed from
//! it), or the card's (no access; the bytes in title memory are older than
//! the card's; [`Owned`] holds how to bring them). A touch makes it the CPU's
//! again. Only for memory the title has as private memory, committed and
//! read-write (not views of physical pages, which `crate::watch` guards with
//! protections of its own, and not memory in place, which the host does not
//! let anyone protect): anything else is copied back at once, as before.
//!
//! The bytes go in as the copy would have put them when its list had run:
//! the copy is kept, not done later from what the card holds later. A touch
//! from another thread while the copy goes in may see the bytes of before
//! (the pages are made accessible first, so that the copy itself can read
//! the title's bytes around the range): as a read before the copy would have.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::System::Memory as mem;

const PAGE: usize = 4096;

#[cfg(test)]
thread_local! {
    /// For tests: the switch on, on this thread.
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether copies back are kept until the memory is touched.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_BACK").is_some_and(|v| v == "1"))
}

/// What brings the card's bytes into title memory (run with the pages
/// accessible again).
pub(crate) type Fill = Box<dyn FnOnce() + Send>;

/// A range that is the card's: pages `[start, end)`, the protection they had,
/// the copy that brings them.
struct Owned {
    end: usize,
    protect: u32,
    fill: Fill,
}

static OWNED: Mutex<BTreeMap<usize, Owned>> = Mutex::new(BTreeMap::new());
/// Ranges whose copy is going in now, on some thread: a fault there waits.
static RESOLVING: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Ranges owned or going in: 0 lets every look go by.
static LIVE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Set while this thread puts a copy in: its own reads of title memory
    /// are not looked at again.
    static FILLING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while the copy being put in is there because the title touched
    /// the memory ([`by_title`]).
    static FOR_TITLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Inside a copy being put in: whether the title's touch brought it (not a
/// read or write of ours). A class may then land such memory at once next
/// time ([`heat`]).
pub(crate) fn by_title() -> bool {
    FOR_TITLE.with(|f| f.get())
}

/// Since the start: ranges made the card's and their bytes; copies done
/// because the title touched the memory, because the layer read or wrote it,
/// dropped for a newer one (never done), dropped because the memory went;
/// ranges refused (not private read-write memory, or the host refused the
/// protection), done at once.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const MADE: usize = 0;
const MADE_BYTES: usize = 1;
const BY_TITLE: usize = 2;
const BY_US: usize = 3;
const DROPPED: usize = 4;
const DROPPED_BYTES: usize = 5;
const FORGOTTEN: usize = 6;
const REFUSED: usize = 7;
/// Of those made: pieces of copies in the card's memory (the rest textures).
pub(crate) const CARD: usize = 8;
/// Pieces landed at once because the title touched them before ([`heat`]).
pub(crate) const HOT: usize = 9;
/// Copies put in without a lock they wanted, after waiting for it ([`read_for`]).
const NO_LOCK: usize = 10;
/// Pieces landed at once because the bytes kept were at their most ([`keep`]).
pub(crate) const FULL: usize = 11;

/// Counts one more of `what` (one of the class counters above).
pub(crate) fn count(what: usize) {
    STATS[what].fetch_add(1, Ordering::Relaxed);
}

/// For the memory line: `[made, their bytes, done on the title's touch,
/// done on ours, dropped for a newer one, their bytes, forgotten, refused,
/// card pieces made, hot, without a lock, kept full, owned now, their bytes,
/// bytes kept]`.
pub(crate) fn stats() -> [u64; 15] {
    let mut out = [0u64; 15];
    for (i, s) in STATS.iter().enumerate() {
        out[i] = s.load(Ordering::Relaxed);
    }
    let owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    out[12] = owned.len() as u64;
    out[13] = owned.iter().map(|(s, o)| (o.end - s) as u64).sum();
    out[14] = KEPT.load(Ordering::Relaxed);
    out
}

/// Bytes a class keeps for its copies not yet done (fetched pieces).
static KEPT: AtomicU64 = AtomicU64::new(0);

/// The most bytes kept: 256 MiB unless `VICTORY_LAZY_BACK_MB` says otherwise.
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_LAZY_BACK_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20)
}

/// `bytes` kept for a copy not yet done, given back when it is done or
/// dropped (held by its [`Fill`]).
pub(crate) struct Kept(u64);

impl Drop for Kept {
    fn drop(&mut self) {
        KEPT.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Room to keep `bytes` more ([`kept_most`]); none: land at once.
pub(crate) fn keep(bytes: u64) -> Option<Kept> {
    if KEPT.fetch_add(bytes, Ordering::Relaxed) + bytes > kept_most() {
        KEPT.fetch_sub(bytes, Ordering::Relaxed);
        count(FULL);
        return None;
    }
    Some(Kept(bytes))
}

/// Pieces the title touched soon after they were landed lazily, by (copy,
/// offset): landed at once from then on (a fault each time would cost more
/// than the copy).
static HOT_SET: Mutex<Option<std::collections::HashSet<(u64, usize)>>> = Mutex::new(None);

/// Whether piece `at` of copy `id` is landed at once ([`heat`]).
pub(crate) fn hot(id: u64, at: usize) -> bool {
    HOT_SET.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains(&(id, at)))
}

/// Piece `at` of copy `id` was touched by the title: landed at once from now on.
pub(crate) fn heat(id: u64, at: usize) {
    if let Ok(mut set) = HOT_SET.try_lock() {
        set.get_or_insert_with(Default::default).insert((id, at));
    }
}

/// What a copy put in later wrote into title memory, for the books
/// (`crate::watch::landing`): noted by the next submission
/// ([`flush_notes`]), not in the fault, where the books' locks may be held.
static LATER: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static LATER_N: AtomicUsize = AtomicUsize::new(0);

/// `[at, at + len)` of title memory was written by a copy put in later.
pub(crate) fn landed_later(at: usize, len: usize) {
    LATER.lock().unwrap_or_else(|e| e.into_inner()).push((at, len));
    LATER_N.fetch_add(1, Ordering::Release);
}

/// Before a submission's refreshes: what copies put in later wrote is noted
/// in the books, as a landing notes it.
pub(crate) fn flush_notes() {
    if LATER_N.load(Ordering::Acquire) == 0 {
        return;
    }
    let notes = std::mem::take(&mut *LATER.lock().unwrap_or_else(|e| e.into_inner()));
    LATER_N.fetch_sub(notes.len(), Ordering::Release);
    for (at, len) in notes {
        crate::watch::landing(at, len);
    }
}

/// A read lock for a copy put in, waited for at most 50 ms: a fault on a
/// thread that holds the write lock itself would wait forever. Past that
/// (logged, counted) the copy goes on without it.
pub(crate) fn read_for<'a, T>(lock: &'a std::sync::RwLock<T>, what: &'static str) -> Option<std::sync::RwLockReadGuard<'a, T>> {
    let began = std::time::Instant::now();
    loop {
        match lock.try_read() {
            Ok(guard) => return Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        if began.elapsed() > std::time::Duration::from_millis(50) {
            no_lock(what);
            return None;
        }
        std::thread::yield_now();
    }
}

/// [`read_for`] of a mutex.
pub(crate) fn lock_for<'a, T>(lock: &'a Mutex<T>, what: &'static str) -> Option<std::sync::MutexGuard<'a, T>> {
    let began = std::time::Instant::now();
    loop {
        match lock.try_lock() {
            Ok(guard) => return Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        if began.elapsed() > std::time::Duration::from_millis(50) {
            no_lock(what);
            return None;
        }
        std::thread::yield_now();
    }
}

/// Whether this thread is putting a copy in now (inside [`Fill`]).
pub(crate) fn filling() -> bool {
    FILLING.with(|f| f.get())
}

/// The runtime's mapping lock for reading (`crate::watch::title_memory_reading`)
/// for a copy put in: at most 50 ms waited for (the faulting thread may be the
/// runtime's, changing a mapping), else none (logged, counted).
pub(crate) fn mapping_for() -> Option<crate::watch::Reading> {
    let began = std::time::Instant::now();
    loop {
        if let Some(reading) = crate::watch::title_memory_reading_now() {
            return Some(reading);
        }
        if began.elapsed() > std::time::Duration::from_millis(50) {
            no_lock("the runtime's mapping lock");
            return None;
        }
        std::thread::yield_now();
    }
}

/// A copy goes on without `what`: counted, said for the 1st, 2nd, 4th.. time.
pub(crate) fn no_lock(what: &'static str) {
    let n = STATS[NO_LOCK].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(n, what, "VICTORY_LAZY_BACK: a copy back put in on a touch went on without a lock it waited 50 ms for");
    }
}

/// The whole pages that hold `[at, at + len)`.
fn pages(at: usize, len: usize) -> (usize, usize) {
    (at & !(PAGE - 1), at.saturating_add(len.max(1)).next_multiple_of(PAGE))
}

/// Whether all of `[from, to)` is private memory, committed and read-write.
fn private_rw(from: usize, to: usize) -> bool {
    let mut at = from;
    while at < to {
        // SAFETY: plain data the call fills in.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { mem::VirtualQuery(at as *const std::ffi::c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if info.State != mem::MEM_COMMIT || info.Type != mem::MEM_PRIVATE || info.Protect != mem::PAGE_READWRITE {
            return false;
        }
        let end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if end <= at {
            return false;
        }
        at = end;
    }
    true
}

fn protect(from: usize, to: usize, how: u32) -> Option<u32> {
    let mut old = 0u32;
    // SAFETY: pages of the title's private memory, committed.
    let done = unsafe { mem::VirtualProtect(from as *const std::ffi::c_void, to - from, how, &mut old) } != 0;
    done.then_some(old)
}

/// Title memory `[at, at + len)` (its whole pages) becomes the card's: `fill`
/// brings the card's bytes in when the memory is touched. False if it cannot
/// be (switch off, not private read-write memory, the host refused): then
/// the caller copies back at once, as before. A range already the card's
/// with the same pages takes the newer copy (the older is dropped); one that
/// overlaps it otherwise is brought in first.
pub(crate) fn own(at: usize, len: usize, fill: Fill) -> bool {
    if !on() || len == 0 {
        return false;
    }
    let (from, to) = pages(at, len);
    {
        let mut owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(o) = owned.get_mut(&from)
            && o.end == to
        {
            // Never done: what a later list put there is what counts.
            drop(std::mem::replace(&mut o.fill, fill));
            STATS[DROPPED].fetch_add(1, Ordering::Relaxed);
            STATS[DROPPED_BYTES].fetch_add((to - from) as u64, Ordering::Relaxed);
            return true;
        }
    }
    // Another range over some of these pages goes in first.
    resolve_counted(from, to - from, None);
    if !private_rw(from, to) {
        STATS[REFUSED].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let mut owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(was) = protect(from, to, mem::PAGE_NOACCESS) else {
        STATS[REFUSED].fetch_add(1, Ordering::Relaxed);
        return false;
    };
    owned.insert(from, Owned { end: to, protect: was, fill });
    LIVE.fetch_add(1, Ordering::Release);
    STATS[MADE].fetch_add(1, Ordering::Relaxed);
    STATS[MADE_BYTES].fetch_add((to - from) as u64, Ordering::Relaxed);
    true
}

/// The ranges over `[from, to)`, taken out (and noted as going in).
fn take(from: usize, to: usize) -> Vec<(usize, Owned)> {
    let mut owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<usize> = owned.range(..to).rev().take_while(|(_, o)| o.end > from).map(|(&s, _)| s).collect();
    let taken: Vec<(usize, Owned)> = keys.into_iter().filter_map(|s| owned.remove(&s).map(|o| (s, o))).collect();
    if !taken.is_empty() {
        RESOLVING.lock().unwrap_or_else(|e| e.into_inner()).extend(taken.iter().map(|(s, o)| (*s, o.end)));
    }
    taken
}

/// Brings `taken` in: the pages as they were, then the copy; `title` if the
/// title's touch brought them.
fn put_in(taken: Vec<(usize, Owned)>, title: bool) {
    for (start, o) in taken {
        protect(start, o.end, o.protect);
        FILLING.with(|f| f.set(true));
        FOR_TITLE.with(|f| f.set(title));
        (o.fill)();
        FOR_TITLE.with(|f| f.set(false));
        FILLING.with(|f| f.set(false));
        {
            let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
            if recent.len() >= 64 {
                recent.pop_front();
            }
            let now = crate::host::now_ms();
            recent.push_back((start, o.end, now));
            LAST_IN.store(now.max(1), Ordering::Release);
        }
        RESOLVING.lock().unwrap_or_else(|e| e.into_inner()).retain(|r| *r != (start, o.end));
        LIVE.fetch_sub(1, Ordering::Release);
    }
}

/// [`resolve`], counting what it brought in as `why`'s (none: not counted).
/// Whether any of `[at, at + len)` was the card's: brought in here, or by
/// another thread that this one waited for.
fn resolve_counted(at: usize, len: usize, why: Option<usize>) -> bool {
    if !on() && !cfg!(test) || LIVE.load(Ordering::Acquire) == 0 || FILLING.with(|f| f.get()) {
        return false;
    }
    let (from, to) = pages(at, len);
    let taken = take(from, to);
    let mut any = !taken.is_empty();
    if let Some(why) = why {
        STATS[why].fetch_add(taken.len() as u64, Ordering::Relaxed);
    }
    put_in(taken, why == Some(BY_TITLE));
    // Another thread may be bringing these in: wait for it (a few
    // milliseconds at most; past that, go on).
    let began = std::time::Instant::now();
    while RESOLVING.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(s, e)| s < to && e > from)
        && began.elapsed() < std::time::Duration::from_secs(1)
    {
        any = true;
        std::thread::yield_now();
    }
    any
}

/// The layer is about to read or write title memory `[at, at + len)`: what
/// of it is the card's comes in first.
pub(crate) fn resolve(at: usize, len: usize) {
    resolve_counted(at, len, Some(BY_US));
}

/// A fault at `at`: whether it was a page of a range that is the card's
/// (brought in now, or by another thread while this one waited), so that
/// the access is made again. Any other fault is not ours: a write to a
/// guarded block, a page that is not there.
///
/// A fault on a page whose copy another thread finished just before this
/// one looked is ours too: the page was brought in a moment ago
/// ([`RECENT`]) and is read-write now.
pub(crate) fn fault(at: usize) -> bool {
    // (Without the switch nothing is ever the card's: every fault goes by
    // as before. The tests make ranges the card's without it.)
    if !on() && !cfg!(test) || FILLING.with(|f| f.get()) {
        return false;
    }
    if LIVE.load(Ordering::Acquire) != 0 {
        let (from, to) = pages(at, 1);
        if resolve_counted(from, to - from, Some(BY_TITLE)) {
            return true;
        }
    }
    let now = crate::host::now_ms();
    if now > LAST_IN.load(Ordering::Acquire) + 2000 {
        return false;
    }
    let recent = RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(s, e, when)| s <= at && at < e && now <= when + 2000);
    recent && read_write(at)
}

/// The ranges brought in lately (start, end, when: `crate::host::now_ms`),
/// the newest last, a few dozen at most: for a fault that came just after.
static RECENT: Mutex<std::collections::VecDeque<(usize, usize, u64)>> = Mutex::new(std::collections::VecDeque::new());
/// When the newest of [`RECENT`] was brought in: past two seconds, a fault
/// is not looked for there.
static LAST_IN: AtomicU64 = AtomicU64::new(0);

fn read_write(at: usize) -> bool {
    // SAFETY: plain data the call fills in.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space.
    let n = unsafe { mem::VirtualQuery(at as *const std::ffi::c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>()) };
    n != 0 && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE
}

#[cfg(test)]
fn accessible(at: usize) -> bool {
    // SAFETY: plain data the call fills in.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space.
    let n = unsafe { mem::VirtualQuery(at as *const std::ffi::c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>()) };
    n != 0 && info.State == mem::MEM_COMMIT && !matches!(info.Protect, mem::PAGE_NOACCESS) && info.Protect & mem::PAGE_GUARD == 0
}

/// The title is about to free or decommit `[at, at + len)` (with no length:
/// the allocation at `at`): what of it is the card's is forgotten, its copy
/// never done.
pub(crate) fn forget(at: usize, len: usize) {
    if LIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let len = if len == 0 { allocation_len(at) } else { len };
    let (from, to) = pages(at, len);
    let taken = {
        let mut owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<usize> = owned.range(..to).rev().take_while(|(_, o)| o.end > from).map(|(&s, _)| s).collect();
        keys.into_iter().filter_map(|s| owned.remove(&s).map(|o| (s, o))).collect::<Vec<_>>()
    };
    for (start, o) in taken {
        // (The pages as they were, while they still are the title's.)
        protect(start, o.end, o.protect);
        drop(o.fill);
        LIVE.fetch_sub(1, Ordering::Release);
        STATS[FORGOTTEN].fetch_add(1, Ordering::Relaxed);
    }
}

/// The bytes of the allocation that begins at `at`.
fn allocation_len(at: usize) -> usize {
    let mut here = at;
    loop {
        // SAFETY: plain data the call fills in.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { mem::VirtualQuery(here as *const std::ffi::c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>()) } == 0
            || info.AllocationBase as usize != at
            || info.RegionSize == 0
        {
            return here - at;
        }
        here = info.BaseAddress as usize + info.RegionSize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    /// Private memory of ours, committed read-write, `n` pages.
    fn memory(n: usize) -> usize {
        // SAFETY: a plain allocation.
        let at = unsafe { mem::VirtualAlloc(std::ptr::null(), n * PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        at
    }

    fn free(at: usize) {
        // SAFETY: our own allocation.
        unsafe { mem::VirtualFree(at as *mut std::ffi::c_void, 0, mem::MEM_RELEASE) };
    }

    /// `own` without the switch (the tests set nothing in the environment).
    fn own_now(at: usize, len: usize, fill: Fill) -> bool {
        let (from, to) = pages(at, len);
        assert!(private_rw(from, to));
        let was = protect(from, to, mem::PAGE_NOACCESS).expect("protected");
        OWNED.lock().unwrap().insert(from, Owned { end: to, protect: was, fill });
        LIVE.fetch_add(1, Ordering::Release);
        true
    }

    #[test]
    fn a_touch_by_the_title_brings_the_card_bytes_in() {
        crate::watch::install();
        let at = memory(4);
        // SAFETY: committed above.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x11, 4 * PAGE) };
        let filled = Arc::new(AtomicBool::new(false));
        let seen = filled.clone();
        assert!(own_now(at + PAGE, 2 * PAGE, Box::new(move || {
            // SAFETY: accessible again before the copy runs.
            unsafe { std::ptr::write_bytes((at + PAGE) as *mut u8, 0xcd, 2 * PAGE) };
            seen.store(true, Ordering::Relaxed);
        })));
        assert!(!accessible(at + PAGE));
        assert!(accessible(at));
        // A read of the card's page: the fault brings the copy in, the read is
        // made again and sees the card's bytes.
        // SAFETY: the page faults and is made accessible by the handler.
        let value = unsafe { std::ptr::read_volatile((at + 2 * PAGE + 5) as *const u8) };
        assert_eq!(value, 0xcd);
        assert!(filled.load(Ordering::Relaxed));
        assert!(accessible(at + PAGE) && accessible(at + 2 * PAGE));
        // SAFETY: committed, never the card's.
        assert_eq!(unsafe { *((at + 3 * PAGE) as *const u8) }, 0x11);
        free(at);
    }

    #[test]
    fn our_own_reads_bring_it_in_first_and_a_newer_copy_drops_the_older() {
        let at = memory(2);
        let runs = Arc::new(AtomicU64::new(0));
        let (first, second) = (runs.clone(), runs.clone());
        assert!(own_now(at, PAGE, Box::new(move || {
            first.fetch_add(1, Ordering::Relaxed);
        })));
        // The same pages again (`own`'s path for a range already the card's).
        {
            let mut owned = OWNED.lock().unwrap();
            let o = owned.get_mut(&at).unwrap();
            o.fill = Box::new(move || {
                second.fetch_add(10, Ordering::Relaxed);
                // SAFETY: accessible again before the copy runs.
                unsafe { *(at as *mut u8) = 0x42 };
            });
        }
        // The layer's read, through `crate::host`: in first, no fault.
        let mut byte = [0u8; 1];
        assert!(crate::host::read_into(at as *const u8, &mut byte));
        assert_eq!(byte[0], 0x42);
        assert_eq!(runs.load(Ordering::Relaxed), 10, "only the newer copy ran");
        free(at);
    }

    #[test]
    fn memory_the_title_frees_is_forgotten_and_left_as_it_was() {
        let at = memory(3);
        let ran = Arc::new(AtomicBool::new(false));
        let r = ran.clone();
        assert!(own_now(at, 3 * PAGE, Box::new(move || r.store(true, Ordering::Relaxed))));
        forget(at, 0);
        assert!(!ran.load(Ordering::Relaxed));
        assert!(accessible(at) && accessible(at + 2 * PAGE));
        assert!(OWNED.lock().unwrap().get(&at).is_none());
        free(at);
    }

    #[test]
    fn only_private_read_write_memory_can_be_the_cards() {
        let at = memory(2);
        assert!(private_rw(at, at + 2 * PAGE));
        protect(at + PAGE, at + 2 * PAGE, mem::PAGE_READONLY);
        assert!(!private_rw(at, at + 2 * PAGE));
        free(at);
        assert_eq!(pages(PAGE + 1, 2), (PAGE, 2 * PAGE));
        assert_eq!(pages(PAGE, PAGE), (PAGE, 2 * PAGE));
    }
}
