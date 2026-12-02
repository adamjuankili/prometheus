//! What the title was waiting for when it showed nothing for a while
//! (`VICTORY_PAUSE_REPORT=1`), and which submission the line stood at for its
//! lists (`VICTORY_STALL_REPORT=1`). Both off by default.
//!
//! Pause report: calls that can keep a thread for long (the title's file
//! reads, pipelines waited for or made at a draw or dispatch, blocking fence
//! waits, the line's waits at a present, for room and for a drain, flights
//! settled, a bake's list waiting for the lists before it) take a slot of
//! [`SLOTS`] while they wait ([`waiting`]); a fence event the title asked
//! for and that is not set yet is noted too ([`event_asked`]). A thread of ours
//! looks every 25 ms. Once the title has not presented for the threshold
//! (250 ms; `VICTORY_PAUSE_REPORT=<ms>` from 2 on), it logs the waits under
//! way, oldest first, the fence events not set, and what the parts that keep
//! work in line say of themselves (the line of submissions, the lists being
//! translated, DirectStorage's reads waiting and at the disk: [`add_source`]);
//! again every second while the pause lasts; and when the title presents
//! again, how long it was and the waits of 50 ms or more that ended in it.
//! Why it is not on by default: each wait it covers costs two clock reads and
//! a slot, and the thread wakes 40 times a second; a fork that had the same
//! always on lost frames to it.
//!
//! Stall report: the line (`crate::queue::behind`) sends a submission whose
//! lists are written down (`crate::list::thin`) only once they are all
//! translated. If the oldest entry that stands is such a submission for the
//! threshold (250 ms; `VICTORY_STALL_REPORT=<ms>` from 2 on), each of its
//! recordings is named with what is known of it (pieces handed over and
//! translated, waiting, being translated, closed); one with pieces waiting
//! that no thread has is given to a thread of its own
//! (`crate::list::thin::rescue`), which gets it moving again. Another fork
//! froze for about 3 s every 10-20 s because a list whose last word filled a
//! piece exactly never came to its end; here such a list is named as "the
//! close never came".

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// What a wait is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Kind {
    /// The title's `ReadFile` or `fread` (detail: bytes).
    FileRead = 1,
    /// A draw's pipeline waited for within the frame's budget (detail: the
    /// first shader's hash).
    Pipeline,
    /// A dispatch's compute pipeline made or waited for at the call (detail:
    /// the first shader's hash).
    ComputePipeline,
    /// A blocking fence wait (detail: the value).
    Fence,
    /// A present waits for the one before it to be sent (the line).
    Present,
    /// A submission waits for room in the line.
    Room,
    /// Something waits for the line to send what it holds.
    Drain,
    /// Flights in the air settled: a wait for the card (detail: why).
    Settle,
    /// A bake's list waits for the lists written before it to be translated.
    Bake,
}

impl Kind {
    fn of(n: u32) -> Option<Kind> {
        Some(match n {
            1 => Kind::FileRead,
            2 => Kind::Pipeline,
            3 => Kind::ComputePipeline,
            4 => Kind::Fence,
            5 => Kind::Present,
            6 => Kind::Room,
            7 => Kind::Drain,
            8 => Kind::Settle,
            9 => Kind::Bake,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Kind::FileRead => "a file read of the title's",
            Kind::Pipeline => "a draw's pipeline",
            Kind::ComputePipeline => "a dispatch's compute pipeline",
            Kind::Fence => "a blocking fence wait",
            Kind::Present => "a present waiting for the line",
            Kind::Room => "a submission waiting for room in the line",
            Kind::Drain => "a drain of the line",
            Kind::Settle => "flights settled (a wait for the card)",
            Kind::Bake => "a bake's list waiting for the lists before it",
        }
    }

    fn detail(self, detail: u64) -> String {
        match self {
            Kind::FileRead => format!("{detail} bytes"),
            Kind::Pipeline | Kind::ComputePipeline => format!("shader {detail:016x}"),
            Kind::Fence => format!("value {detail}"),
            Kind::Settle => format!("why {detail}"),
            _ => String::new(),
        }
    }
}

const KINDS: usize = 10;

fn number(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// A switch that is on with `1` (threshold 250 ms) or a threshold in
/// milliseconds from 2 on; `None`: off.
fn threshold_of(value: Option<u64>) -> Option<Duration> {
    match value? {
        0 => None,
        1 => Some(Duration::from_millis(250)),
        ms => Some(Duration::from_millis(ms)),
    }
}

/// The pause report's threshold (`VICTORY_PAUSE_REPORT`).
fn pause_threshold() -> Option<Duration> {
    static AT: OnceLock<Option<Duration>> = OnceLock::new();
    *AT.get_or_init(|| threshold_of(number("VICTORY_PAUSE_REPORT")))
}

/// The stall report's threshold (`VICTORY_STALL_REPORT`).
fn stall_threshold() -> Option<Duration> {
    static AT: OnceLock<Option<Duration>> = OnceLock::new();
    *AT.get_or_init(|| threshold_of(number("VICTORY_STALL_REPORT")))
}

/// Whether the pause report is on.
#[inline]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| pause_threshold().is_some())
}

/// Whether the stall report is on.
#[inline]
pub fn stall_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stall_threshold().is_some())
}

/// Nanoseconds since the first look at the clock.
fn now() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn thread() -> u32 {
    #[cfg(windows)]
    // SAFETY: no arguments.
    return unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    #[cfg(not(windows))]
    0
}

/// A wait under way: free (kind 0), being taken, or a [`Kind`].
struct Slot {
    kind: AtomicU32,
    thread: AtomicU32,
    since: AtomicU64,
    detail: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Slot { kind: AtomicU32::new(0), thread: AtomicU32::new(0), since: AtomicU64::new(0), detail: AtomicU64::new(0) }
    }
}

const SLOT_COUNT: usize = 256;
const TAKING: u32 = u32::MAX;
static SLOTS: [Slot; SLOT_COUNT] = [const { Slot::new() }; SLOT_COUNT];

/// A wait of 50 ms or more that ended: kept for the end of a pause.
#[derive(Clone, Copy, Debug)]
struct Ended {
    kind: Kind,
    detail: u64,
    thread: u32,
    since: u64,
    took: u64,
}

const LONG: u64 = 50_000_000;
static ENDED: Mutex<VecDeque<Ended>> = Mutex::new(VecDeque::new());

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A wait under way, given back when dropped.
pub struct Waiting {
    slot: usize,
    kind: Kind,
    detail: u64,
    thread: u32,
    since: u64,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let took = now().saturating_sub(self.since);
        SLOTS[self.slot].kind.store(0, Release);
        if took >= LONG {
            let mut ended = held(&ENDED);
            if ended.len() >= 256 {
                ended.pop_front();
            }
            ended.push_back(Ended { kind: self.kind, detail: self.detail, thread: self.thread, since: self.since, took });
        }
    }
}

/// This thread waits for `kind` from now until the guard is dropped; `None`
/// with the report off (or every slot taken).
#[inline]
pub fn waiting(kind: Kind, detail: u64) -> Option<Waiting> {
    if !on() {
        return None;
    }
    take(kind, detail)
}

fn take(kind: Kind, detail: u64) -> Option<Waiting> {
    let (thread, since) = (thread(), now());
    let first = (thread as usize).wrapping_mul(0x9e37) % SLOT_COUNT;
    for i in 0..SLOT_COUNT {
        let slot = (first + i) % SLOT_COUNT;
        let s = &SLOTS[slot];
        if s.kind.compare_exchange(0, TAKING, Acquire, Relaxed).is_ok() {
            s.thread.store(thread, Relaxed);
            s.since.store(since, Relaxed);
            s.detail.store(detail, Relaxed);
            s.kind.store(kind as u32, Release);
            return Some(Waiting { slot, kind, detail, thread, since });
        }
    }
    None
}

/// The waits under way: kind, detail, thread, since; oldest first.
fn under_way() -> Vec<(Kind, u64, u32, u64)> {
    let mut all: Vec<(Kind, u64, u32, u64)> = SLOTS
        .iter()
        .filter_map(|s| {
            let kind = Kind::of(s.kind.load(Acquire))?;
            Some((kind, s.detail.load(Relaxed), s.thread.load(Relaxed), s.since.load(Relaxed)))
        })
        .collect();
    all.sort_unstable_by_key(|w| w.3);
    all
}

/// Fence events asked for and not set: fence, value, since.
static EVENTS: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());

/// The title asked for an event when `fence` reaches `value`, which it has not.
pub(crate) fn event_asked(fence: usize, value: u64) {
    if !on() {
        return;
    }
    let mut events = held(&EVENTS);
    if events.len() < 4096 {
        events.push((fence, value, now()));
    }
}

/// `fence` holds `value` now: its events up to it are set.
pub(crate) fn events_set(fence: usize, value: u64) {
    if !on() {
        return;
    }
    held(&EVENTS).retain(|e| e.0 != fence || e.1 > value);
}

/// What another part says of the work it holds, for a pause line.
type Source = fn() -> Option<String>;
static SOURCES: Mutex<Vec<(&'static str, Source)>> = Mutex::new(Vec::new());

/// `say` is asked at each pause line what `name` holds (another crate's:
/// DirectStorage).
pub fn add_source(name: &'static str, say: Source) {
    if !on() {
        return;
    }
    let mut sources = held(&SOURCES);
    if !sources.iter().any(|s| s.0 == name) {
        sources.push((name, say));
    }
}

static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// The title presents (its call, before anything waits).
#[inline]
pub(crate) fn presented() {
    if !on() && !stall_on() {
        return;
    }
    LAST_PRESENT.store(now(), Release);
    PRESENTS.fetch_add(1, Relaxed);
    start();
}

fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new().name("victory-pause".into()).spawn(|| {
        let mut pause = Watch::default();
        let mut stall = Stall::default();
        loop {
            std::thread::sleep(Duration::from_millis(25));
            let now = now();
            if let Some(threshold) = pause_threshold() {
                let seen = pause.look(now, LAST_PRESENT.load(Acquire), PRESENTS.load(Relaxed), threshold.as_nanos() as u64);
                if let Some(seen) = seen {
                    say_pause(seen, now);
                }
            }
            #[cfg(windows)]
            if let Some(threshold) = stall_threshold() {
                stall.look(now, threshold.as_nanos() as u64);
            }
            #[cfg(not(windows))]
            let _ = &mut stall;
        }
    });
    match spawned {
        Ok(_) => tracing::info!(
            pause = ?pause_threshold(),
            stall = ?stall_threshold(),
            "pause and stall reports on (VICTORY_PAUSE_REPORT, VICTORY_STALL_REPORT)"
        ),
        Err(e) => tracing::warn!(error = %e, "no thread for the pause and stall reports"),
    }
}

/// What the pause watch saw at a look.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    /// No present for `quiet` ns, since the one at `from`.
    Began { from: u64, quiet: u64 },
    /// Still none.
    Still { from: u64, quiet: u64 },
    /// A present again: the pause was from `from` to `to`.
    Ended { from: u64, to: u64 },
}

/// The pause watch: whether a pause is under way (since the present at),
/// when it was last said, and how many lines were written.
#[derive(Default)]
struct Watch {
    pause: Option<u64>,
    said: u64,
    lines: u32,
}

/// Lines a run writes at most (a loading screen presents seldom).
const MOST_LINES: u32 = 400;
/// While a pause lasts, a line again after this long.
const AGAIN: u64 = 1_000_000_000;

impl Watch {
    fn look(&mut self, now: u64, last: u64, presents: u64, threshold: u64) -> Option<Seen> {
        if presents == 0 {
            return None;
        }
        let seen = match self.pause {
            None if now.saturating_sub(last) >= threshold => {
                self.pause = Some(last);
                self.said = now;
                Seen::Began { from: last, quiet: now - last }
            }
            Some(from) if last != from => {
                self.pause = None;
                Seen::Ended { from, to: last }
            }
            Some(from) if now.saturating_sub(self.said) >= AGAIN => {
                self.said = now;
                Seen::Still { from, quiet: now.saturating_sub(from) }
            }
            _ => return None,
        };
        if self.lines >= MOST_LINES {
            return None;
        }
        self.lines += 1;
        Some(seen)
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// The waits under way as text, oldest first (at most `most`).
fn waits_text(now: u64, most: usize) -> String {
    let all = under_way();
    if all.is_empty() {
        return "none".into();
    }
    let n = all.len();
    let mut text: Vec<String> = all
        .into_iter()
        .take(most)
        .map(|(kind, detail, thread, since)| {
            let detail = kind.detail(detail);
            let detail = if detail.is_empty() { String::new() } else { format!(", {detail}") };
            format!("{} for {:.0} ms (thread {thread}{detail})", kind.name(), ms(now.saturating_sub(since)))
        })
        .collect();
    if n > most {
        text.push(format!("{} more", n - most));
    }
    text.join("; ")
}

fn events_text(now: u64) -> String {
    let mut events = held(&EVENTS).clone();
    if events.is_empty() {
        return "none".into();
    }
    events.sort_unstable_by_key(|e| e.2);
    let n = events.len();
    let mut text: Vec<String> = events
        .iter()
        .take(5)
        .map(|&(fence, value, since)| {
            let at = crate::fence::value_if_live(fence).map_or_else(|| "gone".into(), |v| v.to_string());
            format!("fence {fence:#x} for {value} (at {at}) {:.0} ms", ms(now.saturating_sub(since)))
        })
        .collect();
    if n > 5 {
        text.push(format!("{} more", n - 5));
    }
    text.join("; ")
}

fn sources_text() -> String {
    let sources = held(&SOURCES).clone();
    #[allow(unused_mut)]
    let mut notes: Vec<String> = sources.iter().filter_map(|(name, say)| Some(format!("{name}: {}", say()?))).collect();
    #[cfg(windows)]
    {
        if crate::queue::line_on() {
            notes.push(format!("the line: {}", crate::queue::line_note()));
        }
        if let Some(lists) = crate::list::thin::note() {
            notes.push(format!("lists written down: {lists}"));
        }
    }
    if notes.is_empty() { "nothing".into() } else { notes.join("; ") }
}

/// The waits of 50 ms or more that ended between `from` and `to`, summed
/// by kind, and the longest of them.
fn ended_text(from: u64, to: u64) -> String {
    let ended: Vec<Ended> =
        held(&ENDED).iter().filter(|e| e.since + e.took >= from && e.since <= to).copied().collect();
    if ended.is_empty() {
        return "none".into();
    }
    let mut by_kind = [(0u32, 0u64, 0u64); KINDS];
    for e in &ended {
        let k = &mut by_kind[e.kind as usize];
        k.0 += 1;
        k.1 = k.1.max(e.took);
        k.2 += e.took;
    }
    let mut text: Vec<String> = (1..KINDS)
        .filter_map(|k| {
            let (n, longest, all) = by_kind[k];
            let kind = Kind::of(k as u32)?;
            (n > 0).then(|| format!("{} x{n} (longest {:.0} ms, {:.0} ms in all)", kind.name(), ms(longest), ms(all)))
        })
        .collect();
    if let Some(longest) = ended.iter().max_by_key(|e| e.took) {
        let detail = longest.kind.detail(longest.detail);
        text.push(format!("the longest: {} on thread {} {detail}", longest.kind.name(), longest.thread));
    }
    text.join("; ")
}

fn say_pause(seen: Seen, now: u64) {
    match seen {
        Seen::Began { quiet, .. } | Seen::Still { quiet, .. } => tracing::warn!(
            "pause report: no present for {:.0} ms (VICTORY_PAUSE_REPORT); waits under way, oldest first: {}; fence events not \
             set: {}; held: {}",
            ms(quiet),
            waits_text(now, 10),
            events_text(now),
            sources_text()
        ),
        Seen::Ended { from, to } => tracing::warn!(
            "pause report: the title presented again after {:.0} ms; waits of 50 ms or more that ended in it: {}",
            ms(to - from),
            ended_text(from, to)
        ),
    }
}

/// The stall watch: the line's oldest standing entry when first seen, and
/// whether it was said.
#[derive(Default)]
struct Stall {
    seen: Option<(u64, u64)>,
    said: bool,
    rescued: u32,
}

#[cfg(windows)]
impl Stall {
    fn look(&mut self, now: u64, threshold: u64) {
        let stuck = crate::queue::line_stuck();
        let number = stuck.as_ref().map(|s| s.number);
        match (self.seen, number) {
            (Some((was, since)), Some(n)) if was == n => {
                if self.said || now.saturating_sub(since) < threshold {
                    return;
                }
                self.said = true;
                let Some(stuck) = stuck else { return };
                let mut rescued = 0;
                let lists: Vec<String> = stuck
                    .lists
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| !r.done())
                    .map(|(i, r)| {
                        let moved = crate::list::thin::rescue(r);
                        rescued += u32::from(moved);
                        format!("list {i}: {}{}", r.describe(), if moved { "; given to a thread of its own" } else { "" })
                    })
                    .collect();
                self.rescued += rescued;
                tracing::warn!(
                    "stall report: the line has stood {:.0} ms at submission {n} of queue {:#x} (kind {:?}): {}; {}; lists written \
                     down: {} (VICTORY_STALL_REPORT; {} lists given a thread of their own in this run)",
                    ms(now.saturating_sub(since)),
                    stuck.queue,
                    stuck.kind,
                    stuck.what,
                    if lists.is_empty() { "no list of it is left untranslated".into() } else { lists.join("; ") },
                    crate::list::thin::note().unwrap_or_else(|| "off".into()),
                    self.rescued
                );
            }
            (Some((was, since)), _) => {
                if self.said {
                    tracing::warn!(
                        "stall report: submission {was} went on after {:.0} ms",
                        ms(now.saturating_sub(since))
                    );
                }
                self.seen = number.map(|n| (n, now));
                self.said = false;
            }
            (None, Some(n)) => {
                self.seen = Some((n, now));
                self.said = false;
            }
            (None, None) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// The tests that take slots, one at a time (one of them takes them all).
    static SLOTS_TAKEN: Mutex<()> = Mutex::new(());

    /// A pause begins at the threshold, is said again each second, and ends
    /// at the next present; nothing before the first present.
    #[test]
    fn a_pause_is_seen_from_the_threshold_to_the_next_present() {
        let mut w = Watch::default();
        assert_eq!(w.look(900 * MS, 0, 0, 250 * MS), None, "no present yet");
        assert_eq!(w.look(100 * MS, 0, 1, 250 * MS), None);
        assert_eq!(w.look(260 * MS, 0, 1, 250 * MS), Some(Seen::Began { from: 0, quiet: 260 * MS }));
        assert_eq!(w.look(700 * MS, 0, 1, 250 * MS), None);
        assert_eq!(w.look(1270 * MS, 0, 1, 250 * MS), Some(Seen::Still { from: 0, quiet: 1270 * MS }));
        assert_eq!(w.look(1300 * MS, 1290 * MS, 2, 250 * MS), Some(Seen::Ended { from: 0, to: 1290 * MS }));
        assert_eq!(w.look(1400 * MS, 1390 * MS, 3, 250 * MS), None, "frames again");
    }

    /// A run writes at most so many lines.
    #[test]
    fn pause_lines_are_bounded() {
        let mut w = Watch::default();
        let mut lines = 0;
        for i in 0..2000u64 {
            let t = i * 1000 * MS;
            lines += usize::from(w.look(t + 300 * MS, t, 1 + i, 250 * MS).is_some());
            lines += usize::from(w.look(t + 999 * MS, t + 990 * MS, 2 + i, 250 * MS).is_some());
        }
        assert_eq!(lines, MOST_LINES as usize);
    }

    /// The switch: 1 is 250 ms, a number from 2 on is milliseconds, 0 off.
    #[test]
    fn thresholds_are_read_as_asked() {
        assert_eq!(threshold_of(None), None);
        assert_eq!(threshold_of(Some(0)), None);
        assert_eq!(threshold_of(Some(1)), Some(Duration::from_millis(250)));
        assert_eq!(threshold_of(Some(400)), Some(Duration::from_millis(400)));
    }

    /// A wait holds a slot while it lasts and is listed with its kind; a
    /// long one is kept when it ends and summed for the pause it was in.
    #[test]
    fn waits_are_listed_while_they_last_and_long_ones_kept() {
        let _one = held(&SLOTS_TAKEN);
        let w = take(Kind::FileRead, 4096).unwrap();
        let listed = under_way();
        assert!(listed.iter().any(|x| x.0 == Kind::FileRead && x.1 == 4096 && x.2 == thread()));
        drop(w);
        assert!(!under_way().iter().any(|x| x.0 == Kind::FileRead && x.1 == 4096 && x.2 == thread()));
        let since = now();
        let long = take(Kind::Pipeline, 0xabc).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        drop(long);
        let text = ended_text(since, now());
        assert!(text.contains("a draw's pipeline x1"), "{text}");
        assert!(text.contains("shader 0000000000000abc"), "{text}");
        assert_eq!(ended_text(now() + 1, now() + 2), "none");
    }

    /// Every slot taken: no more waits are noted, and the ones there go on.
    #[test]
    fn a_full_table_notes_nothing_more() {
        let _one = held(&SLOTS_TAKEN);
        let mut all = Vec::new();
        while let Some(w) = take(Kind::Bake, 7) {
            all.push(w);
            assert!(all.len() <= SLOT_COUNT);
        }
        assert!(take(Kind::Bake, 8).is_none());
        all.clear();
        assert!(take(Kind::Bake, 9).is_some());
    }
}
