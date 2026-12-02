//! `VICTORY_HWRT_BUILDER_TIME=1` (RT-4's measurement, EXP-0035): how long
//! the card works on the title's structure builder, by its own timestamps.
//!
//! Around each call of the builder (a batched build, a rehydration, a copy)
//! a timestamp goes into the title's list before the builder's dispatches
//! and one behind them, both resolved there into memory the PC reads; with
//! thin lists (`VICTORY_THIN=1`) at the call's place when the list's calls
//! are translated. [`LATE`] frames later the two are read. A batched call is
//! counted by what it holds: with top levels, else with bottom-level builds,
//! else refits only.
//!
//! Every `VICTORY_HWRT_STATS_FRAMES` frames (300) one line "hwrt builder
//! time": per frame the card's milliseconds and the calls of each kind, and
//! the longest call. What runs on the card between the two stamps beside the
//! builder (other queues) is in it; what the builder's dispatches wait for
//! before the first stamp is not.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// `VICTORY_HWRT_BUILDER_TIME=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_BUILDER_TIME"))
}

/// What a builder call does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    /// A batched build with top levels in it.
    Tops,
    /// A batched build with bottom-level builds and no top level.
    Builds,
    /// A batched build of bottom-level refits only.
    Refits,
    Rehydrate,
    /// The host's own work at a builder call's place (the mirror: decode,
    /// load, host builds, the top level's passes).
    Host,
    /// The walking programs' dispatches (the ray passes).
    Walks,
    Copy,
    /// Within `Host`: the host BLAS builds, and its updates.
    HostBuild,
    HostUpdate,
    /// `VICTORY_HWRT_PROBE`: our own one-ray-a-pixel passes, by variant,
    /// and the cleaned top level's build (within `Host`).
    ProbeOpaque,
    ProbeCandidates,
    ProbeFirst,
    ProbeCleaned,
    ProbeCleanBuild,
    /// Within `Host`: the decode passes of bottom levels (and the shapes
    /// census's box pass after them).
    Decode,
}

const KINDS: usize = 15;
/// The kinds a call of the builder is counted in once (the rest lie within `Host`).
const APART: usize = 7;
const NAMES: [&str; KINDS] = ["with top levels", "bottom builds", "refits only", "rehydrations", "the host's mirror work", "the walks", "copies", "of the mirror work host BLAS builds", "host BLAS updates", "probe opaque", "probe candidates", "probe first hit", "probe cleaned", "probe cleaned build", "of the mirror work decodes"];

/// Calls in flight, at most (two stamps each).
const SLOTS: usize = 4096;
/// Frames after a call when its stamps are read.
const LATE: u64 = 8;

struct Timing {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapping of `back`: two tick counts a slot.
    data: usize,
    ticks_per_ms: f64,
    next: usize,
    /// Slots taken: slot, kind, frame, the walking program (its hash).
    pending: VecDeque<(usize, Call, u64, Option<Walker>)>,
    /// Per kind in the window: calls, ticks; the longest call's ticks.
    calls: [u64; KINDS],
    ticks: [u64; KINDS],
    /// The walks by program in the window: calls, ticks.
    walkers: std::collections::HashMap<Walker, (u64, u64)>,
    longest: u64,
    /// Calls whose stamps did not come back.
    lost: u64,
    since: Option<u64>,
}

// SAFETY: free-threaded objects and a mapping only read under the mutex.
unsafe impl Send for Timing {}

static TIMING: Mutex<Option<Option<Timing>>> = Mutex::new(None);

fn make() -> Option<Timing> {
    let host = crate::host::host()?;
    // SAFETY: plain object creation and a capability query.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        host.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * SLOTS as u32, NodeMask: 0 }, &mut heap)
            .ok()?;
        let (back, data) = host.shared_buffer_own(16 * SLOTS as u64)?;
        std::ptr::write_bytes(data, 0, 16 * SLOTS);
        let frequency = host.queue().GetTimestampFrequency().ok()?;
        tracing::warn!(
            "VICTORY_HWRT_BUILDER_TIME=1: the card's time in the title's structure builder (line \"hwrt builder time\")"
        );
        Some(Timing {
            heap: heap?,
            back,
            data: data as usize,
            ticks_per_ms: frequency as f64 / 1000.0,
            next: 0,
            pending: VecDeque::new(),
            calls: [0; KINDS],
            ticks: [0; KINDS],
            walkers: std::collections::HashMap::new(),
            longest: 0,
            lost: 0,
            since: None,
        })
    }
}

fn with<R>(f: impl FnOnce(&mut Timing) -> R) -> Option<R> {
    let mut guard = TIMING.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(make).as_mut().map(f)
}

impl Timing {
    /// Reads the stamps of calls [`LATE`] frames old, and writes the line
    /// when a window is over.
    fn look(&mut self, frame: u64) {
        while let Some(&(slot, call, at, walker)) = self.pending.front()
            && at + LATE <= frame
        {
            self.pending.pop_front();
            // SAFETY: the mapping holds two tick counts a slot; the list that
            // wrote these ran frames ago (or never: zeros).
            let (from, to) = unsafe {
                let p = (self.data as *mut u64).add(2 * slot);
                let pair = (p.read_volatile(), p.add(1).read_volatile());
                p.write_volatile(0);
                p.add(1).write_volatile(0);
                pair
            };
            if from == 0 || to < from {
                self.lost += 1;
                continue;
            }
            let k = call as usize;
            self.calls[k] += 1;
            self.ticks[k] += to - from;
            self.longest = self.longest.max(to - from);
            if let Some(w) = walker {
                let e = self.walkers.entry(w).or_default();
                e.0 += 1;
                e.1 += to - from;
            }
        }
        let since = *self.since.get_or_insert(frame);
        if frame < since + super::stats::every() {
            return;
        }
        let frames = (frame - since).max(1) as f64;
        let ms = |t: u64| t as f64 / self.ticks_per_ms;
        let total: u64 = self.ticks[..APART].iter().sum();
        let kinds: Vec<String> = (0..KINDS)
            .map(|k| format!("{} {:.2} ms in {:.1} calls", NAMES[k], ms(self.ticks[k]) / frames, self.calls[k] as f64 / frames))
            .collect();
        // The walks by program, the five longest: hash, node tests / of the
        // 64-bit form / loops the opaque path takes, ms and calls per frame;
        // the opaque path's loops in all the window's walking programs.
        let mut walkers: Vec<(&Walker, &(u64, u64))> = self.walkers.iter().collect();
        walkers.sort_by(|a, b| b.1.1.cmp(&a.1.1).then(a.0.hash.cmp(&b.0.hash)));
        let top: Vec<String> = walkers
            .iter()
            .take(5)
            .map(|&(w, &(calls, ticks))| {
                format!("{:016x} {}/{}/{} {:.2} ms in {:.1} calls", w.hash, w.tests, w.wide, w.opaque, ms(ticks) / frames, calls as f64 / frames)
            })
            .collect();
        tracing::warn!(
            target: "hwrt",
            "hwrt builder time: {} frames; per frame {:.2} ms on the card in the builder: {}; longest call {:.2} ms; stamps lost {}; the walks by program (top 5 of {}): {}; opaque-path loops in them {} (VICTORY_HWRT_OPAQUE {})",
            frame - since,
            ms(total) / frames,
            kinds.join(", "),
            ms(self.longest),
            self.lost,
            self.walkers.len(),
            if top.is_empty() { "none".to_string() } else { top.join(", ") },
            self.walkers.keys().map(|w| u32::from(w.opaque)).sum::<u32>(),
            if victory_shader::emit::hwrt_opaque() { "on" } else { "off" },
        );
        self.calls = [0; KINDS];
        self.ticks = [0; KINDS];
        self.walkers.clear();
        super::counts::line(frames);
        super::probe::line(frames);
        super::shapes::line(frames);
        self.longest = 0;
        self.lost = 0;
        self.since = Some(frame);
    }
}

/// Before a builder call on title list `list`: its first stamp. The slot
/// for [`after`], if one was had.
pub(crate) fn before(list: This, call: Call) -> Option<usize> {
    let frame = crate::frame::current();
    let (slot, heap) = with(|t| {
        t.look(frame);
        if t.pending.len() >= SLOTS {
            t.lost += 1;
            return None;
        }
        let slot = t.next;
        t.next = (t.next + 1) % SLOTS;
        t.pending.push_back((slot, call, frame, None));
        Some((slot, t.heap.clone()))
    })??;
    crate::list::external(
        list,
        Box::new(move |host| {
            // SAFETY: an open list; a live query heap of 2 * SLOTS stamps.
            unsafe { host.list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32) };
            false
        }),
    );
    Some(slot)
}

/// After the builder call: its second stamp, and both resolved.
pub(crate) fn after(list: This, slot: Option<usize>) {
    let Some(slot) = slot else { return };
    let Some((heap, back)) = with(|t| (t.heap.clone(), t.back.clone())) else {
        return;
    };
    crate::list::external(
        list,
        Box::new(move |host| {
            // SAFETY: an open list; the heap and the buffer live (kept by
            // the list), the slot's 16 bytes inside it. The buffer is in its
            // common state between submissions; a resolve promotes it.
            unsafe {
                host.list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32 + 1);
                host.list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32, 2, &back, 16 * slot as u64);
            }
            host.keep(&back);
            false
        }),
    );
}

/// A walking program, for the walks' time by program: its first shader's
/// hash (16 hex digits), its node tests / of the 64-bit form, and its walk
/// loops the opaque path takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Walker {
    hash: u64,
    tests: u8,
    wide: u8,
    opaque: u8,
}

/// The walking program of the title's pipeline `pipeline`, if it walks.
pub(crate) fn walker(pipeline: This) -> Option<Walker> {
    let (walks, hash) = crate::pipeline::walker(pipeline)?;
    Some(Walker { hash: u64::from_str_radix(hash, 16).unwrap_or(0), tests: walks.tests, wide: walks.wide, opaque: walks.opaque })
}

/// A stamp on host list `host` now (work of ours at the title's place,
/// already on the translating thread): the slot for [`end_on`].
pub(crate) fn begin_on(host: &crate::host::HostList, call: Call) -> Option<usize> {
    begin_walk(host, call, None)
}

/// [`begin_on`], the call a walking program's dispatch (its time is also
/// counted by program).
pub(crate) fn begin_walk(host: &crate::host::HostList, call: Call, walker: Option<Walker>) -> Option<usize> {
    let frame = crate::frame::current();
    let (slot, heap) = with(|t| {
        t.look(frame);
        if t.pending.len() >= SLOTS {
            t.lost += 1;
            return None;
        }
        let slot = t.next;
        t.next = (t.next + 1) % SLOTS;
        t.pending.push_back((slot, call, frame, walker));
        Some((slot, t.heap.clone()))
    })??;
    // SAFETY: an open list; a live query heap of 2 * SLOTS stamps.
    unsafe { host.list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32) };
    Some(slot)
}

/// The second stamp of [`begin_on`]'s slot, both resolved.
pub(crate) fn end_on(host: &crate::host::HostList, slot: Option<usize>) {
    let Some(slot) = slot else { return };
    let Some((heap, back)) = with(|t| (t.heap.clone(), t.back.clone())) else { return };
    // SAFETY: an open list; the heap and the buffer live (kept by the list).
    unsafe {
        host.list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32 + 1);
        host.list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32, 2, &back, 16 * slot as u64);
    }
    host.keep(&back);
}
