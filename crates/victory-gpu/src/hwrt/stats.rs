//! `VICTORY_HWRT_STATS=1` (RT-0 of native ray tracing): what the title traces
//! and builds, counted on the host, so the mirror can be sized before it is
//! written. Nothing changes: the structure builder's methods are wrapped
//! only to count their arguments (`crate::dxr`), and dispatches of programs
//! that walk structures are counted where they are recorded
//! (`crate::draw`). The translator is not touched.
//!
//! Every `VICTORY_HWRT_STATS_FRAMES` frames (300) one line "hwrt stats",
//! at warn level so that a bench run's `VICTORY_LOG=warn` keeps it, with
//! per-frame means over the window:
//!
//! - ray passes: dispatches of programs with a node test
//!   (`image_bvh_intersect_ray` / `image_bvh64_intersect_ray`), their
//!   threads, how many were indirect (threads not known on the CPU), and
//!   the busiest walking programs by threads (`hash:dispatches:Mthreads:
//!   tests/wide`, wide = 64-bit form);
//! - guest builds: batched build calls, bottom-level builds and refits
//!   (`PERFORM_UPDATE`), top-level builds and refits, rehydrations (static
//!   structures, by element), copies (by mode: clone, compact, other);
//! - sizes: instances, geometries (triangles and boxes), triangles (index
//!   count / 3, or vertex count / 3 without indices), vertex bytes as
//!   described, result bytes as the builder told the title (its prebuild
//!   answer for the input shape, where seen), compacted-size requests;
//! - distinct structures named in the window (bottom and top destinations)
//!   and the most top-level destinations built in one frame (how many
//!   TLASes a frame has: near, far, ...).

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::OnceLock;

/// `VICTORY_HWRT_STATS=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_STATS"))
}

/// `VICTORY_HWRT_STATS_FRAMES`: frames a line covers (300; at least 1).
pub(crate) fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| parse_every(std::env::var("VICTORY_HWRT_STATS_FRAMES").ok().as_deref()))
}

fn parse_every(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(300).max(1)
}

/// What one batched build call asks for, as `crate::dxr` reads it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Builds {
    /// Elements that are not a plausible build description.
    pub(crate) unread: u64,
    pub(crate) bottom: u64,
    pub(crate) bottom_refits: u64,
    pub(crate) top: u64,
    pub(crate) top_refits: u64,
    pub(crate) instances: u64,
    pub(crate) geometries: u64,
    pub(crate) box_geometries: u64,
    pub(crate) triangles: u64,
    pub(crate) vertex_bytes: u64,
    /// Bottom levels whose geometry descriptions could not be read.
    pub(crate) geometry_unread: u64,
    /// The maximum result size the builder told the title, summed.
    pub(crate) result_bytes: u64,
    /// Builds whose size the builder was not seen to tell.
    pub(crate) result_unknown: u64,
    pub(crate) compactions: u64,
    pub(crate) bottom_dests: Vec<u64>,
    pub(crate) top_dests: Vec<u64>,
}

impl Builds {
    fn add(&mut self, b: &Builds) {
        self.unread += b.unread;
        self.bottom += b.bottom;
        self.bottom_refits += b.bottom_refits;
        self.top += b.top;
        self.top_refits += b.top_refits;
        self.instances += b.instances;
        self.geometries += b.geometries;
        self.box_geometries += b.box_geometries;
        self.triangles += b.triangles;
        self.vertex_bytes += b.vertex_bytes;
        self.geometry_unread += b.geometry_unread;
        self.result_bytes += b.result_bytes;
        self.result_unknown += b.result_unknown;
        self.compactions += b.compactions;
    }
}

/// What a walking program's code holds, from `crate::pipeline`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Walks {
    /// Node-test instructions in its code.
    pub(crate) tests: u8,
    /// Of them, the 64-bit form.
    pub(crate) wide: u8,
    /// The 64-bit walk loops the opaque path takes (`VICTORY_HWRT_OPAQUE=1`):
    /// narrowing, no texture reads (`victory_shader::hwrt::Walk`).
    pub(crate) opaque: u8,
}

#[derive(Debug, Default, Clone, Copy)]
struct Walker {
    walks: Walks,
    dispatches: u64,
    indirect: u64,
    threads: u64,
}

/// Copy modes of `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE`: clone,
/// compact, anything else.
const COPY_KINDS: usize = 3;

#[derive(Default)]
struct Window {
    /// The frame the window began at (`None`: nothing counted yet).
    start: Option<u64>,
    batched_calls: u64,
    prebuild_calls: u64,
    rehydrate_calls: u64,
    rehydrated: u64,
    copies: [u64; COPY_KINDS],
    builds: Builds,
    bottoms: HashSet<u64>,
    tops: HashSet<u64>,
    /// The frame `tops_now` counts, and the most seen in one frame.
    tops_frame: u64,
    tops_now: HashSet<u64>,
    tops_most: usize,
    walkers: HashMap<String, Walker>,
}

/// Run totals beside the window.
#[derive(Default)]
struct Totals {
    lines: u64,
    builds: Builds,
    dispatches: u64,
}

#[derive(Default)]
struct State {
    window: Window,
    totals: Totals,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State, u64) -> R) -> R {
    let frame = crate::frame::current();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| {
        tracing::warn!(
            frames = every(),
            "VICTORY_HWRT_STATS=1: counting ray passes and the structure builder's calls (line \"hwrt stats\")"
        );
        State::default()
    });
    if let Some(line) = state.roll(frame, every()) {
        tracing::warn!(target: "hwrt", "{line}");
    }
    f(state, frame)
}

impl State {
    /// The line for a window that is over at `frame`, and a new window.
    fn roll(&mut self, frame: u64, every: u64) -> Option<String> {
        let start = *self.window.start.get_or_insert(frame);
        if frame < start + every {
            return None;
        }
        let done = std::mem::take(&mut self.window);
        self.window.start = Some(frame);
        self.totals.lines += 1;
        self.totals.builds.add(&done.builds);
        self.totals.dispatches += done.walkers.values().map(|w| w.dispatches + w.indirect).sum::<u64>();
        Some(line(&done, frame - start, &self.totals))
    }
}

/// The text of one window's line, per-frame means over `frames`.
fn line(w: &Window, frames: u64, totals: &Totals) -> String {
    let frames = frames.max(1);
    let per = |n: u64| n as f64 / frames as f64;
    let mb = |n: u64| n as f64 / frames as f64 / (1 << 20) as f64;
    let b = &w.builds;
    let dispatches: u64 = w.walkers.values().map(|x| x.dispatches).sum();
    let indirect: u64 = w.walkers.values().map(|x| x.indirect).sum();
    let threads: u64 = w.walkers.values().map(|x| x.threads).sum();
    let mut busiest: Vec<(&String, &Walker)> = w.walkers.iter().collect();
    busiest.sort_by(|a, b| b.1.threads.cmp(&a.1.threads).then(b.1.dispatches.cmp(&a.1.dispatches)).then(a.0.cmp(b.0)));
    let top: Vec<String> = busiest
        .iter()
        .take(6)
        .map(|(hash, x)| {
            format!(
                "{hash}:{:.1}:{:.2}M:{}/{}{}",
                per(x.dispatches + x.indirect),
                x.threads as f64 / frames as f64 / 1e6,
                x.walks.tests,
                x.walks.wide,
                if x.indirect > 0 { ":ind" } else { "" }
            )
        })
        .collect();
    format!(
        "hwrt stats: {frames} frames; per frame: ray passes {:.1} ({:.1} indirect), {:.2}M threads, {} walking programs [{}]; \
         batched calls {:.1}, bottom builds {:.1}, bottom refits {:.1}, top builds {:.1}, top refits {:.1}, \
         rehydrated {:.2} in {:.2} calls, copies clone/compact/other {:.2}/{:.2}/{:.2}, prebuild asks {:.1}; \
         instances {:.0}, geometries {:.1} ({:.1} boxes), triangles {:.0}, vertex MB {:.2}, result MB told {:.2} \
         ({:.1} not told), compacted-size asks {:.1}, unread {}/{}; in the window: {} bottom and {} top structures, \
         at most {} top-level structures in one frame; run: {} lines, {} ray passes, {} bottom builds, {} top builds, {} triangles",
        per(dispatches + indirect),
        per(indirect),
        threads as f64 / frames as f64 / 1e6,
        w.walkers.len(),
        top.join(" "),
        per(w.batched_calls),
        per(b.bottom - b.bottom_refits.min(b.bottom)),
        per(b.bottom_refits),
        per(b.top - b.top_refits.min(b.top)),
        per(b.top_refits),
        per(w.rehydrated),
        per(w.rehydrate_calls),
        per(w.copies[0]),
        per(w.copies[1]),
        per(w.copies[2]),
        per(w.prebuild_calls),
        per(b.instances),
        per(b.geometries),
        per(b.box_geometries),
        per(b.triangles),
        mb(b.vertex_bytes),
        mb(b.result_bytes),
        per(b.result_unknown),
        per(b.compactions),
        b.unread,
        b.geometry_unread,
        w.bottoms.len(),
        w.tops.len(),
        w.tops_most,
        totals.lines,
        totals.dispatches,
        totals.builds.bottom,
        totals.builds.top,
        totals.builds.triangles,
    )
}

impl Window {
    fn batched(&mut self, frame: u64, b: Builds) {
        self.batched_calls += 1;
        self.bottoms.extend(b.bottom_dests.iter().copied());
        self.tops.extend(b.top_dests.iter().copied());
        if self.tops_frame != frame {
            self.tops_frame = frame;
            self.tops_now.clear();
        }
        self.tops_now.extend(b.top_dests.iter().copied());
        self.tops_most = self.tops_most.max(self.tops_now.len());
        self.builds.add(&b);
    }

    fn walked(&mut self, hash: &str, walks: Walks, threads: Option<u64>) {
        let w = match self.walkers.get_mut(hash) {
            Some(w) => w,
            None => self.walkers.entry(hash.to_owned()).or_default(),
        };
        w.walks = walks;
        match threads {
            Some(t) => {
                w.dispatches += 1;
                w.threads += t;
            }
            None => w.indirect += 1,
        }
    }
}

/// A batched build call, as `crate::dxr` read it.
pub(crate) fn batched(b: Builds) {
    with(|s, frame| s.window.batched(frame, b));
}

/// A prebuild-size question.
pub(crate) fn prebuild() {
    with(|s, _| s.window.prebuild_calls += 1);
}

/// A batched rehydration of `elements` static structures.
pub(crate) fn rehydrate(elements: u32) {
    with(|s, _| {
        s.window.rehydrate_calls += 1;
        s.window.rehydrated += u64::from(elements);
    });
}

/// A structure copy in `mode`.
pub(crate) fn copy(mode: u32) {
    with(|s, _| s.window.copies[(mode as usize).min(COPY_KINDS - 1)] += 1);
}

/// A dispatch of a program that walks structures: `threads` when known
/// (direct dispatches), `None` for an indirect one.
pub(crate) fn walked(hash: &str, walks: Walks, threads: Option<u64>) {
    with(|s, _| s.window.walked(hash, walks, threads));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_length_is_read_with_a_floor() {
        assert_eq!(parse_every(None), 300);
        assert_eq!(parse_every(Some(" 60 ")), 60);
        assert_eq!(parse_every(Some("0")), 1);
        assert_eq!(parse_every(Some("x")), 300);
    }

    fn builds(bottom: u64, refits: u64, top: u64, tops: &[u64]) -> Builds {
        Builds {
            bottom,
            bottom_refits: refits,
            top,
            instances: 10 * top,
            triangles: 100 * bottom,
            bottom_dests: (0..bottom).map(|k| 0x1000 * (k + 1)).collect(),
            top_dests: tops.to_vec(),
            ..Builds::default()
        }
    }

    #[test]
    fn a_line_covers_its_window_in_means_per_frame() {
        let mut s = State::default();
        assert_eq!(s.roll(100, 10), None);
        s.window.batched(100, builds(4, 1, 2, &[0xa00, 0xb00]));
        s.window.batched(101, builds(2, 2, 1, &[0xa00]));
        s.window.batched(101, builds(0, 0, 1, &[0xc00]));
        let walks = Walks { tests: 2, wide: 2, opaque: 0 };
        s.window.walked("f607780aa8e502d0", walks, Some(4_000_000));
        s.window.walked("f607780aa8e502d0", walks, Some(4_000_000));
        s.window.walked("559d9f0184e15fe3", Walks { tests: 2, wide: 0, opaque: 0 }, None);
        assert_eq!(s.roll(109, 10), None);
        let line = s.roll(110, 10).expect("a line");
        assert!(line.starts_with("hwrt stats: 10 frames;"), "{line}");
        assert!(line.contains("ray passes 0.3 (0.1 indirect), 0.80M threads, 2 walking programs"), "{line}");
        assert!(line.contains("[f607780aa8e502d0:0.2:0.80M:2/2 559d9f0184e15fe3:0.1:0.00M:2/0:ind]"), "{line}");
        assert!(line.contains("bottom builds 0.3, bottom refits 0.3, top builds 0.4"), "{line}");
        assert!(line.contains("triangles 60,") || line.contains("triangles 60 "), "{line}");
        assert!(line.contains("4 bottom and 3 top structures, at most 2 top-level structures in one frame"), "{line}");
        assert!(line.contains("run: 1 lines, 3 ray passes, 6 bottom builds, 4 top builds, 600 triangles"), "{line}");
        // A new window, empty.
        assert_eq!(s.window.start, Some(110));
        assert!(s.window.walkers.is_empty() && s.window.batched_calls == 0);
    }
}
