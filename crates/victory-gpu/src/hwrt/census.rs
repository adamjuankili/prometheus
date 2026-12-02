//! `VICTORY_HWRT_CENSUS=1` (full RT-4, EXP-0115): which programs touch title
//! memory by address, the guest structures' home. Before the builder's
//! dispatches can be left out, nothing but the rewritten walkers may read
//! what it builds; this says who does.
//!
//! Every `VICTORY_HWRT_STATS_FRAMES` frames (300) one line "hwrt census":
//! per frame the dispatches by address of the builder's programs, of the
//! walkers, and of every other program (by shader hash, its dispatches that
//! only read and those that store), and the other programs seen in the run.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// `VICTORY_HWRT_CENSUS=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_CENSUS"))
}

/// What a dispatch by address is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Builder,
    Walker,
    Other,
}

#[derive(Default)]
struct Census {
    since: Option<u64>,
    builder: u64,
    walkers: u64,
    /// Other programs in the window: (dispatches that read, that store).
    others: BTreeMap<String, (u64, u64)>,
    /// Every other program of the run.
    run: BTreeMap<String, (u64, u64)>,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// A dispatch by address of program `hash`, of `kind`, that `stores` or not.
pub(crate) fn note(kind: Kind, hash: &str, stores: bool) {
    let frame = crate::frame::current();
    let mut guard = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.get_or_insert_with(Census::default);
    let since = *c.since.get_or_insert(frame);
    match kind {
        Kind::Builder => c.builder += 1,
        Kind::Walker => c.walkers += 1,
        Kind::Other => {
            for map in [&mut c.others, &mut c.run] {
                let e = map.entry(hash.to_owned()).or_default();
                if stores {
                    e.1 += 1;
                } else {
                    e.0 += 1;
                }
            }
        }
    }
    if frame < since + super::stats::every() {
        return;
    }
    let frames = (frame - since).max(1) as f64;
    let others: u64 = c.others.values().map(|e| e.0 + e.1).sum();
    let list = |m: &BTreeMap<String, (u64, u64)>| m.iter().map(|(h, e)| format!("{h}:{}/{}", e.0, e.1)).collect::<Vec<_>>().join(" ");
    tracing::warn!(
        target: "hwrt",
        "hwrt census: {} frames; per frame dispatches by address: builder {:.1}, walkers {:.1}, others {:.1}; others in the window (reads/stores) [{}]; others in the run {} [{}]",
        frame - since,
        c.builder as f64 / frames,
        c.walkers as f64 / frames,
        others as f64 / frames,
        list(&c.others),
        c.run.len(),
        list(&c.run),
    );
    c.builder = 0;
    c.walkers = 0;
    c.others.clear();
    c.since = Some(frame);
}
