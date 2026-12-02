//! Counters of console work the layer does not run (EXP-0040): indirect
//! executions dropped, by the signature's argument kinds, the reason and the
//! program bound; pipeline streams cut short at a subobject type of unknown
//! size; pipelines asked of creation methods that are not written.
//!
//! On unless `VICTORY_DROP_STATS=0`. A summary line every
//! `VICTORY_DROP_STATS_FRAMES` presented frames (600; 0: only at the end) and
//! one at the title's end with the counts since the start, both at warn level
//! so that a bench run's log (`VICTORY_LOG=warn`) has them. What costs: an
//! atomic add per indirect execution and per pipeline stream; a lock and a
//! map entry per dropped execution or cut stream only.
//!
//! Also, always (atomics only, whatever the switch), the figures the KLBF
//! bench card shows ([`card`]): draws and dispatches the title asked for,
//! host pipelines made, title pipelines skipped (left out on purpose) and
//! denied (a shader that does not translate, or the host refused it). Draws
//! run are `crate::draw::drawn()`: asked minus run is every draw dropped,
//! wherever it was dropped; the reasons are in the line above.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use crate::pipeline::Shader;

/// The counters are kept (`VICTORY_DROP_STATS`, on unless "0").
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DROP_STATS").is_none_or(|v| v != "0"))
}

/// Presented frames between summary lines (`VICTORY_DROP_STATS_FRAMES`).
fn period() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_DROP_STATS_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(600)
    })
}

/// Why an indirect execution did not run.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Reason {
    /// The signature is none the host runs (more than one argument, or a
    /// kind it has no translation for: [`crate::signature::plan`]).
    Signature,
    /// The argument buffer is no title buffer.
    NoArguments,
    /// A count buffer is given and is no title buffer.
    NoCount,
    /// The title list records nowhere (no host GPU).
    NoHostList,
    /// Named in `VICTORY_SKIP_PIPELINES` (diagnostics builds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    Skipped,
    /// A stage of the ray-tracing structure builder while it does not run.
    Builder,
    /// No pipeline is set.
    NoPipeline,
    /// The pipeline is left out on purpose (`VICTORY_LEAVE_OUT` and the like).
    LeftOut,
    /// Its host pipeline is still being made (not within the frame's wait).
    BeingMade,
    /// Its host pipeline cannot be made (a shader does not translate, or the
    /// host refused it).
    Failed,
    /// The reflections' miss program, left out.
    MissLeftOut,
    /// The bound pipeline is not of the argument's kind (or the topology does
    /// not fit).
    Mismatch,
    /// The records lie outside the title buffers known.
    ArgumentsOutside,
    /// The count lies outside the title buffers known.
    CountOutside,
    /// The host refused the command signature.
    NoHostSignature,
    /// Mesh draws switched off (`VICTORY_MESH_TEST`).
    MeshOff,
    /// The argument clamp is missing, or the records are not 4-byte aligned.
    NotBounded,
    /// Binding the pipeline and its tables failed, for none of the reasons
    /// below.
    PrepareFailed,
    /// At binding, the pipeline (the sample-mask one) is of another kind.
    BindKind,
    /// The index buffer is in no title buffer.
    NoIndexBuffer,
    /// A descriptor table found no free slots in the host heap.
    NoTableSlots,
    /// Views the shaders need (title memory by address, a root view's table)
    /// without a view heap bound.
    NoViewHeap,
    /// A root UAV with nothing to bind.
    NoRootView,
    /// No free host heap slot for a root view's table.
    NoViewSlot,
    /// Rectangles the host could not expand or draw (no geometry stage).
    Rectangles,
}

impl Reason {
    fn name(self) -> &'static str {
        match self {
            Reason::Signature => "signature not run",
            Reason::NoArguments => "arguments in no title buffer",
            Reason::NoCount => "count in no title buffer",
            Reason::NoHostList => "no host list",
            Reason::Skipped => "skipped (VICTORY_SKIP_PIPELINES)",
            Reason::Builder => "structure builder off",
            Reason::NoPipeline => "no pipeline set",
            Reason::LeftOut => "left out on purpose",
            Reason::BeingMade => "host pipeline being made",
            Reason::Failed => "host pipeline failed",
            Reason::MissLeftOut => "miss program left out",
            Reason::Mismatch => "pipeline not of the kind",
            Reason::ArgumentsOutside => "records outside title buffers",
            Reason::CountOutside => "count outside title buffers",
            Reason::NoHostSignature => "no host signature",
            Reason::MeshOff => "mesh draws off",
            Reason::NotBounded => "not bounded",
            Reason::PrepareFailed => "binding failed",
            Reason::BindKind => "bound pipeline of another kind",
            Reason::NoIndexBuffer => "index buffer in no title buffer",
            Reason::NoTableSlots => "descriptor table found no free slots",
            Reason::NoViewHeap => "no view heap for its views",
            Reason::NoRootView => "root UAV with nothing to bind",
            Reason::NoViewSlot => "no free slot for a root view",
            Reason::Rectangles => "rectangles not drawn",
        }
    }
}

/// A signature's argument kinds (the first six) and its record stride; or a
/// direct draw or dispatch (`direct`, its kind in PC argument numbering).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Shape {
    kinds: [u32; 6],
    count: u32,
    stride: u32,
    direct: bool,
}

impl Shape {
    pub(crate) fn of(stride: u32, args: &[[u32; 4]]) -> Shape {
        let mut kinds = [0; 6];
        for (k, a) in kinds.iter_mut().zip(args) {
            *k = a[0];
        }
        Shape { kinds, count: args.len() as u32, stride, direct: false }
    }

    /// A direct draw (0), indexed draw (1), dispatch (2) or mesh dispatch (10).
    pub(crate) fn direct(kind: u32) -> Shape {
        Shape { kinds: [kind, 0, 0, 0, 0, 0], count: 1, stride: 0, direct: true }
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.direct {
            return f.write_str(match self.kinds[0] {
                0 => "draw",
                1 => "indexed draw",
                2 => "dispatch",
                10 => "mesh dispatch",
                _ => "direct",
            });
        }
        let shown = (self.count as usize).min(self.kinds.len());
        let kinds: Vec<String> = self.kinds[..shown].iter().map(u32::to_string).collect();
        let more = if self.count as usize > shown { "+.." } else { "" };
        let kinds = if kinds.is_empty() { "none".to_owned() } else { kinds.join("+") };
        write!(f, "kinds {kinds}{more} stride {}", self.stride)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    shape: Shape,
    reason: Reason,
    /// The program bound ([`program`]), 0 for none known.
    program: u64,
}

#[derive(Default)]
struct Counts {
    period: HashMap<Key, u64>,
    total: HashMap<Key, u64>,
    /// The containers of each program counted, to name it.
    programs: HashMap<u64, Vec<Arc<Shader>>>,
    /// Pipeline streams cut short, by the type of unknown size: streams and
    /// bytes left unread this period, then the same since the start (up to
    /// the last line).
    cut: HashMap<u32, [u64; 4]>,
    /// Subobjects of unknown size passed over by a size the rest of their
    /// stream fits (`VICTORY_STREAM_SKIP=1`), by type and size: streams.
    fitted: HashMap<(u32, usize), u64>,
}

static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

fn counts<T>(f: impl FnOnce(&mut Counts) -> T) -> T {
    let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    f(c.get_or_insert_with(Counts::default))
}

/// Indirect executions asked and run: this period, since the start.
static EXECUTIONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Pipeline streams parsed: this period, since the start.
static STREAMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Pipelines asked of the device methods 0x1c8 and 0x218 (not written):
/// this period, since the start.
static UNMADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Indirect mesh dispatches of the list method (`dispatch_mesh_x` with an
/// address), dropped: this period, since the start.
static MESH_X: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Presented frames: this period, since the start.
static FRAMES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What the title asked for and the host made, since the start (always
/// counted; [`card`]): draws asked (draws, indexed draws, mesh dispatches and
/// indirect executions of those), dispatches asked (direct and indirect),
/// host pipelines made, title pipelines skipped (left out on purpose, at
/// their first use), title pipelines denied (could not be made), shaders that
/// do not translate.
static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const DRAWS_ASKED: usize = 0;
const DISPATCHES_ASKED: usize = 1;
const MADE: usize = 2;
const SKIPPED: usize = 3;
const DENIED: usize = 4;
const UNTRANSLATED: usize = 5;

/// A draw (`dispatch` false: draw, indexed draw, mesh dispatch, or an
/// indirect execution of one) or a dispatch the title asked for.
pub(crate) fn asked(dispatch: bool) {
    TOTALS[if dispatch { DISPATCHES_ASKED } else { DRAWS_ASKED }].fetch_add(1, Relaxed);
}

/// A host pipeline made (`made`), or one that could not be (denied).
pub(crate) fn pipeline_made(made: bool) {
    TOTALS[if made { MADE } else { DENIED }].fetch_add(1, Relaxed);
}

/// A title pipeline left out on purpose, at its first use.
pub(crate) fn pipeline_skipped() {
    TOTALS[SKIPPED].fetch_add(1, Relaxed);
}

/// A shader that does not translate (its pipelines are denied).
pub(crate) fn shader_untranslated() {
    TOTALS[UNTRANSLATED].fetch_add(1, Relaxed);
}

/// For the KLBF bench card, since the start: draws asked, host pipelines
/// made, title pipelines skipped, title pipelines denied.
#[cfg(windows)]
pub(crate) fn card() -> [u64; 4] {
    [DRAWS_ASKED, MADE, SKIPPED, DENIED].map(|i| TOTALS[i].load(Relaxed))
}

/// The totals as the line shows them, and the values at the last line
/// (for the period's differences).
fn totals_text(total: bool) -> String {
    static LAST: Mutex<[u64; 8]> = Mutex::new([0; 8]);
    #[cfg(windows)]
    let run = [crate::draw::drawn(), crate::draw::dispatched()];
    #[cfg(not(windows))]
    let run = [0, 0];
    let now = [
        TOTALS[DRAWS_ASKED].load(Relaxed),
        run[0],
        TOTALS[DISPATCHES_ASKED].load(Relaxed),
        run[1],
        TOTALS[MADE].load(Relaxed),
        TOTALS[SKIPPED].load(Relaxed),
        TOTALS[DENIED].load(Relaxed),
        TOTALS[UNTRANSLATED].load(Relaxed),
    ];
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let v: [u64; 8] = if total { now } else { std::array::from_fn(|i| now[i].saturating_sub(last[i])) };
    *last = now;
    let pct = |asked: u64, run: u64| if asked > 0 { asked.saturating_sub(run) as f64 * 100.0 / asked as f64 } else { 0.0 };
    format!(
        "draws asked {}, run {} ({:.2} % not run); dispatches asked {}, run {} ({:.2} % not run); host pipelines made {}, \
         title pipelines skipped (left out) {}, denied {}, shaders that do not translate {}",
        v[0],
        v[1],
        pct(v[0], v[1]),
        v[2],
        v[3],
        pct(v[2], v[3]),
        v[4],
        v[5],
        v[6],
        v[7]
    )
}

fn add(pair: &[AtomicU64], at: usize, n: u64) {
    pair[at].fetch_add(n, Relaxed);
    pair[at + 1].fetch_add(n, Relaxed);
}

/// An indirect execution the title asked for, of a draw or (`dispatch`) a
/// dispatch.
pub(crate) fn indirect_asked(dispatch: bool) {
    asked(dispatch);
    if on() {
        add(&EXECUTIONS, 0, 1);
    }
}

/// An indirect execution that ran on the host.
pub(crate) fn indirect_ran() {
    if on() {
        add(&EXECUTIONS, 2, 1);
    }
}

/// A key for the program of `shaders` (0 for none).
fn program(shaders: &[Arc<Shader>]) -> u64 {
    shaders.iter().fold(0u64, |h, s| {
        (h ^ Arc::as_ptr(s) as usize as u64).wrapping_mul(0x100_0000_01b3)
    })
}

/// An indirect execution of a signature of `shape` not run for `reason`,
/// with the title pipeline `pipeline` bound (null: none, or not known).
pub(crate) fn indirect_dropped(shape: Shape, reason: Reason, pipeline: crate::object::This) {
    if !on() {
        return;
    }
    crate::pipeline::shaders_with(pipeline, |shaders| {
        let program = program(shaders);
        counts(|c| {
            let key = Key { shape, reason, program };
            *c.period.entry(key).or_default() += 1;
            if program != 0 && !c.programs.contains_key(&program) {
                c.programs.insert(program, shaders.to_vec());
            }
        });
    });
}

/// A direct draw or dispatch of `kind` (0 draw, 1 indexed draw, 2 dispatch,
/// 10 mesh dispatch) not run for `reason`, with `pipeline` bound.
pub(crate) fn direct_dropped(kind: u32, reason: Reason, pipeline: crate::object::This) {
    indirect_dropped(Shape::direct(kind), reason, pipeline);
}

/// A pipeline stream parsed; `cut`: it was cut short at a subobject of type
/// `kind` with `left` bytes of the stream from it on, unread.
pub(crate) fn stream(cut: Option<(u32, usize)>) {
    if !on() {
        return;
    }
    add(&STREAMS, 0, 1);
    if let Some((kind, left)) = cut {
        counts(|c| {
            let e = c.cut.entry(kind).or_default();
            e[0] += 1;
            e[1] += left as u64;
        });
    }
}

/// A subobject of type `kind`, of no size known, passed over as `size` bytes
/// (the rest of its stream fits only so).
pub(crate) fn stream_fitted(kind: u32, size: usize) {
    if on() {
        counts(|c| *c.fitted.entry((kind, size)).or_default() += 1);
    }
}

/// A pipeline asked of the device method at `slot` that is not written.
pub(crate) fn unmade_pipeline(slot: usize) {
    if on() {
        add(&UNMADE, if slot == 0x218 { 2 } else { 0 }, 1);
    }
}

/// An indirect mesh dispatch of the list method, dropped.
pub(crate) fn mesh_x_dropped() {
    if on() {
        add(&MESH_X, 0, 1);
    }
}

/// A presented frame: the summary line every [`period`] frames.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    add(&FRAMES, 0, 1);
    let every = period();
    if every > 0 && FRAMES[0].load(Relaxed) >= every {
        line(false);
    }
}

/// The title ends: the counts since the start.
pub fn at_exit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if on() {
        ONCE.call_once(|| line(true));
    }
}

/// The programs of the drops counted in `map`: by (shape, reason), most first,
/// each with its programs, most first.
fn groups(map: &HashMap<Key, u64>) -> Vec<((Shape, Reason), u64, Vec<(u64, u64)>)> {
    let mut by: HashMap<(Shape, Reason), (u64, Vec<(u64, u64)>)> = HashMap::new();
    for (k, &n) in map {
        let e = by.entry((k.shape, k.reason)).or_default();
        e.0 += n;
        e.1.push((k.program, n));
    }
    let mut all: Vec<_> = by
        .into_iter()
        .map(|(g, (n, mut programs))| {
            programs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            (g, n, programs)
        })
        .collect();
    all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| format!("{:?}", a.0).cmp(&format!("{:?}", b.0))));
    all
}

/// "stage hash+stage hash" of a program counted.
fn name(programs: &HashMap<u64, Vec<Arc<Shader>>>, program: u64) -> String {
    match programs.get(&program) {
        Some(shaders) if !shaders.is_empty() => {
            shaders.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect::<Vec<_>>().join("+")
        }
        _ => "no program known".to_owned(),
    }
}

/// The text of the drops in `map` (at most 16 groups, 4 programs each).
fn drops_text(map: &HashMap<Key, u64>, programs: &HashMap<u64, Vec<Arc<Shader>>>) -> String {
    let groups = groups(map);
    if groups.is_empty() {
        return "none".to_owned();
    }
    let shown: Vec<String> = groups
        .iter()
        .take(16)
        .map(|((shape, reason), n, progs)| {
            let mut p: Vec<String> = progs.iter().take(4).map(|(id, m)| format!("{} x{m}", name(programs, *id))).collect();
            if progs.len() > 4 {
                p.push(format!("{} more programs", progs.len() - 4));
            }
            format!("{shape}, {}: {n} ({})", reason.name(), p.join(", "))
        })
        .collect();
    let rest = groups.len().saturating_sub(16);
    let more = if rest > 0 { format!("; {rest} more groups") } else { String::new() };
    format!("{}{more}", shown.join("; "))
}

fn line(total: bool) {
    let (frames, asked, ran, streams, unmade, mesh_x) = if total {
        let at = |a: &[AtomicU64], i: usize| a[i].load(Relaxed);
        (at(&FRAMES, 1), at(&EXECUTIONS, 1), at(&EXECUTIONS, 3), at(&STREAMS, 1), [at(&UNMADE, 1), at(&UNMADE, 3)], at(&MESH_X, 1))
    } else {
        let take = |a: &[AtomicU64], i: usize| a[i].swap(0, Relaxed);
        (take(&FRAMES, 0), take(&EXECUTIONS, 0), take(&EXECUTIONS, 2), take(&STREAMS, 0), [take(&UNMADE, 0), take(&UNMADE, 2)], take(&MESH_X, 0))
    };
    let (drops, dropped, cut, fitted) = counts(|c| {
        // This period's counts go into the totals; the line shows one or the other.
        let period = std::mem::take(&mut c.period);
        for (k, n) in &period {
            *c.total.entry(*k).or_default() += n;
        }
        let map = if total { &c.total } else { &period };
        let (direct, indirect): (HashMap<Key, u64>, HashMap<Key, u64>) = map.iter().partition(|(k, _)| k.shape.direct);
        let dropped = [&indirect, &direct].map(|m| m.values().sum::<u64>());
        let drops = [&indirect, &direct].map(|m| drops_text(m, &c.programs));
        let mut cut: Vec<(u32, u64, u64)> = Vec::new();
        for (k, v) in c.cut.iter_mut() {
            v[2] += v[0];
            v[3] += v[1];
            let (n, left) = if total { (v[2], v[3]) } else { (v[0], v[1]) };
            (v[0], v[1]) = (0, 0);
            if n > 0 {
                cut.push((*k, n, left));
            }
        }
        cut.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let cut: Vec<String> = cut.iter().map(|(k, n, left)| format!("type {k}: {n} ({left} bytes unread)")).collect();
        let mut fitted: Vec<String> = c.fitted.iter().map(|((k, s), n)| format!("type {k} as {s} bytes: {n}")).collect();
        fitted.sort();
        (drops, dropped, cut, fitted)
    });
    let when = if total { "since the start".to_owned() } else { format!("over the last {frames} frames") };
    let totals = totals_text(total);
    tracing::warn!(
        "drop stats (EXP-0040) {when}: {totals}; indirect executions {asked}, ran {ran}, dropped {}: [{}]; direct draws and \
         dispatches dropped {}: [{}]; indirect mesh dispatches by address dropped {mesh_x}; pipeline streams \
         {streams}, cut short at a subobject of unknown size: [{}]{}; pipelines asked of creation methods not \
         written: 0x1c8 {}, 0x218 {}{}",
        dropped[0],
        drops[0],
        dropped[1],
        drops[1],
        cut.join("; "),
        if fitted.is_empty() { String::new() } else { format!(", passed over by fit: [{}]", fitted.join("; ")) },
        unmade[0],
        unmade[1],
        if total { format!(" ({frames} frames)") } else { String::new() },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_name_their_kinds_and_stride() {
        assert_eq!(Shape::of(12, &[[105, 0, 60000, 0]]).to_string(), "kinds 105 stride 12");
        assert_eq!(Shape::of(32, &[[100, 4, 0, 0], [2, 0, 0, 0]]).to_string(), "kinds 100+2 stride 32");
        assert_eq!(Shape::of(16, &[]).to_string(), "kinds none stride 16");
        let many = [[106, 0, 0, 0]; 8];
        assert_eq!(Shape::of(4, &many).to_string(), "kinds 106+106+106+106+106+106+.. stride 4");
        // Two signatures of the same kinds and stride are one shape.
        assert_eq!(Shape::of(12, &[[2, 1, 2, 3]]), Shape::of(12, &[[2, 9, 9, 9]]));
        // Direct draws are their own shapes.
        assert_eq!(Shape::direct(10).to_string(), "mesh dispatch");
        assert_ne!(Shape::direct(2), Shape::of(0, &[[2, 0, 0, 0]]));
    }

    #[test]
    fn the_card_counts_what_was_asked_made_skipped_and_denied() {
        // Other tests may count too (one process): differences only grow.
        let before = card();
        asked(false);
        asked(true);
        pipeline_made(true);
        pipeline_made(false);
        pipeline_skipped();
        let after = card();
        for (i, (a, b)) in after.iter().zip(before).enumerate() {
            assert!(*a > b, "figure {i}: {b} -> {a}");
        }
        assert!(totals_text(true).starts_with("draws asked "));
    }

    #[test]
    fn drops_are_grouped_most_first() {
        let a = Shape::of(12, &[[105, 0, 0, 0]]);
        let b = Shape::of(16, &[[0, 0, 0, 0]]);
        let mut map = HashMap::new();
        map.insert(Key { shape: a, reason: Reason::BeingMade, program: 1 }, 3);
        map.insert(Key { shape: a, reason: Reason::BeingMade, program: 2 }, 5);
        map.insert(Key { shape: b, reason: Reason::Mismatch, program: 0 }, 20);
        let g = groups(&map);
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].0, g[0].1), ((b, Reason::Mismatch), 20));
        assert_eq!((g[1].0, g[1].1), ((a, Reason::BeingMade), 8));
        assert_eq!(g[1].2, vec![(2, 5), (1, 3)]);
        let text = drops_text(&map, &HashMap::new());
        assert!(text.starts_with("kinds 0 stride 16, pipeline not of the kind: 20 (no program known x20)"), "{text}");
        assert!(text.contains("kinds 105 stride 12, host pipeline being made: 8"), "{text}");
        assert_eq!(drops_text(&HashMap::new(), &HashMap::new()), "none");
    }
}
