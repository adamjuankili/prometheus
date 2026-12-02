//! RT-1b of native ray tracing (`VICTORY_HWRT=1`): host acceleration
//! structures that mirror the title's, recorded on the title's own list at
//! the position of its builder's call, after the builder's dispatches.
//!
//! - **Bottom levels** ([`bottom`], [`rehydrated`]): the decode pass
//!   ([`super::decode`]) writes the guest structure's triangles in the
//!   linear layout (two primitives a 64-byte node from the structure's
//!   start) into a vertex buffer of the entry's, and the host's builder
//!   makes a BLAS of it: a title build or a rehydration is a host build; a
//!   title update (`PERFORM_UPDATE`) of the same size an update of the host
//!   one, except every [`MOST_REFITS`] updates. Built ones are kept by the
//!   guest address, as `Arc`s.
//! - **Copies** ([`copied`]): the title builds at A, copies to B (the
//!   compacted size) and its instances name B. The structure's bytes are
//!   moved whole, so node pointers stay: B gets A's host BLAS.
//! - **Top levels** ([`top`]): from the instance descriptions the title
//!   passed (CPU memory): the transform, `InstanceID` = slot, the mask,
//!   `FORCE_NON_OPAQUE`, the host BLAS of the named guest one (inactive, and
//!   the context not valid, where there is none), rebuilt at every call.
//!   The last [`contexts_n`] top levels built are the contexts walkers bind
//!   (section 5a of the native-RT design).
//!
//! Correct first: no compaction yet, one scratch buffer with a barrier
//! between builds, a budget instead of eviction. Every
//! `VICTORY_HWRT_STATS_FRAMES` frames a line "hwrt mirror".
//!
//! shortcut: the guest's sizes for a bottom level come from what its
//! builder told the title for the input shape (prebuild); a build whose
//! size was not told is not mirrored. Statics take their unpacked size from
//! their packed header.

// The binding half (`root_parameters`, `bind`, `contexts`, `table`) is
// called once RT-2's rewritten walkers exist (`HostShader::hwrt`).
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use super::decode::{self, Decoder};
use crate::host::HostList;
use crate::object::This;

/// Updates of a bottom level before the next is a build.
pub(crate) const MOST_REFITS: u32 = 16;
/// Frames a replaced host BLAS lives on (`VICTORY_HWRT_KEEP_REPLACED`).
const REPLACED_FRAMES: u64 = 8;
/// Top levels walkers can bind at once, at most (root SRVs `t0`-`t7,
/// space900` with `VICTORY_HWRT_CONTEXTS=8`).
pub(crate) const MOST_CONTEXTS: usize = 8;

/// Top levels walkers bind at once: 4 (`t0`-`t3, space900`), or 8 with
/// `VICTORY_HWRT_CONTEXTS=8` (the translator's switch).
pub(crate) fn contexts_n() -> usize {
    (victory_shader::emit::hwrt_contexts() as usize).min(MOST_CONTEXTS)
}

/// `VICTORY_HWRT_MB`: host structure bytes kept at most (2048).
fn budget() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_HWRT_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2048u64)
    }) << 20
}

struct Card {
    device: ID3D12Device5,
    decoder: Decoder,
    /// `VICTORY_HWRT_SLOTS=1`: the slots pass, if it compiled.
    slotter: Option<super::slots::Slotter>,
    /// RT-4's put pass (`VICTORY_HWRT_DIRECT=1`), if it compiled.
    putter: Option<super::put::Putter>,
    /// `VICTORY_HWRT_NATIVE_BUILD=1`: the load pass, if it compiled.
    loader: Option<super::load::Loader>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Card {}
// SAFETY: as above.
unsafe impl Sync for Card {}

/// The host side, once: the switch, the title's builder, ray tracing tier
/// 1.1, the decode pass. Says once why not.
fn card() -> Option<&'static Card> {
    static CARD: OnceLock<Option<Card>> = OnceLock::new();
    CARD.get_or_init(|| {
        if !super::on() {
            return None;
        }
        let why = |what: &str| {
            tracing::warn!("VICTORY_HWRT=1: no host ray-tracing structures: {what}");
            None
        };
        if !crate::pipeline::builder_allowed() {
            return why("the title's builder is off (VICTORY_BVH_BUILDER=1 makes the structures they mirror)");
        }
        let host = crate::host::host()?;
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a capability query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                std::mem::size_of_val(&o5) as u32,
            )
        };
        if asked.is_err() || o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            return why("the card has no ray tracing tier 1.1");
        }
        let Ok(device) = host.device.cast::<ID3D12Device5>() else {
            return why("no ID3D12Device5");
        };
        let decoder = match decode::make(&host.device) {
            Ok(d) => d,
            Err(e) => return why(&format!("the decode pass does not compile ({e})")),
        };
        tracing::warn!(tier = o5.RaytracingTier.0, mb = budget() >> 20, "VICTORY_HWRT=1: host ray-tracing structures mirror the title's");
        let slotter = if super::slots_on() {
            match super::slots::make(&host.device) {
                Ok(s) => {
                    tracing::warn!("VICTORY_HWRT_SLOTS=1: host instances name the guest top level's slots");
                    Some(s)
                }
                Err(e) => {
                    tracing::warn!("VICTORY_HWRT_SLOTS=1: the slots pass does not compile ({e}): instances keep their descriptions' index");
                    None
                }
            }
        } else {
            None
        };
        let putter = if super::direct_on() {
            match super::put::make(&host.device) {
                Ok(p) => {
                    tracing::warn!("VICTORY_HWRT_DIRECT=1: the host writes the title's top levels; its builder leaves them out");
                    Some(p)
                }
                Err(e) => {
                    tracing::warn!("VICTORY_HWRT_DIRECT=1: the put pass does not compile ({e}); the title's builder builds its top levels");
                    None
                }
            }
        } else {
            None
        };
        let loader = if super::native_on() {
            super::load::make(&host.device).map_err(|e| tracing::warn!("VICTORY_HWRT_NATIVE_BUILD=1: the load pass does not compile ({e}); the title's builder builds")).ok()
        } else {
            None
        };
        if loader.is_some() {
            tracing::warn!("VICTORY_HWRT_NATIVE_BUILD=1: bottom levels written by the host from the build inputs; the builder leaves them out");
        }
        // VICTORY_HWRT_TRACE: inactive slots left out of the hardware's structures.
        decode::SPREAD_EMPTY.store(super::trace_on(), std::sync::atomic::Ordering::Relaxed);
        Some(Card { device, decoder, slotter, putter, loader })
    })
    .as_ref()
}

/// A host BLAS of a guest bottom level.
pub(crate) struct Blas {
    result: ID3D12Resource,
    pub(crate) gpu: u64,
    bytes: u64,
    /// Its triangles' buffer (kept for updates) and its size.
    vertices: Option<ID3D12Resource>,
    vertex_bytes: u64,
    primitives: u32,
    nodes: u32,
    update: bool,
    refits: u32,
    /// Built `PREFER_FAST_TRACE` (`VICTORY_HWRT_TRACE_BUILDS`): its updates keep the flag.
    trace: bool,
    pub(crate) frame: u64,
    /// Pages of the guest structure that had no copy on the card when it
    /// was decoded: its triangles there are missing.
    pub(crate) missing: u32,
    /// The last frame a top level named it (eviction goes by it).
    last_used: std::sync::atomic::AtomicU64,
    /// A top level named it since it was built or updated (an update of one
    /// no top level named is work no ray used: the count says how much).
    named: std::sync::atomic::AtomicBool,
}

impl Blas {
    /// Bytes of the card it holds.
    fn held(&self) -> u64 {
        self.bytes + self.vertices.as_ref().map_or(0, |_| self.vertex_bytes)
    }

    fn used(&self, frame: u64) {
        self.last_used.store(frame, std::sync::atomic::Ordering::Relaxed);
        self.named.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn last_used(&self) -> u64 {
        self.last_used.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// A static BLAS built for compaction: its compacted size lands in slot
/// `slot` of the read-back ring, readable from frame `due`.
struct Compaction {
    dest: u64,
    blas: std::sync::Weak<Blas>,
    slot: u32,
    due: u64,
}

/// Slots of the compacted-size ring (8 bytes each).
const POSTBUILD_SLOTS: u32 = 4096;
/// Frames between a copy recorded and its reading (its list has run).
const WAIT: u64 = 12;
/// Frames a static decoded with missing pages waits before it is decoded
/// again.
const RETRY_FRAMES: u64 = 30;
/// Statics decoded again at one top-level build, at most.
const RETRIES_AT_ONCE: usize = 4;
/// Statics remembered (to decode again after an eviction), at most.
const STATICS_MOST: usize = 1 << 16;

/// The compacted-size ring: a buffer the builder writes (unordered access)
/// and its read-back twin, mapped.
struct Postbuild {
    card: ID3D12Resource,
    back: ID3D12Resource,
    data: *const u8,
    next: u32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Blas {}
// SAFETY: as above.
unsafe impl Sync for Blas {}

struct Tlas {
    result: ID3D12Resource,
    gpu: u64,
    bytes: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Tlas {}

/// One top level walkers may bind (the HWRT table's context, design 5a).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Context {
    pub(crate) guest: u64,
    pub(crate) gpu: u64,
    pub(crate) valid: bool,
    pub(crate) instances: u32,
    pub(crate) frame: u64,
}

#[derive(Debug, Default, Clone, Copy)]
struct Counts {
    built: u64,
    updated: u64,
    /// Of those, of host BLASes no top level named since their last build
    /// or update.
    updated_unnamed: u64,
    statics: u64,
    copies: u64,
    tops: u64,
    tops_valid: u64,
    /// Top levels the walkers' contexts let go of in the frame they were
    /// built (more top levels in a frame than [`contexts_n`]: the walks that
    /// trace one of those walk the title's structures in software).
    contexts_dropped: u64,
    /// Top levels the title copied (a context for the copy too).
    top_copies: u64,
    /// VICTORY_HWRT_TRACE_BUILDS: fast-trace rebuilds.
    upgraded: u64,
    /// VICTORY_HWRT_GEOMETRY: instances written FORCE_OPAQUE.
    forced_opaque: u64,
    mixed_instances: u64,
    mixed_opaque_triangles: u64,
    mixed_triangles: u64,
    instances: u64,
    unmirrored: u64,
    unmirrored_partial: u64,
    no_size: u64,
    no_pages: u64,
    partial: u64,
    over_budget: u64,
    builder_off: u64,
    failed: u64,
    primitives: u64,
    evicted: u64,
    retried: u64,
    compacted: u64,
    compacted_saved: u64,
    /// Builds whose title list records nowhere (no host list, not thin).
    no_list: u64,
    /// `VICTORY_HWRT_SLOTS`: top levels whose instances name the builder's
    /// slots.
    slotted: u64,
    /// `VICTORY_HWRT_LAZY`: refits put off, and host updates done when a top
    /// level named them.
    put_off: u64,
    done_named: u64,
    /// Rebuilds into the host BLAS's own buffers.
    reused: u64,
    /// RT-4: top levels the host wrote itself, and those it could not (its
    /// pages not on the card).
    direct_tops: u64,
    direct_failed: u64,
    /// `VICTORY_HWRT_NATIVE_BUILD`: bottom levels the host wrote from the
    /// inputs, copies of them it wrote again, those it could not.
    native: u64,
    native_copies: u64,
    native_failed: u64,
    /// Bottom-level builds whose size the builder was asked for again (the
    /// title was not told one for those inputs).
    asked_size: u64,
}

#[derive(Default)]
struct Mirror {
    blases: HashMap<u64, Arc<Blas>>,
    tlases: HashMap<u64, Tlas>,
    empty: Option<Tlas>,
    placeholder: Option<Tlas>,
    scratch: Option<(ID3D12Resource, u64)>,
    /// Bytes of host structures held.
    bytes: u64,
    contexts: Vec<Context>,
    counts: Counts,
    since: Option<u64>,
    /// Static structures seen, by address: their size in nodes (to decode
    /// one again after it was evicted or decoded with missing pages).
    statics: HashMap<u64, u32>,
    /// Statics to decode again, from a frame on.
    retry: std::collections::VecDeque<(u64, u64)>,
    retrying: std::collections::HashSet<u64>,
    postbuild: Option<Postbuild>,
    compactions: std::collections::VecDeque<Compaction>,
    /// `VICTORY_HWRT_COMPARE`: rays waiting for the next build of their
    /// top level, and a pass recorded and waiting to be read.
    compare_wait: Option<(u64, Vec<super::compare::Ray>)>,
    compare_run: Option<CompareRun>,
    /// `VICTORY_HWRT_LAZY`: dynamic structures the title refitted since
    /// their host BLAS was last updated.
    pending: std::collections::HashSet<u64>,
    /// `VICTORY_HWRT_SLOTS`: per guest top level, the slots pass's host
    /// descriptions and ids buffers and how many descriptions they hold.
    slot_buffers: HashMap<u64, (ID3D12Resource, ID3D12Resource, u64)>,
    /// RT-4 (`VICTORY_HWRT_DIRECT=1`): the table of bottom levels the decode
    /// pass writes and the put pass reads ([`super::put::ENTRY_BYTES`] an
    /// entry), and each guest bottom level's entry by address.
    bottoms: Option<(ID3D12Resource, u64)>,
    entries: HashMap<u64, u32>,
    /// `VICTORY_HWRT_NATIVE_BUILD`: per bottom level the host wrote, what
    /// it was written from (a copy of it is written again from the same).
    native_inputs: HashMap<u64, Native>,
    /// `VICTORY_HWRT_GEOMETRY`: guest bottom levels whose geometries the title
    /// marked all opaque (`D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE`).
    opaque: std::collections::HashSet<u64>,
    /// (the census) Bottom levels with opaque and other geometry both: (opaque triangles, all).
    mixed: HashMap<u64, (u64, u64)>,
    /// `VICTORY_HWRT_TRACE_BUILDS`: fast-trace rebuilds this frame (frame, count).
    upgrades: (u64, u32),
    /// `VICTORY_HWRT_KEEP_REPLACED`: host BLASes replaced, with the frame, kept alive.
    replaced: std::collections::VecDeque<(u64, Arc<Blas>)>,
}

/// Entries of the table of bottom levels (2 MiB).
const ENTRIES: u32 = 1 << 16;

impl Mirror {
    /// `VICTORY_HWRT_TRACE_BUILDS`: whether one more fast-trace rebuild fits this frame's budget
    /// ([`super::trace_upgrades`]), taking it.
    fn take_upgrade(&mut self, frame: u64) -> bool {
        if self.upgrades.0 != frame {
            self.upgrades = (frame, 0);
        }
        if self.upgrades.1 >= super::trace_upgrades() {
            return false;
        }
        self.upgrades.1 += 1;
        self.counts.upgraded += 1;
        true
    }

    /// `VICTORY_HWRT_LAZY`: a refit of `dest` put off, when a host BLAS
    /// mirrors it as a dynamic structure (else it is built now).
    fn put_off(&mut self, dest: u64) -> bool {
        if !self.blases.get(&dest).is_some_and(|b| b.update) {
            return false;
        }
        self.pending.insert(dest);
        self.counts.put_off += 1;
        true
    }

    /// The structures `descs` name whose refits were put off, with their
    /// sizes in nodes; no longer put off.
    fn due_named(&mut self, descs: &[super::check::Desc]) -> Vec<(u64, u32, u32)> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for d in descs {
            if d.mask != 0
                && self.pending.remove(&d.blas)
                && let Some(b) = self.blases.get(&d.blas)
            {
                // An update keeps the size (and v3 leaves) of what it updates.
                out.push((d.blas, b.nodes, if super::leaves_on() { b.primitives / 2 } else { 0 }));
            }
        }
        out
    }

    /// The table of bottom levels, made once (zeros: no root).
    fn bottoms(&mut self, card: &Card) -> Option<(ID3D12Resource, u64)> {
        if self.bottoms.is_none() {
            let buffer = card_buffer(&card.device, u64::from(ENTRIES) * super::put::ENTRY_BYTES, D3D12_RESOURCE_STATE_COMMON)?;
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.bottoms = Some((buffer, gpu));
        }
        self.bottoms.clone()
    }

    /// The entry of the guest bottom level at `dest`, given one if there is
    /// room (an address keeps its entry: a structure built again there has
    /// its header written again by the decode pass).
    fn entry(&mut self, dest: u64) -> Option<u32> {
        if let Some(&e) = self.entries.get(&dest) {
            return Some(e);
        }
        let next = self.entries.len() as u32;
        if next >= ENTRIES {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(ENTRIES, "VICTORY_HWRT_DIRECT=1: the table of bottom levels is full; later ones have no root in the host's top levels"));
            return None;
        }
        self.entries.insert(dest, next);
        Some(next)
    }
}

/// A compare pass recorded: its rays (with the title's answers), the rays
/// dropped, its output's read-back mapping, readable from frame `due`.
struct CompareRun {
    frame: u64,
    due: u64,
    tlas: u64,
    rays: Vec<super::compare::Ray>,
    dropped: usize,
    back: ID3D12Resource,
    data: *const u8,
}

/// The compare pass, made once (DXC).
fn compare_pass() -> Option<&'static super::compare::Pass> {
    static PASS: OnceLock<Option<super::compare::Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = crate::host::host()?;
        match super::compare::make(&host.device) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_HWRT_COMPARE: the compare pass does not compile (DXC, cs_6_5): no compare line");
                None
            }
        }
    })
    .as_ref()
}

/// `VICTORY_HWRT_COMPARE`: rays for the next host build of the top level
/// at `tlas` (`crate::hwrt::check`); a newer set replaces a waiting one.
pub(crate) fn queue_compare(tlas: u64, rays: Vec<super::compare::Ray>) {
    if card().is_none() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("VICTORY_HWRT_COMPARE needs the host's structures (VICTORY_HWRT=1 with the builder): no compare line"));
        return;
    }
    with(|m| m.compare_wait = Some((tlas, rays)));
}

// SAFETY: D3D12 objects are free-threaded; all access is under the mutex.
unsafe impl Send for Mirror {}

static MIRROR: Mutex<Option<Mirror>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Mirror) -> R) -> R {
    let mut guard = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let m = guard.get_or_insert_with(Mirror::default);
    let frame = crate::frame::current();
    let since = *m.since.get_or_insert(frame);
    static EVERY: OnceLock<u64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_HWRT_STATS_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(300u64).max(1)
    });
    if frame >= since + every {
        let c = std::mem::take(&mut m.counts);
        let per = |n: u64| n as f64 / (frame - since) as f64;
        tracing::warn!(
            target: "hwrt",
            "hwrt mirror: {} frames; per frame: bottom levels built {:.1}, updated {:.1} ({:.1} of them named by no top level since their last; refits put off {:.1}, updated when named {:.1}; rebuilds in their own buffers {:.1}, fast-trace rebuilds {:.1}), statics {:.2}, copies {:.1}, primitives {:.0}; \
             top levels {:.1} ({:.1} valid, {:.1} by the builder's slots, {:.1} let go of by the walkers' {} contexts in their own frame, {:.1} copied by the title), instances {:.0} ({:.0} FORCE_OPAQUE by the title's geometry flags, {:.0} with opaque and other geometry both, {:.0} % of their triangles opaque, {:.1} not mirrored, {:.1} of them decoded with pages missing; a top level with one not mirrored has no valid context: its walks step in software); sizes asked of the builder {:.1}; not mirrored: no size {:.1}, \
             not on the card {:.1}, partial {:.1}, over budget {:.1}, builder resting {:.1}, no list {:.1}, failed {:.1}; evicted {:.1}, statics decoded again {:.2}, \
             compacted {:.2} ({:.1} MB saved in the window); top levels written by the host {:.1} ({:.1} could not be); bottom levels written by the host {:.1} (copies {:.1}, could not be {:.1}); \
             held: {} BLAS, {} TLAS, {} MB of {} MB; {}",
            frame - since,
            per(c.built),
            per(c.updated),
            per(c.updated_unnamed),
            per(c.put_off),
            per(c.done_named),
            per(c.reused),
            per(c.upgraded),
            per(c.statics),
            per(c.copies),
            per(c.primitives),
            per(c.tops),
            per(c.tops_valid),
            per(c.slotted),
            per(c.contexts_dropped),
            contexts_n(),
            per(c.top_copies),
            per(c.instances),
            per(c.forced_opaque),
            per(c.mixed_instances),
            100.0 * c.mixed_opaque_triangles as f64 / c.mixed_triangles.max(1) as f64,
            per(c.unmirrored),
            per(c.unmirrored_partial),
            per(c.asked_size),
            per(c.no_size),
            per(c.no_pages),
            per(c.partial),
            per(c.over_budget),
            per(c.builder_off),
            per(c.no_list),
            per(c.failed),
            per(c.evicted),
            per(c.retried),
            per(c.compacted),
            c.compacted_saved as f64 / (1 << 20) as f64,
            per(c.direct_tops),
            per(c.direct_failed),
            per(c.native),
            per(c.native_copies),
            per(c.native_failed),
            m.blases.len(),
            m.tlases.len(),
            m.bytes >> 20,
            budget() >> 20,
            crate::pipeline::builder_status(),
        );
        m.since = Some(frame);
    }
    // A compare pass that has run.
    if m.compare_run.as_ref().is_some_and(|r| frame >= r.due)
        && let Some(r) = m.compare_run.take()
    {
        // SAFETY: the read-back mapping of the pass's output, 32 bytes a
        // ray, written by a list that ran frames ago.
        let out = unsafe { std::slice::from_raw_parts(r.data.cast::<u32>(), 8 * r.rays.len()) };
        let text = super::compare::line(r.frame, r.tlas, &r.rays, out, r.dropped);
        tracing::warn!(target: "hwrt", "{text}");
        drop(r.back);
    }
    f(m)
}

/// A buffer of ours on the card, in `state`.
pub(super) fn card_buffer(device: &ID3D12Device5, bytes: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    match unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) } {
        Ok(()) => {
            if let Some(b) = &out {
                crate::memcensus::track(b, crate::memcensus::Owner::Hwrt, desc.Width, std::ptr::null_mut());
            }
            out
        }
        Err(e) => {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, bytes, "hwrt: no buffer");
            None
        }
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

impl Mirror {
    /// Puts `blas` at `dest`. A new one's bytes count; one that no address
    /// names any more gives its bytes back.
    fn put(&mut self, dest: u64, blas: Arc<Blas>) {
        if Arc::strong_count(&blas) == 1 {
            self.bytes += blas.held();
        }
        if let Some(old) = self.blases.insert(dest, blas) {
            // (VICTORY_HWRT_KEEP_REPLACED: a top level built before the replacement still names
            // the old one's address, and walks recorded after it trace that top level: the old
            // one lives on for a few frames, past the last such walk)
            if super::keep_replaced() && Arc::strong_count(&old) == 1 {
                let frame = crate::frame::current();
                // (its bytes leave the count now, as release would)
                self.bytes = self.bytes.saturating_sub(old.held());
                self.replaced.push_back((frame, old));
                while self.replaced.front().is_some_and(|(f, _)| *f + REPLACED_FRAMES < frame) {
                    self.replaced.pop_front();
                }
            } else {
                self.release(old);
            }
        }
    }

    fn release(&mut self, old: Arc<Blas>) {
        if Arc::strong_count(&old) == 1 {
            self.bytes = self.bytes.saturating_sub(old.held());
        }
    }

    /// Room for `need` more bytes under the budget: the BLASes no top level
    /// named for two frames go, the longest unused first (the lists that
    /// used them keep them alive until they ran). Whether it fits then.
    fn room(&mut self, need: u64, frame: u64) -> bool {
        if self.bytes + need <= budget() {
            return true;
        }
        let mut idle: Vec<(u64, u64)> =
            self.blases.iter().filter(|(_, b)| b.last_used() + 2 < frame).map(|(&d, b)| (b.last_used(), d)).collect();
        idle.sort_unstable();
        for (_, dest) in idle {
            if self.bytes + need <= budget() {
                break;
            }
            if let Some(old) = self.blases.remove(&dest) {
                self.release(old);
                self.counts.evicted += 1;
            }
        }
        self.bytes + need <= budget()
    }

    /// A static to decode again from `frame` on (once queued).
    fn queue_retry(&mut self, dest: u64, frame: u64) {
        if self.statics.contains_key(&dest) && self.retrying.insert(dest) {
            self.retry.push_back((dest, frame));
        }
    }

    /// Up to `most` statics due for decoding again, with their sizes.
    fn due_retries(&mut self, frame: u64, most: usize) -> Vec<(u64, u32)> {
        let mut out = Vec::new();
        while out.len() < most
            && let Some(&(dest, from)) = self.retry.front()
            && from <= frame
        {
            self.retry.pop_front();
            self.retrying.remove(&dest);
            if let Some(&nodes) = self.statics.get(&dest) {
                out.push((dest, nodes));
            }
        }
        out
    }

    /// The compacted-size ring, made once.
    fn postbuild(&mut self, card: &Card) -> Option<&mut Postbuild> {
        if self.postbuild.is_none() {
            let bytes = u64::from(POSTBUILD_SLOTS) * 8;
            let buffer = card_buffer(&card.device, bytes, D3D12_RESOURCE_STATE_COMMON)?;
            let back = crate::host::host()?.read_back_buffer(bytes)?;
            let mut data = std::ptr::null_mut();
            // SAFETY: a read-back buffer of ours, mapped for its life.
            unsafe { back.Map(0, None, Some(&mut data)) }.ok()?;
            self.postbuild = Some(Postbuild { card: buffer, back, data: data.cast_const().cast(), next: 0 });
        }
        self.postbuild.as_mut()
    }

    /// Compacts the static BLASes whose compacted size has come back, at
    /// this list position (before a top level is built of them): each gets
    /// a buffer of that size, the host copies it there, and every address
    /// naming it names the copy.
    fn compact_due(&mut self, card: &Card, list: &HostList, list4: &ID3D12GraphicsCommandList4, frame: u64) {
        while let Some(c) = self.compactions.front()
            && c.due <= frame
        {
            let c = self.compactions.pop_front().expect("a front");
            let Some(old) = c.blas.upgrade() else { continue };
            let Some(post) = self.postbuild.as_ref() else { return };
            // SAFETY: a slot of the mapped ring, written by a list that ran.
            let size = unsafe { post.data.add(8 * c.slot as usize).cast::<u64>().read_unaligned() };
            if size == 0 || size >= old.bytes || !self.blases.get(&c.dest).is_some_and(|b| Arc::ptr_eq(b, &old)) {
                continue;
            }
            let Some(result) = card_buffer(&card.device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else {
                return;
            };
            // SAFETY: an open list; both structures live (the old one kept by
            // this list, which reads it).
            let gpu = unsafe {
                let gpu = result.GetGPUVirtualAddress();
                list4.ResourceBarrier(&[uav_barrier()]);
                list4.CopyRaytracingAccelerationStructure(gpu, old.gpu, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
                list4.ResourceBarrier(&[uav_barrier()]);
                gpu
            };
            list.keep(&old.result);
            list.keep(&result);
            let new = Arc::new(Blas {
                result,
                gpu,
                bytes: size,
                vertices: None,
                vertex_bytes: 0,
                primitives: old.primitives,
                nodes: old.nodes,
                update: false,
                refits: 0,
                trace: false,
                frame,
                missing: old.missing,
                last_used: std::sync::atomic::AtomicU64::new(old.last_used()),
                named: std::sync::atomic::AtomicBool::new(old.named.load(std::sync::atomic::Ordering::Relaxed)),
            });
            let keys: Vec<u64> = self.blases.iter().filter(|(_, b)| Arc::ptr_eq(b, &old)).map(|(&k, _)| k).collect();
            self.bytes += new.held();
            for k in keys {
                self.blases.insert(k, new.clone());
            }
            self.bytes = self.bytes.saturating_sub(old.held());
            self.counts.compacted += 1;
            self.counts.compacted_saved += old.bytes - size;
        }
    }

    /// Scratch memory of at least `bytes` (one buffer, grown; the old one
    /// lives as long as the list that used it).
    fn scratch(&mut self, card: &Card, list: &HostList, bytes: u64) -> Option<u64> {
        if self.scratch.as_ref().is_none_or(|s| s.1 < bytes) {
            let size = bytes.max(32 << 20).next_power_of_two();
            let buffer = card_buffer(&card.device, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
            if let Some((old, _)) = self.scratch.replace((buffer, size)) {
                list.keep(&old);
            }
        }
        let (buffer, _) = self.scratch.as_ref()?;
        list.keep(buffer);
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    }

    /// A bottom level of one zero-area triangle, which no ray hits: what an
    /// instance without a host BLAS of its own names, with mask 0 (a null
    /// address, the spec's inactive instance, crashed the software
    /// adapter's builder).
    fn placeholder(&mut self, card: &Card, list: &HostList, list4: &ID3D12GraphicsCommandList4) -> Option<u64> {
        if let Some(b) = &self.placeholder {
            return Some(b.gpu);
        }
        let host = crate::host::host()?;
        let (vertices, data) = host.upload_buffer_own(64)?;
        // SAFETY: a fresh mapping of at least 64 bytes: three points at 0.
        unsafe { std::ptr::write_bytes(data, 0, 36) };
        // SAFETY: a live buffer.
        let geometry = blas_geometry(unsafe { vertices.GetGPUVirtualAddress() }, 1);
        let inputs = blas_inputs(&geometry, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs pointing at a live description.
        unsafe { card.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let result = card_buffer(&card.device, info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        let scratch = self.scratch(card, list, info.ScratchDataSizeInBytes)?;
        // SAFETY: live buffers; an open list.
        let gpu = unsafe {
            let gpu = result.GetGPUVirtualAddress();
            list4.ResourceBarrier(&[uav_barrier()]);
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch,
                },
                None,
            );
            list4.ResourceBarrier(&[uav_barrier()]);
            gpu
        };
        list.keep(&vertices);
        self.placeholder = Some(Tlas { result, gpu, bytes: info.ResultDataMaxSizeInBytes });
        Some(gpu)
    }

    /// A top level no ray finds anything in (one instance of mask 0), for
    /// the binding slots without a context.
    fn empty_tlas(&mut self, card: &Card, list: &HostList, list4: &ID3D12GraphicsCommandList4) -> Option<u64> {
        if let Some(t) = &self.empty {
            return Some(t.gpu);
        }
        let placeholder = self.placeholder(card, list, list4)?;
        let host = crate::host::host()?;
        let none = super::mirror::HostInstance {
            transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            id: 0,
            mask: 0,
            contribution: 0,
            flags: super::mirror::FORCE_NON_OPAQUE,
            blas: Some(0),
        };
        let (upload, data) = host.upload_buffer_own(super::mirror::INSTANCE_DESC_BYTES as u64)?;
        let desc = none.desc(placeholder);
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::copy_nonoverlapping(desc.as_ptr(), data, desc.len()) };
        list.keep(&upload);
        // SAFETY: a live buffer.
        let inputs = top_inputs(1, unsafe { upload.GetGPUVirtualAddress() });
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: plain inputs.
        unsafe { card.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let result = card_buffer(&card.device, info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        let scratch = self.scratch(card, list, info.ScratchDataSizeInBytes)?;
        // SAFETY: a live result and scratch; an open list.
        let gpu = unsafe {
            let gpu = result.GetGPUVirtualAddress();
            list4.ResourceBarrier(&[uav_barrier()]);
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch,
                },
                None,
            );
            gpu
        };
        self.empty = Some(Tlas { result, gpu, bytes: info.ResultDataMaxSizeInBytes });
        Some(gpu)
    }
}

/// A decoded bottom level as the host's builder takes it: one triangle
/// geometry, no indices, three `R32G32B32_FLOAT` vertices a primitive at
/// `vertices`, no geometry flags (instances are forced non-opaque).
pub(crate) fn blas_geometry(vertices: u64, primitives: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: 3 * primitives,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: vertices,
                    StrideInBytes: 12,
                },
            },
        },
    }
}

/// The build inputs of a bottom level of `geometry` (which must outlive
/// them).
pub(crate) fn blas_inputs(
    geometry: &D3D12_RAYTRACING_GEOMETRY_DESC,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometry },
    }
}

pub(crate) fn top_inputs(n: u32, descs: u64) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: n,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs },
    }
}

/// What a bottom-level build is: a title build or rehydration, or an
/// update of the structure at the same place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Build,
    Update,
    Static,
}

/// The guest bottom level at `dest` was built (or updated, or rehydrated)
/// by the builder's dispatches just recorded on title list `this`: decode
/// it and build its host BLAS there. `nodes`: the guest structure's size
/// in 64-byte nodes (at most), `None` when not known.
pub(crate) fn bottom(this: This, dest: u64, kind: Kind, nodes: Option<u64>, triangles: Option<u64>) {
    let Some(card) = card() else { return };
    if !crate::pipeline::builder_runs() {
        with(|m| m.counts.builder_off += 1);
        return;
    }
    // At the builder's place in the list: with thin lists (VICTORY_THIN=1)
    // when the list's calls are translated, after the builder's dispatches
    // (whose translation takes the pages they build), and after the builds
    // before it (whose host BLAS an update keeps).
    at_place(this, move |list| {
        // VICTORY_HWRT_LAZY: a refit of a dynamic structure the host mirrors
        // waits for a top level that names it.
        if kind == Kind::Update && super::lazy_on() && with(|m| m.put_off(dest)) {
            return false;
        }
        // An update keeps the size of what it updates.
        let nodes = nodes.or_else(|| with(|m| m.blases.get(&dest).map(|b| u64::from(b.nodes))));
        let Some(nodes) = nodes.filter(|&n| n > 1) else {
            with(|m| m.counts.no_size += 1);
            return false;
        };
        let nodes = nodes.min(u64::from(decode::MOST_NODES)) as u32;
        let Some((arenas, pages, missing)) = crate::memory::on_card(dest, u64::from(nodes) * 64, decode::ARENAS) else {
            with(|m| m.counts.no_pages += 1);
            return false;
        };
        let job = decode::Job {
            start: (dest & 0xffff) as u32,
            nodes,
            arenas,
            pages,
            leaves: leaves_for(kind, nodes, triangles),
        };
        with(|m| {
            if record_bottom(m, card, list, dest, kind, &job, missing).is_none() {
                m.counts.failed += 1;
            }
        });
        true
    });
}

/// `VICTORY_HWRT_LEAVES` (v3): the leaf nodes a host BLAS of a structure
/// of `nodes` nodes holds, at most: the build's triangles (a leaf holds one
/// or two) for builds and refits, its nodes for a static (whose triangles
/// its description does not say). 0 without the switch (v2: every node).
fn leaves_for(kind: Kind, nodes: u32, triangles: Option<u64>) -> u32 {
    if !super::leaves_on() {
        return 0;
    }
    match (kind, triangles) {
        (Kind::Static, _) | (_, None) => nodes,
        (_, Some(t)) => (t.max(1)).min(u64::from(nodes)) as u32,
    }
}

/// Whether a host BLAS mirrors the structure at `dest` (an update of it
/// keeps its size).
/// `VICTORY_HWRT_GEOMETRY`: whether the title marked every geometry of the
/// bottom level it builds at `dest` opaque (the host instances naming it are
/// then `FORCE_OPAQUE`). Its copies follow it ([`copied`], [`native_copy`]).
pub(crate) fn opaque_geometry(dest: u64, opaque_triangles: u64, all_triangles: u64) {
    if !victory_shader::emit::hwrt_geometry() || card().is_none() {
        return;
    }
    let opaque = all_triangles > 0 && opaque_triangles == all_triangles;
    with(|m| {
        if opaque {
            m.opaque.insert(dest);
        } else {
            m.opaque.remove(&dest);
        }
        // (the census: bottom levels with opaque and other geometry both, and their share)
        if opaque_triangles > 0 && !opaque {
            m.mixed.insert(dest, (opaque_triangles, all_triangles));
        } else {
            m.mixed.remove(&dest);
        }
    });
}

pub(crate) fn mirrored(dest: u64) -> bool {
    card().is_some() && with(|m| m.blases.contains_key(&dest))
}

/// RT-4 (`VICTORY_HWRT_DIRECT=1`): the host can write top levels.
pub(crate) fn direct_ready() -> bool {
    card().is_some_and(|c| c.putter.is_some())
}

/// A bottom-level build's size was asked of the builder again.
pub(crate) fn size_asked() {
    if card().is_some() {
        with(|m| m.counts.asked_size += 1);
    }
}

/// Runs `work` at the current place of title list `this` (`work` says
/// whether it recorded into the host list; if it did, the title's state is
/// set again before its next draw or dispatch): now, or with thin lists
/// (`VICTORY_THIN=1`) when the list's calls are translated, in their order.
/// Counted when the list records nowhere.
fn at_place(this: This, work: impl FnOnce(&HostList) -> bool + Send + 'static) {
    // VICTORY_HWRT_BUILDER_TIME: the card's time in the host's own work.
    let timed = move |list: &HostList| {
        list.split(crate::framesplit::Cat::Bvh);
        let t = if super::timing::on() { super::timing::begin_on(list, super::timing::Call::Host) } else { None };
        let recorded = work(list);
        super::timing::end_on(list, t);
        recorded
    };
    if !crate::list::external(this, Box::new(timed)) {
        with(|m| m.counts.no_list += 1);
    }
}

fn record_bottom(m: &mut Mirror, card: &Card, list: &HostList, dest: u64, kind: Kind, job: &decode::Job, missing: u32) -> Option<()> {
    let host = crate::host::host()?;
    let list4: ID3D12GraphicsCommandList4 = list.list.cast().ok()?;
    let frame = crate::frame::current();
    let primitives = 2 * job.slots();
    // An update of the host BLAS in place: the same size, built for it,
    // not shared with a copy (only the map holds it), not updated too often.
    // (VICTORY_HWRT_REFIT_BUILDS: a build of the title's of the same size updates too)
    let mut update = (kind == Kind::Update || (kind == Kind::Build && super::refit_builds()))
        && m.blases.get(&dest).is_some_and(|b| b.update && b.primitives == primitives && b.refits < super::most_refits() && Arc::strong_count(b) == 1);
    let old = m.blases.get(&dest).cloned();
    // VICTORY_HWRT_TRACE_BUILDS: a dynamic one is built fast-build; once it has been updated a
    // few times it is rebuilt fast-trace (a few a frame: no spike at a scene's start, B-0263,
    // B-0265), and its updates keep that. A rebuild of a fast-trace one is fast-trace again
    // when the frame's budget allows.
    let was_trace = old.as_ref().is_some_and(|b| b.trace);
    let trace = if kind == Kind::Static || !super::trace_builds() {
        false
    } else if update {
        if !was_trace && old.as_ref().is_some_and(|b| b.refits >= 2) && m.take_upgrade(frame) {
            update = false;
            true
        } else {
            was_trace
        }
    } else {
        old.is_some() && m.take_upgrade(frame)
    };
    if kind == Kind::Static {
        if m.statics.len() < STATICS_MOST || m.statics.contains_key(&dest) {
            m.statics.insert(dest, job.nodes);
        }
        if missing > 0 {
            m.queue_retry(dest, frame + RETRY_FRAMES);
        }
    }
    // A rebuild of a dynamic structure (its refits ran out, or the title
    // built it again) goes into its own host buffers when they are big
    // enough and only the map holds them: no new buffers a rebuild.
    let own = |b: &Arc<Blas>| kind != Kind::Static && b.update && Arc::strong_count(b) == 2;
    let (vertices, vertex_bytes) = match old.as_ref().filter(|b| update || (own(b) && b.vertex_bytes >= job.vertex_bytes())).and_then(|b| Some((b.vertices.clone()?, b.vertex_bytes))) {
        Some(v) => v,
        None => {
            if !m.room(job.vertex_bytes(), frame) {
                m.counts.over_budget += 1;
                return Some(());
            }
            (card_buffer(&card.device, job.vertex_bytes(), D3D12_RESOURCE_STATE_COMMON)?, job.vertex_bytes())
        }
    };
    let (table, data) = host.upload_buffer(job.table().len().max(16) as u64)?;
    let bytes = job.table();
    // SAFETY: a fresh mapping of at least that many bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    list.keep(&table);
    list.keep(&vertices);
    // RT-4: the header's root for the host's top levels, in its entry.
    let entry = if card.putter.is_some() {
        let table_of_bottoms = m.bottoms(card);
        match (table_of_bottoms, m.entry(dest)) {
            (Some((buffer, gpu)), Some(e)) => {
                list.keep(&buffer);
                Some((gpu, e))
            }
            _ => None,
        }
    } else {
        None
    };
    let flags = match kind {
        Kind::Static => {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION
        }
        _ if trace => {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
        }
        // Dynamic ones fast-build: refitted every frame (fast trace doubled
        // the mirror's card time, B-0201).
        _ => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
    };
    // SAFETY: live buffers.
    let vertex_gpu = unsafe { vertices.GetGPUVirtualAddress() };
    let geometry = blas_geometry(vertex_gpu, primitives);
    let inputs = blas_inputs(&geometry, if update { flags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE } else { flags });
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: inputs pointing at a live description.
    unsafe { card.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let reuse = old.as_ref().filter(|b| update || (own(b) && b.bytes >= info.ResultDataMaxSizeInBytes));
    if reuse.is_some() && !update {
        m.counts.reused += 1;
    }
    let (result, result_gpu, result_bytes) = match reuse {
        Some(b) => (b.result.clone(), b.gpu, b.bytes),
        None => {
            if !m.room(info.ResultDataMaxSizeInBytes + job.vertex_bytes(), frame) {
                m.counts.over_budget += 1;
                return Some(());
            }
            let r = card_buffer(&card.device, info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            // SAFETY: a live buffer.
            let g = unsafe { r.GetGPUVirtualAddress() };
            (r, g, info.ResultDataMaxSizeInBytes)
        }
    };
    let scratch = m.scratch(card, list, if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes })?;
    // A static's compacted size goes to a slot of the ring (while the ring
    // has room for one more waiting slot).
    let compact = if kind == Kind::Static && m.compactions.len() + 1 < POSTBUILD_SLOTS as usize {
        m.postbuild(card).map(|p| {
            let slot = p.next;
            p.next = (p.next + 1) % POSTBUILD_SLOTS;
            (slot, p.card.clone(), p.back.clone())
        })
    } else {
        None
    };
    // SAFETY: a live buffer.
    let table_gpu = unsafe { table.GetGPUVirtualAddress() };
    // First use of the vertex buffer in this list: in its common state, the
    // decode's root view promotes it; later in the same list it was left
    // readable by the build.
    let fresh = list.first_use(vertex_gpu as usize ^ 0x5157_0000_0000_0000);
    // SAFETY: an open list; live buffers of the sizes the job and the
    // prebuild info name.
    unsafe {
        // The builder's stores, and an earlier build's reading, first.
        list.list.ResourceBarrier(&[uav_barrier()]);
        if !fresh {
            list.list.ResourceBarrier(&[crate::host::transition(
                &vertices,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        let decoding = super::timing::on().then(|| super::timing::begin_on(list, super::timing::Call::Decode)).flatten();
        decode::record(&list.list, &card.decoder, job, table_gpu, vertex_gpu, entry);
        list.list.ResourceBarrier(&[
            uav_barrier(),
            crate::host::transition(&vertices, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        ]);
        // (VICTORY_HWRT_SHAPES: this bottom level's box, for the instance census)
        super::spans::after_decode(list, dest, vertex_gpu, primitives);
        super::timing::end_on(list, decoding);
        let post = compact.as_ref().map(|(slot, buffer, _)| {
            // In this list's first use it has decayed to its common state;
            // after a use it was left in unordered access.
            if list.first_use(buffer.GetGPUVirtualAddress() as usize ^ 0x5157_0001_0000_0000) {
                list.list.ResourceBarrier(&[crate::host::transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            }
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: buffer.GetGPUVirtualAddress() + 8 * u64::from(*slot),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            }
        });
        // (VICTORY_HWRT_BUILDER_TIME: the host BLAS's build or update apart)
        let stamp = super::timing::on().then(|| super::timing::begin_on(list, if update { super::timing::Call::HostUpdate } else { super::timing::Call::HostBuild })).flatten();
        list4.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: result_gpu,
                Inputs: inputs,
                SourceAccelerationStructureData: if update { result_gpu } else { 0 },
                ScratchAccelerationStructureData: scratch,
            },
            post.as_ref().map(std::slice::from_ref),
        );
        list.list.ResourceBarrier(&[uav_barrier()]);
        super::timing::end_on(list, stamp);
        if let Some((slot, buffer, back)) = &compact {
            let at = 8 * u64::from(*slot);
            list.list.ResourceBarrier(&[crate::host::transition(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(back, at, buffer, at, 8);
            list.list.ResourceBarrier(&[crate::host::transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.keep(buffer);
            list.keep(back);
        }
    }
    list.keep(&result);
    let was_named = old.as_ref().is_some_and(|b| b.named.load(std::sync::atomic::Ordering::Relaxed));
    let blas = Arc::new(Blas {
        result,
        gpu: result_gpu,
        bytes: result_bytes,
        vertices: (kind != Kind::Static).then_some(vertices),
        vertex_bytes,
        primitives,
        nodes: job.nodes,
        update: kind != Kind::Static,
        refits: if update { old.as_ref().map_or(0, |b| b.refits) + 1 } else { 0 },
        trace,
        frame,
        missing,
        last_used: std::sync::atomic::AtomicU64::new(old.as_ref().map_or(frame, |b| b.last_used().max(frame))),
        named: std::sync::atomic::AtomicBool::new(false),
    });
    if let Some((slot, ..)) = compact {
        m.compactions.push_back(Compaction { dest, blas: Arc::downgrade(&blas), slot, due: frame + WAIT });
    }
    drop(old);
    m.put(dest, blas);
    let c = &mut m.counts;
    match kind {
        Kind::Static => c.statics += 1,
        Kind::Update if update => {
            c.updated += 1;
            c.updated_unnamed += u64::from(!was_named);
        }
        _ => c.built += 1,
    }
    c.primitives += u64::from(primitives);
    c.partial += u64::from(missing > 0);
    Some(())
}

/// Static structures rehydrated in place by the builder's dispatches just
/// recorded on title list `this`: each address with its unpacked size in
/// nodes when its packed header said it.
pub(crate) fn rehydrated(this: This, structures: &[(u64, Option<u64>)]) {
    for &(dest, nodes) in structures {
        bottom(this, dest, Kind::Static, nodes, None);
    }
}

/// The title copied the structure at `source` to `dest` (compaction or a
/// clone): `dest` gets the same host BLAS.
pub(crate) fn copied(this: This, dest: u64, source: u64) {
    if card().is_none() {
        return;
    }
    // After the source's build, which with thin lists is mirrored when the
    // list's calls are translated.
    at_place(this, move |_| {
        with(|m| {
            if let Some(b) = m.blases.get(&source).cloned() {
                m.put(dest, b);
                m.counts.copies += 1;
            }
            if let Some(v) = m.mixed.get(&source).copied() {
                m.mixed.insert(dest, v);
            }
            if m.opaque.contains(&source) {
                m.opaque.insert(dest);
            } else {
                m.opaque.remove(&dest);
            }
            // A static copied is that static at its new place too.
            if let Some(&nodes) = m.statics.get(&source) {
                m.statics.insert(dest, nodes);
            }
            // The copy's header is the source's: the same entry (RT-4).
            if let Some(&e) = m.entries.get(&source) {
                m.entries.insert(dest, e);
            }
            // A top level copied (a clone or a compaction): walks that start at the copy
            // trace the source's host TLAS (a context of its own, as at a build).
            if let Some(c) = m.contexts.iter().find(|c| c.guest == source).copied() {
                m.contexts.retain(|c| c.guest != dest);
                m.contexts.push(Context { guest: dest, ..c });
                if m.contexts.len() > contexts_n() {
                    m.contexts.remove(0);
                }
                m.counts.top_copies += 1;
            }
        });
        false
    });
}

/// A top-level build of `dest` on title list `this`, of the instance
/// descriptions the title passed (`None`: not readable on the CPU), of at
/// most `size` bytes (what the builder told the title); `direct` (RT-4): the
/// title's builder left it out and the host writes it.
pub(crate) fn top(this: This, dest: u64, descs: Option<Vec<super::check::Desc>>, size: Option<u64>, direct: bool) {
    let Some(card) = card() else { return };
    // At the builder's place (with thin lists, when the list's calls are
    // translated: after the bottom levels before it are mirrored).
    at_place(this, move |list| {
        // VICTORY_HWRT_SLOTS: where the builder's top level is on the card
        // (title memory by address is locked outside the mirror). Not for
        // one the host writes: its slots are the descriptions' order.
        let guest = card.slotter.as_ref().filter(|_| !direct).and(size).and_then(|bytes| {
            let (arenas, pages, _) = crate::memory::on_card(dest, bytes, decode::ARENAS)?;
            Some(decode::Job { start: (dest & 0xffff) as u32, nodes: (bytes / 64) as u32, arenas, pages, leaves: 0 })
        });
        // Statics due for decoding again (decoded with missing pages, or
        // named again after an eviction), before the top level that may name
        // them.
        let frame = crate::frame::current();
        let place = |(dest, nodes, leaves): (u64, u32, u32)| {
            let (arenas, pages, missing) = crate::memory::on_card(dest, u64::from(nodes) * 64, decode::ARENAS)?;
            Some((dest, decode::Job { start: (dest & 0xffff) as u32, nodes, arenas, pages, leaves }, missing))
        };
        let retries: Vec<(u64, decode::Job, u32)> = with(|m| m.due_retries(frame, RETRIES_AT_ONCE))
            .into_iter()
            .map(|(dest, nodes)| (dest, nodes, leaves_for(Kind::Static, nodes, None)))
            .filter_map(place)
            .collect();
        // VICTORY_HWRT_LAZY: the refits put off of the structures this top
        // level names, here (the title's refits ran before its top level).
        let named: Vec<(u64, decode::Job, u32)> = if super::lazy_on() {
            with(|m| m.due_named(descs.as_deref().unwrap_or(&[]))).into_iter().filter_map(place).collect()
        } else {
            Vec::new()
        };
        // The statics and the refits due first (their decode gives them
        // entries of the table of bottom levels), then, for a top level the
        // host writes (RT-4), what it writes, from what the mirror knows now.
        let made = with(|m| {
            for (at, job, missing) in &retries {
                m.counts.retried += 1;
                if record_bottom(m, card, list, *at, Kind::Static, job, *missing).is_none() {
                    m.counts.failed += 1;
                }
            }
            for (at, job, missing) in &named {
                m.counts.done_named += 1;
                if record_bottom(m, card, list, *at, Kind::Update, job, *missing).is_none() {
                    m.counts.failed += 1;
                }
            }
            direct.then(|| made_top(m, descs.as_deref().unwrap_or(&[])))
        });
        // Its pages in arenas, as the builder's written views have them
        // (title memory by address is locked outside the mirror: its own
        // calls come to the mirror the other way round).
        let placed = made.map(|(made, slots)| {
            let bytes = 4 * made.words.len() as u64;
            crate::memory::take(list, dest, bytes);
            let job = crate::memory::on_card(dest, bytes, decode::ARENAS)
                .filter(|(_, _, missing)| *missing == 0)
                .map(|(arenas, pages, _)| decode::Job { start: (dest & 0xffff) as u32, nodes: (bytes / 64) as u32, arenas, pages, leaves: 0 });
            (made, slots, job)
        });
        with(|m| {
            // RT-4: the title's builder left this one out; the host writes it.
            let put = match &placed {
                None => true,
                Some((made, slots, job)) => {
                    let done = job.as_ref().and_then(|job| record_put_top(m, card, list, made, slots, job)).is_some();
                    m.counts.direct_tops += u64::from(done);
                    m.counts.direct_failed += u64::from(!done);
                    done
                }
            };
            if record_top(m, card, list, dest, descs.as_deref(), guest.as_ref()).is_none() || !put {
                m.counts.failed += 1;
                // What the last build of it made no longer holds.
                for c in m.contexts.iter_mut().filter(|c| c.guest == dest) {
                    c.valid = false;
                }
            }
        });
        true
    });
}

/// RT-4: the words of the title's top level of `descs` as the host writes
/// it ([`super::direct::top`]), roots standing in (the put pass fills them
/// in) and no bounds, and each instance's entry of the table of bottom
/// levels (none for a bottom level never decoded).
fn made_top(m: &Mirror, descs: &[super::check::Desc]) -> (super::direct::Top, Vec<u32>) {
    let entries = &m.entries;
    let made = super::direct::top(descs, |b| entries.contains_key(&b).then_some(super::direct::Bottom { root: Some(1), bounds: None }));
    let slots = descs.iter().map(|d| entries.get(&d.blas).copied().unwrap_or(super::put::NO_ENTRY)).collect();
    (made, slots)
}

/// RT-4: the top level `made` put on the card where `job` places it, at
/// this list position: each instance's root from its entry `slots[k]` of the
/// table the decode pass fills.
fn record_put_top(m: &mut Mirror, card: &Card, list: &HostList, made: &super::direct::Top, slots: &[u32], job: &decode::Job) -> Option<()> {
    let host = crate::host::host()?;
    let putter = card.putter.as_ref()?;
    let (bottoms, bottoms_gpu) = m.bottoms(card)?;
    list.keep(&bottoms);
    let up = |b: &[u8]| -> Option<u64> {
        let (buffer, data) = host.upload_buffer(b.len().max(64) as u64)?;
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), data, b.len()) };
        list.keep(&buffer);
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    };
    let le = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let words = up(&le(&made.words))?;
    let table = up(&job.table())?;
    let entries = up(&le(slots))?;
    // The boxes' tree for the bounds pass: 32 bytes a box node.
    let rows: Vec<u32> = made.tree.iter().flat_map(|r| [r[0], r[1], r[2], r[3], r[4], 0, 0, 0]).collect();
    let tree = up(&le(&rows))?;
    // SAFETY: an open list; live buffers of the sizes named; the arenas and
    // the table of bottom levels as shaders use them.
    unsafe {
        // The decode passes' stores first.
        list.list.ResourceBarrier(&[uav_barrier()]);
        super::put::record(&list.list, putter, job, made.elements, table, words, entries, bottoms_gpu);
        // Real boxes from the bottom levels' bounds: walks that stay
        // emulated no longer visit every instance (B-0157, B-0204).
        if !made.tree.is_empty() {
            list.list.ResourceBarrier(&[uav_barrier()]);
            super::put::record_bounds(&list.list, putter, job, made.elements, table, words, entries, bottoms_gpu, tree, &made.level_ranges);
        }
        list.list.ResourceBarrier(&[uav_barrier()]);
    }
    Some(())
}

/// `VICTORY_HWRT_SLOTS=1`: the host's instance descriptions `upload` (of
/// `descs`) copied to a buffer of the card, each one's `InstanceID` made
/// the slot of a node of its description in the guest top level `guest`
/// ([`super::slots`]), and left readable for the build. Its GPU address.
fn slotted(m: &mut Mirror, card: &Card, list: &HostList, dest: u64, upload: &ID3D12Resource, descs: &[super::check::Desc], guest: &decode::Job) -> Option<u64> {
    use crate::host::transition;
    let host = crate::host::host()?;
    let slotter = card.slotter.as_ref()?;
    let n = descs.len() as u64;
    // The top level's own two buffers, kept while they are big enough
    // (buffers decay to their common state between submissions, and a list
    // after the last one that used them runs after it).
    let (hosts, ids) = match m.slot_buffers.get(&dest).filter(|b| b.2 >= n) {
        Some((hosts, ids, _)) => (hosts.clone(), ids.clone()),
        None => {
            let capacity = n.next_power_of_two();
            let hosts = card_buffer(&card.device, 64 * capacity, D3D12_RESOURCE_STATE_COMMON)?;
            let ids = card_buffer(&card.device, 4 * capacity, D3D12_RESOURCE_STATE_COMMON)?;
            m.slot_buffers.insert(dest, (hosts.clone(), ids.clone(), capacity));
            (hosts, ids)
        }
    };
    let up = |b: &[u8]| -> Option<u64> {
        let (buffer, data) = host.upload_buffer(b.len().max(64) as u64)?;
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), data, b.len()) };
        list.keep(&buffer);
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    };
    let titles: Vec<u8> = descs.iter().flat_map(|d| d.to_bytes()).collect();
    let titles = up(&titles)?;
    let table = up(&guest.table())?;
    list.keep(&hosts);
    list.keep(&ids);
    // SAFETY: an open list; live buffers of the sizes named (`upload` holds
    // `n` host descriptions); the arenas as shaders read them.
    unsafe {
        // In its common state at the list's first use of it (a copy promotes
        // it); after a use in the same list, left readable for a build.
        if !list.first_use(hosts.GetGPUVirtualAddress() as usize ^ 0x5157_0003_0000_0000) {
            list.list.ResourceBarrier(&[transition(&hosts, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        list.list.CopyBufferRegion(&hosts, 0, upload, 0, 64 * n);
        list.list.ResourceBarrier(&[transition(&hosts, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        // The builder's stores first.
        list.list.ResourceBarrier(&[uav_barrier()]);
        super::slots::record(&list.list, slotter, guest, table, n as u32, titles, ids.GetGPUVirtualAddress(), hosts.GetGPUVirtualAddress());
        list.list.ResourceBarrier(&[transition(&hosts, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        Some(hosts.GetGPUVirtualAddress())
    }
}

fn record_top(m: &mut Mirror, card: &Card, list: &HostList, dest: u64, descs: Option<&[super::check::Desc]>, guest: Option<&decode::Job>) -> Option<()> {
    let host = crate::host::host()?;
    let list4: ID3D12GraphicsCommandList4 = list.list.cast().ok()?;
    let frame = crate::frame::current();
    let descs = descs.unwrap_or(&[]);
    let mut valid = !descs.is_empty();
    let placeholder = m.placeholder(card, list, &list4)?;
    // Statics whose compacted size has come back, before they are named.
    m.compact_due(card, list, &list4, frame);
    let mut bytes = Vec::with_capacity(descs.len() * super::mirror::INSTANCE_DESC_BYTES);
    let mut again = Vec::new();
    for (slot, d) in descs.iter().enumerate() {
        // (VICTORY_HWRT_KEEP_VALID: one decoded with pages missing is used as it is)
        let blas = m.blases.get(&d.blas).filter(|b| b.missing == 0 || super::keep_valid());
        let visible = d.blas != 0 && d.mask != 0;
        if visible && blas.is_none() {
            // (VICTORY_HWRT_KEEP_VALID: the context stays valid; the instance is the
            // placeholder under mask 0, its rays miss it until it is mirrored)
            if !super::keep_valid() {
                valid = false;
            }
            m.counts.unmirrored += 1;
            // (never built on the host, or decoded with pages missing)
            m.counts.unmirrored_partial += u64::from(m.blases.contains_key(&d.blas));
            // A static seen before (evicted, or decoded with missing pages):
            // decoded again at a top-level build to come.
            again.push(d.blas);
        }
        if let Some(b) = blas {
            b.used(frame);
        }
        // Without a host BLAS: mask 0 over the placeholder. With
        // VICTORY_HWRT_CULL the title's cull bits, and contribution bit 0
        // when the reported facing is swapped.
        // (VICTORY_HWRT_GEOMETRY: FORCE_OPAQUE for a bottom level the title
        // marked all opaque)
        let opaque = victory_shader::emit::hwrt_geometry() && m.opaque.contains(&d.blas);
        m.counts.forced_opaque += u64::from(opaque);
        // (the census: instances whose bottom level mixes opaque and other geometry, and the
        // opaque share of their triangles)
        if let Some(&(o, a)) = m.mixed.get(&d.blas) {
            m.counts.mixed_instances += 1;
            m.counts.mixed_opaque_triangles += o;
            m.counts.mixed_triangles += a;
        }
        let (flags, contribution) = super::mirror::host_flags(d.flags, super::cull(), opaque);
        // Contribution bits 1-23: the description's index (the compare pass
        // finds a ray's instance by it; the walks do not read it).
        let contribution = contribution | (slot as u32 & 0x007f_ffff) << 1;
        let i = super::mirror::HostInstance {
            transform: d.transform.map(f32::from_bits),
            id: slot as u32,
            mask: if blas.is_some() { d.mask } else { 0 },
            contribution,
            flags,
            blas: Some(0),
        };
        bytes.extend_from_slice(&i.desc(blas.map_or(placeholder, |b| b.gpu)));
        if let Some(b) = blas {
            // Kept alive while the list that reads it may run.
            list.keep(&b.result);
        }
    }
    for b in again {
        m.queue_retry(b, frame);
    }
    let n = descs.len() as u32;
    let (upload, data) = host.upload_buffer(bytes.len().max(64) as u64)?;
    // SAFETY: a fresh mapping of at least that many bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    list.keep(&upload);
    // SAFETY: a live buffer (upload memory is 64 KiB aligned or more).
    let mut descs_gpu = unsafe { upload.GetGPUVirtualAddress() };
    // VICTORY_HWRT_SLOTS: InstanceID from the builder's own top level.
    if let Some(g) = guest.filter(|_| n > 0) {
        match slotted(m, card, list, dest, &upload, descs, g) {
            Some(gpu) => {
                descs_gpu = gpu;
                m.counts.slotted += 1;
            }
            None => m.counts.failed += 1,
        }
    }
    let inputs = top_inputs(n, descs_gpu);
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs.
    unsafe { card.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    if m.tlases.get(&dest).is_none_or(|t| t.bytes < info.ResultDataMaxSizeInBytes) {
        let size = info.ResultDataMaxSizeInBytes.next_power_of_two();
        let result = card_buffer(&card.device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { result.GetGPUVirtualAddress() };
        if let Some(old) = m.tlases.insert(dest, Tlas { result, gpu, bytes: size }) {
            list.keep(&old.result);
            m.bytes = m.bytes.saturating_sub(old.bytes);
        }
        m.bytes += size;
    }
    let scratch = m.scratch(card, list, info.ScratchDataSizeInBytes)?;
    m.empty_tlas(card, list, &list4)?;
    let t = m.tlases.get(&dest)?;
    // SAFETY: an open list; live buffers.
    unsafe {
        // The bottom levels' builds first.
        list.list.ResourceBarrier(&[uav_barrier()]);
        list4.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: t.gpu,
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch,
            },
            None,
        );
        list.list.ResourceBarrier(&[uav_barrier()]);
    }
    list.keep(&t.result);
    let context = Context {
        guest: dest,
        gpu: t.gpu,
        valid,
        instances: n,
        frame,
    };
    m.contexts.retain(|c| c.guest != dest);
    m.contexts.push(context);
    if m.contexts.len() > contexts_n() {
        let gone = m.contexts.remove(0);
        m.counts.contexts_dropped += u64::from(gone.frame == frame);
    }
    m.counts.tops += 1;
    m.counts.tops_valid += u64::from(valid);
    m.counts.instances += u64::from(n);
    // VICTORY_HWRT_SHAPES: the census of its instances' boxes, once a window.
    if valid {
        super::spans::after_top(descs, frame);
    }
    // VICTORY_HWRT_PROBE: the bare trace cost of this top level in four
    // variants, once a frame.
    if valid && super::probe::size().is_some() {
        let size = m.scratch.as_ref().map_or(0, |s| s.1);
        super::probe::after_top(&super::probe::At {
            list,
            list4: &list4,
            device: &card.device,
            tlas: context.gpu,
            scratch: (scratch, size),
            bytes: &bytes,
            descs,
            instances: n,
            frame,
        });
    }
    // VICTORY_HWRT_COMPARE: rays waiting for this top level, through what
    // was just built.
    if m.compare_run.is_none()
        && m.compare_wait.as_ref().is_some_and(|(at, _)| *at == dest)
        && let Some((_, rays)) = m.compare_wait.take()
        && record_compare(m, card, list, context.gpu, rays, descs, frame).is_none()
    {
        m.counts.failed += 1;
    }
    Some(())
}

/// Records the compare pass of `rays` through the host TLAS at `tlas`, on
/// this list after its build: the rays whose slot still names the bottom
/// level and transform they were made for.
fn record_compare(
    m: &mut Mirror,
    card: &Card,
    list: &HostList,
    tlas: u64,
    rays: Vec<super::compare::Ray>,
    descs: &[super::check::Desc],
    frame: u64,
) -> Option<()> {
    let pass = compare_pass()?;
    let host = crate::host::host()?;
    let total = rays.len();
    // A ray's instance by content in this build's descriptions (the title
    // orders them anew every frame: B-0198 dropped every ray by index).
    let by_content: HashMap<(u64, [u32; 12]), u32> = descs.iter().enumerate().map(|(k, d)| ((d.blas, d.transform), k as u32)).collect();
    let rays: Vec<super::compare::Ray> = rays
        .into_iter()
        .filter_map(|mut r| {
            r.desc = *by_content.get(&(r.blas, r.transform))?;
            Some(r)
        })
        .collect();
    let dropped = total - rays.len();
    if rays.is_empty() {
        tracing::warn!(target: "hwrt", "hwrt compare: frame {frame} TLAS {:#x}: all {total} rays dropped (their slots changed)", tlas);
        return Some(());
    }
    let bytes = super::compare::ray_bytes(&rays);
    let (upload, data) = host.upload_buffer(bytes.len() as u64)?;
    // SAFETY: a fresh mapping of at least that many bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    let out_bytes = 32 * rays.len() as u64;
    let hits = card_buffer(&card.device, out_bytes, D3D12_RESOURCE_STATE_COMMON)?;
    let back = host.read_back_buffer(out_bytes)?;
    let mut mapped = std::ptr::null_mut();
    // SAFETY: a read-back buffer of ours, mapped while it lives.
    unsafe { back.Map(0, None, Some(&mut mapped)) }.ok()?;
    // SAFETY: an open list; live buffers of those sizes; the TLAS built
    // above on this list.
    unsafe {
        list.list.ResourceBarrier(&[uav_barrier()]);
        super::compare::record(&list.list, pass, rays.len() as u32, tlas, upload.GetGPUVirtualAddress(), hits.GetGPUVirtualAddress());
        list.list.ResourceBarrier(&[
            uav_barrier(),
            crate::host::transition(&hits, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.list.CopyBufferRegion(&back, 0, &hits, 0, out_bytes);
    }
    list.keep(&upload);
    list.keep(&hits);
    list.keep(&back);
    m.compare_run = Some(CompareRun {
        frame,
        due: frame + super::compare::WAIT,
        tlas: descs_tlas(m, tlas),
        rays,
        dropped,
        back,
        data: mapped.cast_const().cast(),
    });
    Some(())
}

/// The guest address of the host TLAS at GPU address `gpu` (for the line).
fn descs_tlas(m: &Mirror, gpu: u64) -> u64 {
    m.contexts.iter().find(|c| c.gpu == gpu).map_or(0, |c| c.guest)
}

/// The top levels walkers bind now, at most [`contexts_n`], the last built
/// last; and the empty one for slots without a context.
pub(crate) fn contexts() -> (Vec<Context>, Option<u64>) {
    if card().is_none() {
        return (Vec::new(), None);
    }
    with(|m| (m.contexts.clone(), m.empty.as_ref().map(|t| t.gpu)))
}

/// (`VICTORY_HWRT_COUNT`) What the guest structure at `address` is to the
/// mirror: a top level with a context (valid or not), a top level it built
/// that no context holds, a bottom level, or unknown, then the nearest top
/// levels it built below and above with the distance, and the contexts'
/// addresses with the frames they were built in. A read under the lock and
/// nothing else.
pub(crate) fn what_is(address: u64) -> String {
    let guard = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = guard.as_ref() else { return "no mirror".to_string() };
    let kind = if let Some(c) = m.contexts.iter().find(|c| c.guest == address) {
        if c.valid { "a top level with a valid context" } else { "a top level whose context is not valid" }
    } else if m.tlases.contains_key(&address) {
        "a top level built, in no context"
    } else if m.blases.contains_key(&address) {
        "a bottom level"
    } else {
        "unknown to the mirror"
    };
    let below = m.tlases.keys().filter(|&&t| t < address).max();
    let above = m.tlases.keys().filter(|&&t| t > address).min();
    let frame = crate::frame::current();
    let contexts: Vec<String> = m.contexts.iter().map(|c| format!("{:#x}@{}", c.guest, frame.saturating_sub(c.frame))).collect();
    format!(
        "{kind}; top levels built: {} held, nearest below {}, above {}; contexts (frames ago) {}",
        m.tlases.len(),
        below.map_or("none".to_string(), |b| format!("{b:#x} (-{:#x})", address - b)),
        above.map_or("none".to_string(), |a| format!("{a:#x} (+{:#x})", a - address)),
        contexts.join(" "),
    )
}

/// (KLBF bench, `klbf_tree`) What the mirror holds now: host BLASes, TLASes, bytes of host
/// structures, the contexts walkers bind and how many of them are valid. A read under the lock and
/// nothing else (no card made, no stats line, no compare pass); `None` before the mirror's first use.
pub(crate) fn held() -> Option<[u64; 5]> {
    let guard = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let m = guard.as_ref()?;
    let valid = m.contexts.iter().filter(|c| c.valid).count() as u64;
    Some([m.blases.len() as u64, m.tlases.len() as u64, m.bytes, m.contexts.len() as u64, valid])
}

/// Bytes of the HWRT table (design 5a, v2): [`MOST_CONTEXTS`] contexts of 32
/// bytes.
pub(crate) const TABLE_BYTES: usize = 32 * MOST_CONTEXTS;

/// The HWRT table of `contexts` (design 5a, v2).
pub(crate) fn table(contexts: &[Context]) -> [u8; TABLE_BYTES] {
    let mut t = [0u8; TABLE_BYTES];
    for (k, c) in contexts.iter().take(contexts_n()).enumerate() {
        let at = 32 * k;
        t[at..at + 8].copy_from_slice(&c.guest.to_le_bytes());
        t[at + 8..at + 12].copy_from_slice(&u32::from(c.valid).to_le_bytes());
        t[at + 20..at + 24].copy_from_slice(&c.instances.to_le_bytes());
        t[at + 24..at + 28].copy_from_slice(&(c.frame as u32).to_le_bytes());
        // Version 3: host primitives from the leaves' first node (v3).
        let version: u32 = if super::leaves_on() { 3 } else { 2 };
        t[at + 28..at + 32].copy_from_slice(&version.to_le_bytes());
    }
    t
}

/// Register space of the walkers' ray-tracing bindings (design 5a).
pub(crate) const SPACE: u32 = 900;
/// Root parameters a rewritten walker pipeline gets after all of its own:
/// `t0`-`t3` the contexts' TLASes (`t0`-`t7` with eight), then the HWRT
/// table, then RT-2a's table.
pub(crate) fn root_parameter_count() -> u32 {
    contexts_n() as u32 + 2
}

/// The root parameters of [`root_parameter_count`], as `pipeline/host.rs`
/// appends them to a rewritten walker's root signature.
pub(crate) fn root_parameters() -> Vec<D3D12_ROOT_PARAMETER1> {
    (0..root_parameter_count())
        .map(|register| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: register,
                    RegisterSpace: SPACE,
                    // Rebuilt between dispatches of one list.
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        })
        .collect()
}

/// At a dispatch of a rewritten walker whose root signature has
/// [`root_parameters`] from index `first` on: the contexts now (the empty
/// TLAS in the slots without one), the HWRT table in the list's upload
/// memory, and `views` in `t5` (RT-2a's table; the HWRT table's address
/// when there is none, never read then).
pub(crate) fn bind(list: &HostList, first: u32, views: Option<u64>) {
    let (contexts, empty) = contexts();
    let bytes = table(&contexts);
    let Some((upload, data)) = crate::host::host().and_then(|h| h.upload_buffer(TABLE_BYTES as u64)) else {
        return;
    };
    // SAFETY: a fresh mapping of at least that many bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    list.keep(&upload);
    // SAFETY: a live buffer.
    let table_gpu = unsafe { upload.GetGPUVirtualAddress() };
    // SAFETY: an open list whose compute root signature has the parameters;
    // the structures are kept alive by the lists that built them, which run
    // before this one's dispatch.
    unsafe {
        let n = contexts_n();
        for k in 0..n {
            let tlas = contexts.get(k).map(|c| c.gpu).or(empty).unwrap_or(0);
            list.list.SetComputeRootShaderResourceView(first + k as u32, tlas);
        }
        list.list.SetComputeRootShaderResourceView(first + n as u32, table_gpu);
        list.list.SetComputeRootShaderResourceView(first + n as u32 + 1, views.unwrap_or(table_gpu));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A BLAS of `bytes` (as counted; its buffer is a small one of the
    /// software adapter's) last named in frame `last_used`.
    fn fake(device: &ID3D12Device, bytes: u64, last_used: u64) -> Arc<Blas> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut result: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut result).unwrap() };
        Arc::new(Blas {
            result: result.unwrap(),
            gpu: 0,
            bytes,
            vertices: None,
            vertex_bytes: 0,
            primitives: 2,
            nodes: 1,
            update: false,
            refits: 0,
            trace: false,
            frame: 0,
            missing: 0,
            last_used: std::sync::atomic::AtomicU64::new(last_used),
            named: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// `VICTORY_HWRT_LAZY`: refits of dynamic structures wait; a top level
    /// naming one (with a mask) takes it once; statics and structures with
    /// no host BLAS are not put off.
    #[test]
    fn refits_wait_for_a_top_level_that_names_them() {
        // SAFETY: a device of our own on the software adapter.
        let device = unsafe {
            let Ok(adapter) = crate::host::warp_adapter() else {
                eprintln!("no software adapter: not run");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            device.unwrap()
        };
        let dynamic = |nodes: u32| {
            let b = Arc::try_unwrap(fake(&device, 256, 0)).ok().unwrap();
            Arc::new(Blas { update: true, nodes, ..b })
        };
        let mut m = Mirror::default();
        m.put(0xa00, dynamic(7));
        m.put(0xb00, dynamic(9));
        m.put(0xc00, fake(&device, 256, 0));
        assert!(m.put_off(0xa00) && m.put_off(0xa00) && m.put_off(0xb00));
        assert!(!m.put_off(0xc00), "a static is not refitted");
        assert!(!m.put_off(0xd00), "no host BLAS: built now");
        let desc = |blas: u64, mask: u8| super::super::check::Desc { transform: [0; 12], id: 0, mask, contribution: 0, flags: 0, blas };
        // B named without a mask, A with one: A's refits are due once.
        assert_eq!(m.due_named(&[desc(0xb00, 0), desc(0xa00, 0xff), desc(0xa00, 0xff)]), [(0xa00, 7, 0)]);
        assert_eq!(m.due_named(&[desc(0xa00, 0xff)]), []);
        assert_eq!(m.due_named(&[desc(0xb00, 0x40)]), [(0xb00, 9, 0)]);
        assert_eq!(m.counts.put_off, 3);
    }

    #[test]
    fn eviction_frees_the_longest_unused_and_counts_a_copy_once() {
        // SAFETY: a device of our own on the software adapter.
        let device = unsafe {
            let Ok(adapter) = crate::host::warp_adapter() else {
                eprintln!("no software adapter: not run");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            device.unwrap()
        };
        let mb = 1u64 << 20;
        let mut m = Mirror::default();
        m.put(0xa00, fake(&device, 1024 * mb, 1));
        // A compaction copy of A names the same host BLAS: counted once.
        let a = m.blases[&0xa00].clone();
        m.put(0xc00, a);
        m.put(0xb00, fake(&device, 900 * mb, 5));
        assert_eq!(m.bytes, 1924 * mb);
        // 300 MB more under the 2048 MB budget: A goes (both of its
        // addresses), B, used later, stays.
        assert!(m.room(300 * mb, 10));
        assert_eq!(m.blases.keys().copied().collect::<Vec<_>>(), [0xb00]);
        assert_eq!((m.bytes, m.counts.evicted), (900 * mb, 2));
        // What a top level named in the last two frames is kept, even when
        // that leaves no room.
        m.blases[&0xb00].used(9);
        assert!(!m.room(2000 * mb, 10));
        assert!(m.blases.contains_key(&0xb00));
        // Replacing B gives its bytes back.
        m.put(0xb00, fake(&device, 100 * mb, 10));
        assert_eq!(m.bytes, 100 * mb);
        // Statics are decoded again from their frame on, once queued.
        m.statics.insert(0xd00, 4);
        m.queue_retry(0xd00, 20);
        m.queue_retry(0xd00, 20);
        m.queue_retry(0xe00, 20);
        assert_eq!(m.due_retries(19, 4), []);
        assert_eq!(m.due_retries(20, 4), [(0xd00, 4)]);
        assert_eq!(m.due_retries(40, 4), []);
    }

    #[test]
    fn walkers_get_six_root_views_in_space_900() {
        let p = root_parameters();
        assert_eq!(p.len(), 6);
        for (k, p) in p.iter().enumerate() {
            assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_SRV);
            // SAFETY: the descriptor form of the union, as written.
            let d = unsafe { p.Anonymous.Descriptor };
            assert_eq!((d.ShaderRegister, d.RegisterSpace), (k as u32, SPACE));
        }
    }

    #[test]
    fn the_table_holds_its_contexts_in_order() {
        let c = |guest, valid| Context { guest, gpu: 0, valid, instances: 7, frame: 0x1_0000_0005 };
        let t = table(&[c(0x5f_1234_5600, true), c(0x5f_0000_0100, false)]);
        assert_eq!(u64::from_le_bytes(t[0..8].try_into().unwrap()), 0x5f_1234_5600);
        assert_eq!(&t[8..12], &1u32.to_le_bytes());
        assert_eq!(&t[20..24], &7u32.to_le_bytes());
        assert_eq!(&t[24..28], &5u32.to_le_bytes());
        assert_eq!(&t[28..32], &2u32.to_le_bytes());
        assert_eq!(u64::from_le_bytes(t[32..40].try_into().unwrap()), 0x5f_0000_0100);
        assert_eq!(&t[40..44], &0u32.to_le_bytes());
        // Empty contexts: address 0.
        assert_eq!(&t[64..128], &[0u8; 64][..]);
    }
}

/// `VICTORY_HWRT_NATIVE_BUILD`: what a bottom level the host writes is made
/// of: its geometries' dispatches, its triangles, the title memory they read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Native {
    pub(crate) geometries: Vec<super::load::Geometry>,
    pub(crate) triangles: u32,
    pub(crate) ranges: Vec<(u64, u64)>,
}

/// `VICTORY_HWRT_NATIVE_BUILD`: the host can write bottom levels.
pub(crate) fn native_ready() -> bool {
    card().is_some_and(|c| c.loader.is_some())
}

/// Whether the host wrote the bottom level at `dest` (a copy of it is the
/// host's to write too).
pub(crate) fn native_source(dest: u64) -> bool {
    card().is_some() && with(|m| m.native_inputs.contains_key(&dest))
}

/// `VICTORY_HWRT_NATIVE_BUILD`: the title's build (or refit, `kind`) of the
/// bottom level at `dest` from `n`, which its builder leaves out: at the
/// builder's place the load pass writes the guest structure (header and lone
/// leaves in input order), then the mirror decodes it and builds or updates
/// its host BLAS as it would the builder's.
pub(crate) fn native(this: This, dest: u64, kind: Kind, n: Native) {
    native_at(this, dest, kind, n, None);
}

/// The title copied (compacted or cloned) the bottom level at `source`,
/// which the host wrote: the copy at `dest` is written again from the same
/// inputs and named by the same host BLAS.
pub(crate) fn native_copy(this: This, dest: u64, source: u64) {
    with(|m| {
        if m.opaque.contains(&source) {
            m.opaque.insert(dest);
        } else {
            m.opaque.remove(&dest);
        }
    });
    let Some(n) = with(|m| m.native_inputs.get(&source).cloned()) else { return };
    native_at(this, dest, Kind::Build, n, Some(source));
}

fn native_at(this: This, dest: u64, kind: Kind, n: Native, alias: Option<u64>) {
    let Some(card) = card() else { return };
    if card.loader.is_none() {
        return;
    }
    at_place(this, move |list| {
        let Some(loader) = card.loader.as_ref() else { return false };
        // Header, leaves and the box tree the emulated walkers cull with.
        let bytes = 64 * u64::from(super::load::nodes_with_tree(n.triangles));
        // Its pages in arenas, as a builder dispatch's written views have
        // them; then where it and the inputs are on the card (title memory
        // by address is locked outside the mirror).
        crate::memory::take(list, dest, bytes);
        let mut pages = super::load::Pages::default();
        let mut job = None;
        let mut ok = true;
        for &(start, len) in std::iter::once(&(dest, bytes)).chain(n.ranges.iter()) {
            match crate::memory::on_card(start, len, decode::ARENAS) {
                Some((copies, p, missing)) => {
                    ok &= pages.add(start, &copies, &p);
                    if start == dest {
                        ok &= missing == 0;
                        job = Some(decode::Job { start: (dest & 0xffff) as u32, nodes: n.triangles + 1, arenas: copies, pages: p, leaves: 0 });
                    }
                }
                None => ok = false,
            }
        }
        let (Some(job), true) = (job, ok) else {
            with(|m| m.counts.native_failed += 1);
            return false;
        };
        let Some(host) = crate::host::host() else { return false };
        let table_bytes = pages.bytes();
        let Some((table, data)) = host.upload_buffer(table_bytes.len().max(16) as u64) else { return false };
        // SAFETY: a fresh mapping of at least that many bytes; an open list;
        // the copies live and read and written as the builder's are.
        unsafe {
            std::ptr::copy_nonoverlapping(table_bytes.as_ptr(), data, table_bytes.len());
            list.keep(&table);
            let table_gpu = table.GetGPUVirtualAddress();
            list.list.ResourceBarrier(&[uav_barrier()]);
            for (k, g) in n.geometries.iter().enumerate() {
                super::load::record(&list.list, loader, &pages, table_gpu, dest, g, (k == 0).then_some(n.triangles));
            }
            // The box tree over the leaves (its root and bounds into the
            // header): walks that stay emulated find native geometry.
            list.list.ResourceBarrier(&[uav_barrier()]);
            if !super::native_flat() {
                super::load::record_tree(&list.list, loader, &pages, table_gpu, dest, n.triangles);
            }
            if n.geometries.is_empty() {
                let none = super::load::Geometry { triangles: 0, first_leaf: 1, vertex_buffer: 0, stride: 0, vertex_format: 0, index_buffer: 0, index_format: 0, transform: 0 };
                super::load::record(&list.list, loader, &pages, table_gpu, dest, &none, Some(0));
            }
            list.list.ResourceBarrier(&[uav_barrier()]);
        }
        with(|m| {
            m.native_inputs.insert(dest, n.clone());
            match alias {
                Some(source) => {
                    m.counts.native_copies += 1;
                    if let Some(b) = m.blases.get(&source).cloned() {
                        m.put(dest, b);
                    }
                    if let Some(&e) = m.entries.get(&source) {
                        m.entries.insert(dest, e);
                    }
                }
                None => {
                    m.counts.native += 1;
                    if record_bottom(m, card, list, dest, kind, &job, 0).is_none() {
                        m.counts.failed += 1;
                    }
                }
            }
        });
        true
    });
}
