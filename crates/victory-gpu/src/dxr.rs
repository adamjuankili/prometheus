//! Watches the title's acceleration-structure builder so the compacted
//! size it asks for is present when the title reads it.
//!
//! The title writes a compacted-size query into a batched build element,
//! reads the answer slot a frame or two later and copies the structure into
//! memory of that size. The builder's own compute program stores the answer
//! on the card after the call has returned, so the title can read the slot
//! before it holds this structure's size and copy over its neighbours.
//!
//! With `VICTORY_BVH_SIZE_ANSWER` (on unless `0`, and with the builder's
//! stages enabled), the two builder methods involved are wrapped without
//! changing what the builder runs. The prebuild-info wrapper remembers the
//! maximum result size the builder told the title for each input shape. At
//! the batched build, that maximum is written into every compacted-size slot
//! before the real call and again after it. Later stores from the builder
//! into those slots are kept out of title memory ([`keep_answers`]); a slot
//! asked for another kind of information belongs to the builder again.
//!
//! `VICTORY_BVH_SIZE_ANSWER=0` binds the builder's own methods and leaves
//! its stores alone.
//!
//! With `VICTORY_HWRT_STATS=1` (`crate::hwrt::stats`) the two methods, and
//! the builder's rehydration and copy methods, are wrapped whether or not
//! the builder's stages run, only to count what each call asks for; the
//! builder's own method is called with the title's arguments unchanged.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// `VICTORY_BVH_SIZE_ANSWER`'s meaning: on unless `0`.
pub fn parse_answers(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Whether compacted sizes are answered at the builder's call.
pub fn answers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_answers(std::env::var("VICTORY_BVH_SIZE_ANSWER").ok().as_deref())
        && crate::pipeline::builder_allowed())
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`, as the title
/// passes it (48 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildDesc {
    pub dest: u64,
    pub inputs: Inputs,
    /// A refit or update's source structure (0 for a build).
    pub source: u64,
    pub scratch: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub top: bool,
    pub flags: u32,
    /// Instances, or geometry descs.
    pub count: u32,
    /// The descs are an array of pointers (`DescsLayout` 1), else an array.
    pub pointers: bool,
    pub descs: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    Triangles {
        flags: u32,
        transform: u64,
        index_format: u32,
        vertex_format: u32,
        indices: u32,
        vertices: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Boxes {
        flags: u32,
        count: u64,
        boxes: u64,
        stride: u64,
    },
}

/// One element of the batched build's array: the standard desc, at 48 the
/// number of postbuild-info descs, and at 56 their address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element {
    pub desc: BuildDesc,
    pub postbuilds: u32,
    pub postbuild_descs: u64,
}

pub const BUILD_DESC_BYTES: usize = 48;
pub const INPUTS_BYTES: usize = 24;
pub const GEOMETRY_DESC_BYTES: usize = 56;
pub const ELEMENT_BYTES: usize = 80;
pub const POSTBUILD_DESC_BYTES: usize = 16;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE`.
pub const COMPACTED_SIZE: u32 = 0;
const PERFORM_UPDATE: u32 = 0x20;

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from(dword(bytes, at)) | u64::from(dword(bytes, at + 4)) << 32
}

impl BuildDesc {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < BUILD_DESC_BYTES {
            return None;
        }
        Some(Self {
            dest: qword(bytes, 0),
            inputs: Inputs::parse(&bytes[8..])?,
            source: qword(bytes, 32),
            scratch: qword(bytes, 40),
        })
    }

    fn plausible(&self) -> bool {
        let address = |a: u64| a != 0 && a < 1 << 40 && a.is_multiple_of(256);
        address(self.dest)
            && self.inputs.flags < 0x100
            && self.inputs.count < 1 << 24
            && (self.inputs.count == 0 || self.inputs.descs != 0)
            && (self.source == 0 || address(self.source))
            && (self.inputs.flags & PERFORM_UPDATE == 0 || self.source != 0)
    }
}

impl Inputs {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < INPUTS_BYTES {
            return None;
        }
        let (kind, layout) = (dword(bytes, 0), dword(bytes, 12));
        if kind > 1 || layout > 1 {
            return None;
        }
        Some(Self {
            top: kind == 0,
            flags: dword(bytes, 4),
            count: dword(bytes, 8),
            pointers: layout == 1,
            descs: qword(bytes, 16),
        })
    }

    /// What the maximum size follows from: the input kind and flags and
    /// each geometry's kind, flags, formats and counts. Buffer addresses
    /// are not part of it: the builder is told sizes before it places data.
    fn key(&self, geometries: &[Geometry]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.top, self.flags, self.count).hash(&mut h);
        for g in geometries {
            match *g {
                Geometry::Triangles { flags, index_format, vertex_format, indices, vertices, .. } => {
                    (0u8, flags, index_format, vertex_format, indices, vertices).hash(&mut h);
                }
                Geometry::Boxes { flags, count, .. } => (1u8, flags, count).hash(&mut h),
            }
        }
        h.finish()
    }
}

impl Geometry {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < GEOMETRY_DESC_BYTES {
            return None;
        }
        let flags = dword(bytes, 4);
        match dword(bytes, 0) {
            0 => Some(Self::Triangles {
                flags,
                transform: qword(bytes, 8),
                index_format: dword(bytes, 16),
                vertex_format: dword(bytes, 20),
                indices: dword(bytes, 24),
                vertices: dword(bytes, 28),
                index_buffer: qword(bytes, 32),
                vertex_buffer: qword(bytes, 40),
                vertex_stride: qword(bytes, 48),
            }),
            1 => Some(Self::Boxes {
                flags,
                count: qword(bytes, 8),
                boxes: qword(bytes, 16),
                stride: qword(bytes, 24),
            }),
            _ => None,
        }
    }
}

impl Element {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < ELEMENT_BYTES {
            return None;
        }
        Some(Self {
            desc: BuildDesc::parse(bytes)?,
            postbuilds: dword(bytes, 48),
            postbuild_descs: qword(bytes, 56),
        })
    }
}

/// `len` bytes of committed title CPU memory at `at`, if it can be read.
pub(crate) fn title_bytes(at: u64, len: usize) -> Option<Vec<u8>> {
    if at == 0 || len == 0 || !crate::texture::committed(at as *const u8, len) {
        return None;
    }
    // SAFETY: committed memory read while the title's calling thread waits
    // in one of the wrappers below.
    Some(unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec())
}

/// The geometry descs of bottom-level `inputs`, all or none.
fn geometries(inputs: &Inputs) -> Option<Vec<Geometry>> {
    if inputs.top {
        return Some(Vec::new());
    }
    let n = inputs.count as usize;
    if n == 0 || n > 4096 {
        return None;
    }
    if inputs.pointers {
        let pointers = title_bytes(inputs.descs, 8 * n)?;
        (0..n)
            .map(|k| Geometry::parse(&title_bytes(qword(&pointers, 8 * k), GEOMETRY_DESC_BYTES)?))
            .collect()
    } else {
        title_bytes(inputs.descs, GEOMETRY_DESC_BYTES * n)?
            .chunks_exact(GEOMETRY_DESC_BYTES)
            .map(Geometry::parse)
            .collect()
    }
}

/// Maximum result sizes the builder told the title, by input shape, with a
/// bound on how many are remembered.
#[derive(Default)]
struct Told {
    sizes: HashMap<u64, u64>,
    order: VecDeque<u64>,
}

const TOLD: usize = 4096;

impl Told {
    fn put(&mut self, key: u64, size: u64) {
        if self.sizes.insert(key, size).is_some() {
            return;
        }
        self.order.push_back(key);
        if self.order.len() > TOLD
            && let Some(oldest) = self.order.pop_front()
        {
            self.sizes.remove(&oldest);
        }
    }
}

static TOLD_SIZES: std::sync::LazyLock<Mutex<Told>> = std::sync::LazyLock::new(Mutex::default);
/// Title calls to the builder's prebuild method, without and with a stream
/// desc. A size asked now uses the title's form only when it has been seen.
static STREAMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

type Prebuild = extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut u64);

/// The real builder methods, where the title's imports pointed.
static REAL: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
const BATCHED: usize = 0;
const PREBUILD: usize = 1;
const REHYDRATE: usize = 2;
const COPY: usize = 3;

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`: the
/// sizes the builder says a structure and its scratch memory need.
extern "system" fn prebuild(this: *mut c_void, inputs: *const c_void, stream: *const c_void, info: *mut u64) {
    let real = REAL[PREBUILD].load(Ordering::Relaxed);
    if real == 0 {
        return;
    }
    // SAFETY: the builder's method, with the title's arguments.
    let real: Prebuild = unsafe { std::mem::transmute(real) };
    real(this, inputs, stream, info);
    STREAMS[usize::from(!stream.is_null())].fetch_add(1, Ordering::Relaxed);
    if crate::hwrt::stats::on() {
        crate::hwrt::stats::prebuild();
    }
    let read = title_bytes(inputs as u64, INPUTS_BYTES).as_deref().and_then(Inputs::parse);
    let said = title_bytes(info as u64, 24).map(|b| [0, 8, 16].map(|at| qword(&b, at)));
    let key = read.as_ref().and_then(|i| Some(i.key(&geometries(i)?)));
    if let (Some(key), Some([size, ..])) = (key, said) {
        TOLD_SIZES.lock().unwrap_or_else(|e| e.into_inner()).put(key, size);
    }
}

/// How [`max_size`] had a size it did not remember.
const ASKED_AGAIN: &str = "asked again";

/// The most bytes a structure of `inputs` can take, as the builder itself
/// said: remembered from the title's prebuild call, else asked again when
/// the title was seen to ask without a stream desc.
fn max_size(this: *mut c_void, inputs: &Inputs, at: u64) -> Option<(u64, &'static str)> {
    let told = geometries(inputs).and_then(|g| {
        TOLD_SIZES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sizes
            .get(&inputs.key(&g))
            .copied()
    });
    let size = match told {
        Some(size) => (size, "told to the title"),
        None => {
            let real = REAL[PREBUILD].load(Ordering::Relaxed);
            if real == 0 || STREAMS[0].load(Ordering::Relaxed) == 0 || STREAMS[1].load(Ordering::Relaxed) != 0 {
                return None;
            }
            let mut info = [0u64; 3];
            // SAFETY: the builder's method, with the builder the title is
            // calling and the inputs the title passed to the batched build.
            let real: Prebuild = unsafe { std::mem::transmute(real) };
            real(this, at as *const c_void, std::ptr::null(), info.as_mut_ptr());
            (info[0], ASKED_AGAIN)
        }
    };
    (size.0 != 0 && size.0 < 1 << 32).then_some(size)
}

/// Slots holding an answer of ours, and the span they lie in.
static SLOTS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
static SPAN: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
/// The title uses a ring of slots in a small buffer.
const SLOTS_MOST: usize = 1 << 16;

fn hold_slot(slot: u64) -> bool {
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if slots.len() >= SLOTS_MOST && !slots.contains(&slot) {
        return false;
    }
    slots.insert(slot);
    SPAN[0].fetch_min(slot, Ordering::Relaxed);
    SPAN[1].fetch_max(slot + 8, Ordering::Relaxed);
    true
}

fn free_slot(slot: u64) {
    if slot < SPAN[1].load(Ordering::Relaxed) {
        SLOTS.lock().unwrap_or_else(|e| e.into_inner()).remove(&slot);
    }
}

#[cfg(test)]
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
fn reset_slots() {
    SLOTS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    SPAN[0].store(u64::MAX, Ordering::Relaxed);
    SPAN[1].store(0, Ordering::Relaxed);
}

/// Before what shaders wrote goes into title memory at `at`, the bytes of
/// slots holding an answer stay as they are. The builder's store of a
/// compacted size lands frames later, by when the slot may be another
/// structure's. `None` if `merged` is already right.
pub(crate) fn keep_answers(at: usize, title: &[u8], merged: &[u8]) -> Option<Vec<u8>> {
    let (from, to) = (at as u64, (at + merged.len().min(title.len())) as u64);
    if from >= SPAN[1].load(Ordering::Relaxed) || to <= SPAN[0].load(Ordering::Relaxed) {
        return None;
    }
    let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut kept: Option<Vec<u8>> = None;
    for &slot in slots.range(from.saturating_sub(7)..to) {
        let (a, b) = ((slot.max(from) - from) as usize, ((slot + 8).min(to) - from) as usize);
        if merged[a..b] == title[a..b] {
            continue;
        }
        kept.get_or_insert_with(|| merged.to_vec())[a..b].copy_from_slice(&title[a..b]);
    }
    kept
}

fn put_answer(slot: u64, size: u64) {
    let bytes = size.to_le_bytes();
    crate::host::write_mapped(slot as *mut u8, bytes.as_ptr(), bytes.len());
}

/// Writes the answer into each compacted-size slot of a batched build.
fn answer_sizes(this: *mut c_void, n: u32, descs: u64) -> Vec<(u64, u64)> {
    let mut answered = Vec::new();
    let Some(bytes) = title_bytes(descs, ELEMENT_BYTES * (n as usize).min(4096)) else {
        return answered;
    };
    for (k, bytes) in bytes.chunks_exact(ELEMENT_BYTES).enumerate() {
        let Some(element) = Element::parse(bytes).filter(|e| e.desc.plausible() && (1..=8).contains(&e.postbuilds)) else {
            continue;
        };
        let Some(posts) = title_bytes(element.postbuild_descs, POSTBUILD_DESC_BYTES * element.postbuilds as usize) else {
            continue;
        };
        for post in posts.chunks_exact(POSTBUILD_DESC_BYTES) {
            let (slot, kind) = (qword(post, 0), dword(post, 8));
            if kind != COMPACTED_SIZE || title_bytes(slot, 8).is_none() {
                free_slot(slot);
                continue;
            }
            let inputs_at = descs + (k * ELEMENT_BYTES + 8) as u64;
            let Some((size, _)) = max_size(this, &element.desc.inputs, inputs_at) else {
                free_slot(slot);
                continue;
            };
            if !hold_slot(slot) {
                free_slot(slot);
                continue;
            }
            put_answer(slot, size);
            answered.push((slot, size));
        }
    }
    answered
}

/// What a batched build of `n` elements at `descs` asks for
/// (`crate::hwrt::stats`): read as [`answer_sizes`] reads it, nothing
/// written.
fn count_batched(n: u32, descs: u64) -> crate::hwrt::stats::Builds {
    let mut b = crate::hwrt::stats::Builds::default();
    let Some(bytes) = title_bytes(descs, ELEMENT_BYTES * (n as usize).min(4096)) else {
        b.unread += u64::from(n);
        return b;
    };
    for bytes in bytes.chunks_exact(ELEMENT_BYTES) {
        let Some(element) = Element::parse(bytes).filter(|e| e.desc.plausible()) else {
            b.unread += 1;
            continue;
        };
        let inputs = &element.desc.inputs;
        let refit = inputs.flags & PERFORM_UPDATE != 0;
        if inputs.top {
            b.top += 1;
            b.top_refits += u64::from(refit);
            b.instances += u64::from(inputs.count);
            b.top_dests.push(element.desc.dest);
        } else {
            b.bottom += 1;
            b.bottom_refits += u64::from(refit);
            b.bottom_dests.push(element.desc.dest);
        }
        let geometries = geometries(inputs);
        match &geometries {
            Some(gs) => {
                for g in gs {
                    b.geometries += 1;
                    match *g {
                        Geometry::Triangles {
                            index_format,
                            indices,
                            vertices,
                            vertex_stride,
                            ..
                        } => {
                            // DXGI_FORMAT_UNKNOWN: no index buffer.
                            let counted = if index_format == 0 { vertices } else { indices };
                            b.triangles += u64::from(counted / 3);
                            b.vertex_bytes += u64::from(vertices) * vertex_stride.min(1 << 12);
                        }
                        Geometry::Boxes { .. } => b.box_geometries += 1,
                    }
                }
            }
            None => b.geometry_unread += 1,
        }
        let told = geometries.and_then(|g| {
            TOLD_SIZES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sizes
                .get(&inputs.key(&g))
                .copied()
        });
        match told {
            Some(size) => b.result_bytes += size,
            None => b.result_unknown += 1,
        }
        if (1..=8).contains(&element.postbuilds)
            && let Some(posts) = title_bytes(element.postbuild_descs, POSTBUILD_DESC_BYTES * element.postbuilds as usize)
        {
            b.compactions += posts
                .chunks_exact(POSTBUILD_DESC_BYTES)
                .filter(|p| dword(p, 8) == COMPACTED_SIZE)
                .count() as u64;
        }
    }
    b
}

/// The maximum result size the builder told the title for `inputs`.
fn told(inputs: &Inputs, geometries: &[Geometry]) -> Option<u64> {
    TOLD_SIZES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sizes
        .get(&inputs.key(geometries))
        .copied()
}

/// The instance descriptions of top-level `inputs`, as the title passed
/// them (an array, or an array of pointers).
fn instance_descs(inputs: &Inputs) -> Option<Vec<crate::hwrt::check::Desc>> {
    use crate::hwrt::check::{DESC_BYTES, Desc};
    let n = inputs.count as usize;
    if n > 1 << 20 {
        return None;
    }
    if inputs.pointers {
        let pointers = title_bytes(inputs.descs, 8 * n)?;
        (0..n)
            .map(|k| Desc::parse(&title_bytes(qword(&pointers, 8 * k), DESC_BYTES)?))
            .collect()
    } else {
        title_bytes(inputs.descs, DESC_BYTES * n)?.chunks_exact(DESC_BYTES).map(Desc::parse).collect()
    }
}

/// A top level the check's sample waits for: its address, inputs, and
/// descriptions at the call.
type Watched = (u64, Inputs, std::sync::Arc<Vec<crate::hwrt::check::Desc>>);

/// `VICTORY_HWRT_CHECK=1` (`crate::hwrt::check`): what each element of a
/// batched build asks for, for the sample; nothing written. The top levels
/// the sample waits for, to be read again when the list is submitted
/// ([`check_submitted`]).
fn check_batched(n: u32, descs: u64) -> Vec<Watched> {
    let frame = crate::frame::current();
    let mut watched = Vec::new();
    let Some(bytes) = title_bytes(descs, ELEMENTS_MOST.min(n as usize) * ELEMENT_BYTES) else {
        return watched;
    };
    for bytes in bytes.chunks_exact(ELEMENT_BYTES) {
        let Some(element) = Element::parse(bytes).filter(|e| e.desc.plausible()) else {
            continue;
        };
        let inputs = &element.desc.inputs;
        if inputs.top {
            let dest = element.desc.dest;
            // The check copies arenas only: a top level in a title buffer
            // never reads (0.4.1: the one-instance ones), so it is not sampled.
            if crate::shadow::in_buffer(dest, 1).is_some() {
                continue;
            }
            let size = told(inputs, &[]).unwrap_or(64 * 1024 + 256 * u64::from(inputs.count));
            if let Some(call) = crate::hwrt::check::top_built(frame, dest, size, instance_descs(inputs)) {
                watched.push((dest, *inputs, call));
            }
        } else if let Some(gs) = geometries(inputs) {
            let triangles = gs
                .iter()
                .map(|g| match *g {
                    Geometry::Triangles { index_format, indices, vertices, .. } => {
                        // DXGI_FORMAT_UNKNOWN: no index buffer.
                        let counted = if index_format == 0 { vertices } else { indices };
                        u64::from(counted / 3)
                    }
                    Geometry::Boxes { .. } => 0,
                })
                .sum();
            crate::hwrt::check::bottom_built(element.desc.dest, triangles, told(inputs, &gs), gs);
        }
    }
    watched
}

/// The descriptions of the top levels in `watched` read again when title
/// list `list` is submitted (what the card reads: the title may write them
/// after its call). Deferred after the builder's call, so that a copy the
/// check records among its dispatches comes first.
fn check_submitted(list: *mut c_void, watched: Vec<Watched>) {
    // At this place of the list (with thin lists, when its calls are
    // translated, in order with the check's copy).
    crate::list::external(
        list as crate::object::This,
        Box::new(move |host| {
            for (dest, inputs, call) in watched {
                let per = if inputs.pointers { 8 } else { crate::hwrt::check::DESC_BYTES };
                host.defer_host_read(inputs.descs as usize, per * inputs.count as usize, move || {
                    if let Some(now) = instance_descs(&inputs) {
                        crate::hwrt::check::top_submitted(dest, &call, now);
                    }
                });
            }
            false
        }),
    );
}

/// Elements of one batched build looked at, at most.
const ELEMENTS_MOST: usize = 4096;

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
extern "system" fn batched(this: *mut c_void, list: *mut c_void, n: u32, descs: *const c_void) {
    if crate::hwrt::stats::on() {
        crate::hwrt::stats::batched(count_batched(n, descs as u64));
    }
    let watched = if crate::hwrt::check::on() { check_batched(n, descs as u64) } else { Vec::new() };
    let answered = if answers() {
        answer_sizes(this, n, descs as u64)
    } else {
        Vec::new()
    };
    // Read before the call: what the host mirrors after it.
    let mirrored = if crate::hwrt::on() { mirror_batched(this, n, descs as u64) } else { Vec::new() };
    let timed = if crate::hwrt::timing::on() { timed_before(list as usize, batched_call(n, descs as u64)) } else { None };
    // RT-4: the top levels the host writes are left out of the builder's
    // call (only when all of the array was read: else none is).
    let left_out: Vec<usize> = mirrored
        .iter()
        .filter_map(|m| match m {
            Mirrored::Top { direct, .. } => *direct,
            Mirrored::Bottom { native, .. } => native.as_ref().map(|n| n.0),
        })
        .collect();
    let kept = if left_out.is_empty() || n as usize > ELEMENTS_MOST { None } else { without(n, descs as u64, &left_out) };
    let real = REAL[BATCHED].load(Ordering::Relaxed);
    if real != 0 {
        // SAFETY: the method the title imported, with the title's arguments
        // (or the title's elements but those the host writes, in memory of
        // ours that lives through the call).
        let real: extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void) = unsafe { std::mem::transmute(real) };
        match &kept {
            Some((_, 0)) => {}
            Some((elements, count)) => real(this, list, *count, elements.as_ptr().cast()),
            None => real(this, list, n, descs),
        }
    }
    crate::hwrt::timing::after(list as crate::object::This, timed);
    if !watched.is_empty() {
        check_submitted(list, watched);
    }
    // The builder may have recorded a size while it ran; the title needs
    // ours when it reads the slot.
    for (slot, size) in answered {
        if title_bytes(slot, 8).is_some_and(|b| qword(&b, 0) != size) {
            put_answer(slot, size);
        }
    }
    // The host's structures, after the builder's dispatches on the same
    // list: the bottom levels first, then the top levels that name them.
    let list = list as crate::object::This;
    for m in &mirrored {
        if let Mirrored::Bottom { dest, kind, nodes, asked, triangles, ref native } = *m {
            if asked {
                crate::hwrt::host::size_asked();
            }
            match native {
                // RT-4 full: the builder left it out; the host writes it.
                Some((_, n)) if kept.is_some() => crate::hwrt::host::native(list, dest, kind, n.clone()),
                _ => crate::hwrt::host::bottom(list, dest, kind, nodes, triangles),
            }
        }
    }
    for m in mirrored {
        if let Mirrored::Top { dest, descs, size, direct } = m {
            crate::hwrt::host::top(list, dest, descs, size, direct.is_some() && kept.is_some());
        }
    }
}

/// What the host mirrors of one element of a batched build
/// (`VICTORY_HWRT=1`, `crate::hwrt::host`).
enum Mirrored {
    /// `asked`: the size was asked of the builder again.
    /// `triangles`: what its geometry descriptions hold (`VICTORY_HWRT_LEAVES`).
    /// `native` (`VICTORY_HWRT_NATIVE_BUILD`): written by the host from its
    /// inputs, the element's place in the array (left out of the builder's call).
    Bottom { dest: u64, kind: crate::hwrt::host::Kind, nodes: Option<u64>, asked: bool, triangles: Option<u64>, native: Option<(usize, crate::hwrt::host::Native)> },
    /// `size`: the most bytes the builder said the top level takes
    /// (`VICTORY_HWRT_SLOTS` reads its nodes that far); `direct`: written by
    /// the host (RT-4), the element's place in the array (left out of the
    /// builder's call).
    Top { dest: u64, descs: Option<Vec<crate::hwrt::check::Desc>>, size: Option<u64>, direct: Option<usize> },
}

/// RT-4 full (`VICTORY_HWRT_NATIVE_BUILD`): a bottom-level build the host
/// writes itself: triangles only (procedural geometry stays the builder's),
/// a lone leaf a triangle in input order after the header, room for them in
/// what the builder told the title (`nodes`, none for a refit of one the
/// host wrote). The load pass's dispatches and the title memory they read.
fn native_of(inputs: &Inputs, nodes: Option<u64>) -> Option<crate::hwrt::host::Native> {
    const R32_UINT: u32 = 42;
    const R16_UINT: u32 = 57;
    let mut out = crate::hwrt::host::Native { geometries: Vec::new(), triangles: 0, ranges: Vec::new() };
    for g in geometries(inputs)? {
        let Geometry::Triangles { transform, index_format, vertex_format, indices, vertices, index_buffer, vertex_buffer, vertex_stride, .. } = g else {
            return None;
        };
        let index_bytes = match index_format {
            0 => 0,
            R32_UINT | 39 => 4,
            R16_UINT | 53 => 2,
            _ => return None,
        };
        let triangles = if index_format == 0 { vertices } else { indices } / 3;
        out.geometries.push(crate::hwrt::load::Geometry {
            triangles,
            first_leaf: 1 + out.triangles,
            vertex_buffer,
            stride: u32::try_from(vertex_stride).ok()?,
            vertex_format,
            index_buffer,
            index_format,
            transform,
        });
        out.triangles = out.triangles.checked_add(triangles)?;
        out.ranges.push((vertex_buffer, u64::from(vertices.max(1)) * vertex_stride.max(4)));
        if index_format != 0 {
            out.ranges.push((index_buffer, u64::from(indices) * index_bytes));
        }
        if transform != 0 {
            out.ranges.push((transform, 48));
        }
    }
    let need = u64::from(crate::hwrt::load::nodes_with_tree(out.triangles));
    nodes.is_none_or(|n| n >= need).then_some(out)
}

/// The batched array without the elements at `left_out` (RT-4: top levels
/// the host writes), and how many are left.
fn without(n: u32, descs: u64, left_out: &[usize]) -> Option<(Vec<u8>, u32)> {
    let bytes = title_bytes(descs, ELEMENTS_MOST.min(n as usize) * ELEMENT_BYTES)?;
    let kept: Vec<u8> = bytes
        .chunks_exact(ELEMENT_BYTES)
        .enumerate()
        .filter(|(k, _)| !left_out.contains(k))
        .flat_map(|(_, e)| e.iter().copied())
        .collect();
    let count = (kept.len() / ELEMENT_BYTES) as u32;
    Some((kept, count))
}

/// The elements of a batched build as the host mirrors them: a bottom
/// level's size in nodes from what the builder told the title, a top
/// level's instance descriptions.
fn mirror_batched(this: *mut c_void, n: u32, descs: u64) -> Vec<Mirrored> {
    let Some(bytes) = title_bytes(descs, ELEMENTS_MOST.min(n as usize) * ELEMENT_BYTES) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (k, bytes) in bytes.chunks_exact(ELEMENT_BYTES).enumerate() {
        let Some(element) = Element::parse(bytes).filter(|e| e.desc.plausible()) else {
            continue;
        };
        let inputs = &element.desc.inputs;
        let dest = element.desc.dest;
        if inputs.top {
            let descs_read = instance_descs(inputs);
            let direct_ready = crate::hwrt::host::direct_ready();
            let size = if crate::hwrt::slots_on() || direct_ready {
                max_size(this, inputs, descs + (k * ELEMENT_BYTES + 8) as u64).map(|(size, _)| size)
            } else {
                None
            };
            // RT-4 (VICTORY_HWRT_DIRECT=1): the host writes it, the builder
            // leaves it out: a build (not a refit) of readable descriptions,
            // nothing asked after it, room for the host's layout in what the
            // builder told the title, in plain title memory (arenas; a title
            // buffer's copy is in states the put pass does not know).
            let direct = direct_ready
                && descs_read.is_some()
                && crate::shadow::in_buffer(dest, 1).is_none()
                && inputs.flags & PERFORM_UPDATE == 0
                && element.postbuilds == 0
                && size.is_some_and(|size| size >= crate::hwrt::direct::bytes_at_most(inputs.count));
            out.push(Mirrored::Top { dest, descs: descs_read, size, direct: direct.then_some(k) });
        } else {
            let update = inputs.flags & PERFORM_UPDATE != 0 && element.desc.source == dest;
            let kind = if update { crate::hwrt::host::Kind::Update } else { crate::hwrt::host::Kind::Build };
            // The title asks the builder for a size once per shape and keeps
            // it (B-0101: told for about one bottom-level build in thirty),
            // so the builder is asked again for the inputs of this build, as
            // the size answer does. An update of a mirrored structure keeps
            // its size.
            let (nodes, asked) = if update && crate::hwrt::host::mirrored(dest) {
                (None, false)
            } else {
                match max_size(this, inputs, descs + (k * ELEMENT_BYTES + 8) as u64) {
                    Some((size, how)) => (Some(size / 64), how == ASKED_AGAIN),
                    None => (None, false),
                }
            };
            let triangles = geometries(inputs).map(|gs| gs.iter().map(|g| match *g {
                // DXGI_FORMAT_UNKNOWN: no index buffer.
                Geometry::Triangles { index_format, indices, vertices, .. } => {
                    let counted = if index_format == 0 { vertices } else { indices };
                    u64::from(counted / 3)
                }
                Geometry::Boxes { .. } => 0,
            }).sum());
            let native = if crate::hwrt::host::native_ready() && crate::shadow::in_buffer(dest, 1).is_none() {
                native_of(inputs, if update && crate::hwrt::host::native_source(dest) { None } else { nodes })
            } else {
                None
            };
            // VICTORY_HWRT_GEOMETRY: every geometry marked opaque by the title (and, for the
            // census, its triangles in opaque geometries against all).
            if victory_shader::emit::hwrt_geometry() {
                let gs = geometries(inputs).unwrap_or_default();
                let count = |g: &Geometry| match *g {
                    Geometry::Triangles { index_format, indices, vertices, .. } => u64::from(if index_format == 0 { vertices } else { indices } / 3),
                    Geometry::Boxes { .. } => 0,
                };
                let opaque_triangles: u64 = gs.iter().filter(|g| matches!(**g, Geometry::Triangles { flags, .. } if flags & 1 != 0)).map(count).sum();
                let all_triangles: u64 = gs.iter().map(count).sum();
                crate::hwrt::host::opaque_geometry(dest, opaque_triangles, all_triangles);
            }
            out.push(Mirrored::Bottom { dest, kind, nodes, asked, triangles, native: native.map(|n| (k, n)) });
        }
    }
    out
}

/// The unpacked size in 64-byte nodes of the packed static structure whose
/// header is at `at` in title memory (version 6, marks of a bottom level
/// and of a packed one; its node count without the last node).
fn packed_nodes(at: u64) -> Option<u64> {
    let b = title_bytes(at, 8)?;
    let (version, nodes) = (dword(&b, 0), u64::from(dword(&b, 4)));
    (version & 0xffff == 6 && (version >> 16) & 0x8100 == 0x8100 && nodes > 0).then_some(nodes + 1)
}

const BATCHED_SYMBOL: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const PREBUILD_SYMBOL: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";

/// The rehydration and copy methods, by name and class only: their return
/// type and arguments (a list, a count, descriptions, sizes; a list, two
/// addresses, a mode) are not part of the match, so a decoration we have not
/// seen still binds. (The title's rehydration returns an `HRESULT`,
/// `@@QEAAJ`: a prefix with the void return, `@@QEAAX`, bound nothing, and no
/// static was ever mirrored: 0.4.1, B-0141.)
const REHYDRATE_PREFIX: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAA";
const COPY_PREFIX: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAA";

/// A method of up to six integer or pointer arguments (the object first),
/// called with what its wrapper was called with; what it returns in the
/// return register (an `HRESULT`, or nothing for a void method).
type Plain = extern "system" fn(*mut c_void, usize, usize, usize, usize, usize) -> isize;

/// Calls the real method `which` with the title's arguments, and gives back
/// what it returned.
fn call_real(which: usize, this: *mut c_void, a: [usize; 5]) -> isize {
    let real = REAL[which].load(Ordering::Relaxed);
    if real == 0 {
        return 0;
    }
    // SAFETY: the method the title imported, with the title's arguments
    // (integers and pointers only; a sixth slot it does not take is passed
    // as it was found and not read). A void method leaves the return
    // register as it was: the title does not read it.
    let real: Plain = unsafe { std::mem::transmute(real) };
    real(this, a[0], a[1], a[2], a[3], a[4])
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X`:
/// a list, the number of structures (32 bits), their descriptions and
/// sizes; it returns an `HRESULT`, passed back.
extern "system" fn rehydrate(this: *mut c_void, list: usize, n: usize, descs: usize, sizes: usize, more: usize) -> isize {
    // `n` is an unsigned int: the register's upper half is not the title's.
    let n = n as u32 as usize;
    if crate::hwrt::stats::on() {
        crate::hwrt::stats::rehydrate(n as u32);
    }
    // The structures and their unpacked sizes, read before the builder
    // unpacks them (the packed headers are in title memory).
    let structures: Vec<(u64, Option<u64>)> = if crate::hwrt::on() {
        title_bytes(descs as u64, BUILD_DESC_BYTES * n.min(ELEMENTS_MOST))
            .map(|b| {
                b.chunks_exact(BUILD_DESC_BYTES)
                    .map(|d| qword(d, 0))
                    .filter(|&dest| dest != 0 && dest.is_multiple_of(256))
                    .map(|dest| (dest, packed_nodes(dest)))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let timed = timed_before(list, crate::hwrt::timing::Call::Rehydrate);
    let result = call_real(REHYDRATE, this, [list, n, descs, sizes, more]);
    crate::hwrt::timing::after(list as crate::object::This, timed);
    if !structures.is_empty() {
        crate::hwrt::host::rehydrated(list as crate::object::This, &structures);
    }
    result
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`: a list, the
/// destination and source addresses, the copy mode.
extern "system" fn copy(this: *mut c_void, list: usize, dest: usize, source: usize, mode: usize, more: usize) -> isize {
    if crate::hwrt::stats::on() {
        crate::hwrt::stats::copy(mode as u32);
    }
    // RT-4 full: a copy of a structure the host wrote is the host's.
    if crate::hwrt::native_on() && (mode as u32) < 2 && crate::hwrt::host::native_source(source as u64) {
        crate::hwrt::host::native_copy(list as crate::object::This, dest as u64, source as u64);
        return 0;
    }
    let timed = timed_before(list, crate::hwrt::timing::Call::Copy);
    let result = call_real(COPY, this, [list, dest, source, mode, more]);
    crate::hwrt::timing::after(list as crate::object::This, timed);
    // Clone (0) and compact (1) keep the structure's layout.
    if crate::hwrt::on() && (mode as u32) < 2 {
        crate::hwrt::host::copied(list as crate::object::This, dest as u64, source as u64);
    }
    result
}

/// `VICTORY_HWRT_BUILDER_TIME=1`: the first stamp of a builder call.
fn timed_before(list: usize, call: crate::hwrt::timing::Call) -> Option<usize> {
    if crate::hwrt::timing::on() { crate::hwrt::timing::before(list as crate::object::This, call) } else { None }
}

/// What a batched build holds, for its time: top levels, else bottom-level
/// builds, else refits only.
fn batched_call(n: u32, descs: u64) -> crate::hwrt::timing::Call {
    use crate::hwrt::timing::Call;
    let Some(bytes) = title_bytes(descs, ELEMENTS_MOST.min(n as usize) * ELEMENT_BYTES) else {
        return Call::Builds;
    };
    let elements: Vec<Inputs> = bytes
        .chunks_exact(ELEMENT_BYTES)
        .filter_map(Element::parse)
        .filter(|e| e.desc.plausible())
        .map(|e| e.desc.inputs)
        .collect();
    if elements.iter().any(|i| i.top) {
        Call::Tops
    } else if elements.iter().all(|i| i.flags & PERFORM_UPDATE != 0) && !elements.is_empty() {
        Call::Refits
    } else {
        Call::Builds
    }
}

fn wrapper_of(symbol: &str) -> Option<(usize, usize)> {
    match symbol {
        BATCHED_SYMBOL => Some((BATCHED, batched as *const () as usize)),
        PREBUILD_SYMBOL => Some((PREBUILD, prebuild as *const () as usize)),
        s if s.starts_with(REHYDRATE_PREFIX) => Some((REHYDRATE, rehydrate as *const () as usize)),
        s if s.starts_with(COPY_PREFIX) => Some((COPY, copy as *const () as usize)),
        _ => None,
    }
}

/// The address to bind instead of the builder's own method: when compacted
/// sizes are answered and this is one of the two methods involved, or when
/// the builder's calls are counted (`VICTORY_HWRT_STATS=1`, all four).
pub fn hook(symbol: &str, real: usize) -> Option<usize> {
    let counted = crate::hwrt::stats::on() || crate::hwrt::check::on() || crate::hwrt::on() || crate::hwrt::timing::on();
    let (which, wrapper) = wrapper_of(symbol)?;
    let answering = answers() && matches!(which, BATCHED | PREBUILD);
    if !answering && !counted {
        return None;
    }
    REAL[which].store(real, Ordering::Relaxed);
    Some(wrapper)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc_bytes(dest: u64, flags: u32, count: u32, descs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(dest.to_le_bytes()); // result
        b.extend(1u32.to_le_bytes()); // bottom level
        b.extend(flags.to_le_bytes());
        b.extend(count.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // desc layout: an array
        b.extend(descs.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // source
        b.extend(0x1_dc00_0000u64.to_le_bytes()); // scratch
        assert_eq!(b.len(), BUILD_DESC_BYTES);
        b
    }

    fn element_bytes(desc: &[u8], postbuilds: u32, postbuild_descs: u64) -> Vec<u8> {
        let mut b = desc.to_vec();
        b.extend(u64::from(postbuilds).to_le_bytes());
        b.extend(postbuild_descs.to_le_bytes());
        b.extend([0u8; 16]);
        assert_eq!(b.len(), ELEMENT_BYTES);
        b
    }

    fn triangles(indices: u32, vertices: u32, buffer: u64) -> Geometry {
        Geometry::Triangles {
            flags: 1,
            transform: 0,
            index_format: 57,
            vertex_format: 6,
            indices,
            vertices,
            index_buffer: buffer,
            vertex_buffer: buffer + 0x100,
            vertex_stride: 12,
        }
    }

    fn geometry_bytes(indices: u32, vertices: u32) -> Vec<u8> {
        let mut b = vec![0u8; GEOMETRY_DESC_BYTES];
        b[0..4].copy_from_slice(&0u32.to_le_bytes()); // triangles
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        b[16..20].copy_from_slice(&57u32.to_le_bytes());
        b[20..24].copy_from_slice(&6u32.to_le_bytes());
        b[24..28].copy_from_slice(&indices.to_le_bytes());
        b[28..32].copy_from_slice(&vertices.to_le_bytes());
        b
    }

    #[test]
    fn sizes_are_answered_unless_switched_off() {
        assert!(parse_answers(None));
        assert!(parse_answers(Some("1")));
        assert!(!parse_answers(Some(" 0 ")));
    }

    /// The rehydration wrapper gives back what the builder's method returns
    /// (the title's import returns an `HRESULT`), and passes the count as
    /// the 32 bits it is.
    #[test]
    fn a_wrapped_method_gives_back_what_the_builder_returns() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        extern "system" fn builder(_: *mut c_void, list: usize, n: usize, _: usize, _: usize, _: usize) -> isize {
            (list as isize) << 8 | n as isize
        }
        let before = REAL[REHYDRATE].swap(builder as *const () as usize, Ordering::Relaxed);
        let got = rehydrate(std::ptr::null_mut(), 0x5, 0xdead_0000_0000_0003, 0, 0, 0);
        REAL[REHYDRATE].store(before, Ordering::Relaxed);
        assert_eq!(got, 0x5 << 8 | 3);
        // A builder that is not there: nothing called, 0.
        let before = REAL[COPY].swap(0, Ordering::Relaxed);
        assert_eq!(copy(std::ptr::null_mut(), 0, 0, 0, 9, 0), 0);
        REAL[COPY].store(before, Ordering::Relaxed);
    }

    #[test]
    fn only_the_two_methods_are_wrapped() {
        assert_eq!(wrapper_of(BATCHED_SYMBOL).map(|w| w.0), Some(BATCHED));
        assert_eq!(wrapper_of(PREBUILD_SYMBOL).map(|w| w.0), Some(PREBUILD));
        assert_eq!(wrapper_of("?SomethingElse@XboxBvhBuilder@@QEAAXXZ"), None);
        // The two counted ones (VICTORY_HWRT_STATS), by name and class only.
        // The title's own decorations (it returns an HRESULT: `QEAAJ`), and
        // a void one.
        let rehydrate = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
        assert_eq!(wrapper_of(rehydrate).map(|w| w.0), Some(REHYDRATE));
        let void = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
        assert_eq!(wrapper_of(void).map(|w| w.0), Some(REHYDRATE));
        let copy = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
        assert_eq!(wrapper_of(copy).map(|w| w.0), Some(COPY));
        assert_eq!(wrapper_of("?CopyRaytracingAccelerationStructure@Other@@QEAAXXZ"), None);
    }

    /// One batched element: the standard desc, then postbuild count and
    /// address (80 bytes).
    fn element(dest: u64, top: bool, flags: u32, count: u32, descs: u64, source: u64, posts: (u32, u64)) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(dest.to_le_bytes());
        b.extend(u32::from(!top).to_le_bytes());
        b.extend(flags.to_le_bytes());
        b.extend(count.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(descs.to_le_bytes());
        b.extend(source.to_le_bytes());
        b.extend(0x1_dc00_0000u64.to_le_bytes());
        b.extend(u64::from(posts.0).to_le_bytes());
        b.extend(posts.1.to_le_bytes());
        b.extend([0u8; 16]);
        assert_eq!(b.len(), ELEMENT_BYTES);
        b
    }

    #[test]
    fn a_batched_build_is_counted_without_writing() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let triangles = |index_format: u32, indices: u32, vertices: u32| {
            let mut b = geometry_bytes(indices, vertices);
            b[16..20].copy_from_slice(&index_format.to_le_bytes());
            b[48..56].copy_from_slice(&12u64.to_le_bytes());
            b
        };
        let mut boxes = vec![0u8; GEOMETRY_DESC_BYTES];
        boxes[0..4].copy_from_slice(&1u32.to_le_bytes());
        boxes[8..16].copy_from_slice(&40u64.to_le_bytes());
        let one = triangles(57, 300, 120);
        let two = [triangles(0, 0, 90), boxes].concat();
        let post = |slot: u64, kind: u32| [slot.to_le_bytes(), u64::from(kind).to_le_bytes()].concat();
        let slots = Box::new([0u64; 2]);
        let posts = [post(std::ptr::from_ref(&slots[0]) as u64, COMPACTED_SIZE), post(std::ptr::from_ref(&slots[1]) as u64, 3)].concat();
        let elements = [
            element(0xd_6000_0100, false, 0xa, 1, one.as_ptr() as u64, 0, (2, posts.as_ptr() as u64)),
            element(0xd_6000_4100, false, 0xa | PERFORM_UPDATE, 2, two.as_ptr() as u64, 0xd_6000_4100, (0, 0)),
            element(0xd_7000_0000, true, 0, 7, 0x6_0000_0000, 0, (0, 0)),
            vec![0u8; ELEMENT_BYTES],
        ]
        .concat();
        // The builder told the title the first one's size.
        let first = Inputs::parse(&elements[8..]).unwrap();
        TOLD_SIZES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(first.key(&geometries(&first).unwrap()), 0x5000);
        let before = elements.clone();
        let got = count_batched(4, elements.as_ptr() as u64);
        assert_eq!(elements, before);
        assert_eq!(*slots, [0, 0]);
        let want = crate::hwrt::stats::Builds {
            unread: 1,
            bottom: 2,
            bottom_refits: 1,
            top: 1,
            top_refits: 0,
            instances: 7,
            geometries: 3,
            box_geometries: 1,
            triangles: 100 + 30,
            vertex_bytes: 120 * 12 + 90 * 12,
            geometry_unread: 0,
            result_bytes: 0x5000,
            result_unknown: 2,
            compactions: 1,
            bottom_dests: vec![0xd_6000_0100, 0xd_6000_4100],
            top_dests: vec![0xd_7000_0000],
        };
        assert_eq!(got, want);
        // Unreadable descriptions: all unread.
        assert_eq!(count_batched(3, 0).unread, 3);
    }

    #[test]
    fn a_batched_element_holds_its_postbuild_descs() {
        let desc = desc_bytes(0xd_6000_8700, 0xa, 1, 0xd_1000_6ed0);
        let e = element_bytes(&desc, 1, 0x5f_f000_5d50);
        let got = Element::parse(&e).unwrap();
        assert_eq!(
            (got.desc.dest, got.postbuilds, got.postbuild_descs),
            (0xd_6000_8700, 1, 0x5f_f000_5d50)
        );
        assert!(got.desc.plausible());
        assert_eq!(got.desc.inputs, Inputs::parse(&desc[8..]).unwrap());
        assert_eq!(Element::parse(&e[..72]), None);
    }

    #[test]
    fn sizes_follow_from_counts_not_from_addresses() {
        let inputs = |flags, descs| Inputs {
            top: false,
            flags,
            count: 1,
            pointers: false,
            descs,
        };
        let key = inputs(0xa, 0x1000).key(&[triangles(300, 120, 0x7000)]);
        assert_eq!(key, inputs(0xa, 0x2000).key(&[triangles(300, 120, 0x9000)]));
        assert_ne!(key, inputs(0xa, 0x1000).key(&[triangles(303, 120, 0x7000)]));
        assert_ne!(key, inputs(0xa, 0x1000).key(&[triangles(300, 121, 0x7000)]));
        assert_ne!(key, inputs(0xb, 0x1000).key(&[triangles(300, 120, 0x7000)]));
        assert_ne!(
            key,
            inputs(0xa, 0x1000).key(&[Geometry::Boxes {
                flags: 1,
                count: 100,
                boxes: 0x7000,
                stride: 24
            }])
        );
    }

    #[test]
    fn told_sizes_are_bounded() {
        let mut told = Told::default();
        for key in 0..TOLD as u64 + 10 {
            told.put(key, key + 1);
        }
        told.put(TOLD as u64 + 9, 7);
        assert_eq!((told.sizes.len(), told.order.len()), (TOLD, TOLD));
        assert_eq!(told.sizes.get(&9), None);
        assert_eq!(told.sizes.get(&10), Some(&11));
        assert_eq!(told.sizes.get(&(TOLD as u64 + 9)), Some(&7));
    }

    #[test]
    fn a_late_store_stays_off_an_answered_slot() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_slots();
        let title = Box::new([0x11u8; 32]);
        let at = title.as_ptr() as usize;
        let mut merged = *title;
        merged[4..20].fill(0x22);
        assert_eq!(keep_answers(at, &*title, &merged), None);
        let slot = at as u64 + 8;
        assert!(hold_slot(slot));
        let kept = keep_answers(at, &*title, &merged).unwrap();
        assert_eq!(
            (&kept[4..8], &kept[8..16], &kept[16..20]),
            (&[0x22; 4][..], &[0x11; 8][..], &[0x22; 4][..])
        );
        let kept = keep_answers(at + 12, &title[12..], &merged[12..]).unwrap();
        assert_eq!((&kept[..4], &kept[4..8]), (&[0x11; 4][..], &[0x22; 4][..]));
        assert_eq!(keep_answers(at, &*title, &*title), None);
        assert_eq!(keep_answers(at + 16, &title[16..], &merged[16..]), None);
        free_slot(slot);
        assert_eq!(keep_answers(at, &*title, &merged), None);
    }

    /// The builder's prebuild method in the test below: 0x1000 a geometry.
    extern "system" fn told(_: *mut c_void, inputs: *const c_void, _: *const c_void, info: *mut u64) {
        // SAFETY: the test's inputs and its three qwords.
        unsafe {
            let n = inputs.cast::<u32>().add(2).read_unaligned();
            info.write(u64::from(n) * 0x1000);
            info.add(1).write(0x40);
            info.add(2).write(0x20);
        }
    }

    #[test]
    fn a_compacted_size_is_answered_with_what_the_builder_said() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_slots();
        let post = |slot: u64, kind: u32| {
            let mut b = slot.to_le_bytes().to_vec();
            b.extend(u64::from(kind).to_le_bytes());
            b
        };
        REAL[PREBUILD].store(told as *const () as usize, Ordering::Relaxed);
        let slots = Box::new([0xAAAAu64; 4]);
        let slot = |k: usize| std::ptr::from_ref(&slots[k]) as u64;
        let posts = [
            post(slot(0), COMPACTED_SIZE),
            post(slot(1), COMPACTED_SIZE),
            [post(slot(2), COMPACTED_SIZE), post(slot(3), 3)].concat(),
        ];
        // The title asks the first structure's size before the build.
        let asked = geometry_bytes(300, 120);
        let asked_desc = desc_bytes(0x100, 0xa, 2, asked.as_ptr() as u64);
        let mut info = [0u64; 3];
        prebuild(
            std::ptr::null_mut(),
            asked_desc[8..].as_ptr().cast(),
            std::ptr::null(),
            info.as_mut_ptr(),
        );
        assert_eq!(info[0], 0x2000);
        // Three builds: one was told, two are asked of the builder again.
        let (one, two, three) = (geometry_bytes(600, 120), geometry_bytes(30, 90), geometry_bytes(30, 90));
        let descs = [
            element_bytes(&desc_bytes(0xd_6000_0100, 0xa, 2, one.as_ptr() as u64), 1, posts[0].as_ptr() as u64),
            element_bytes(&desc_bytes(0xd_6000_4100, 0xa, 3, two.as_ptr() as u64), 1, posts[1].as_ptr() as u64),
            element_bytes(&desc_bytes(0xd_6000_8100, 0xa, 1, three.as_ptr() as u64), 2, posts[2].as_ptr() as u64),
        ];
        let elements = [descs[0].as_slice(), descs[1].as_slice(), descs[2].as_slice()].concat();
        // A slot that held an older answer and is now asked for another
        // kind of information is the builder's again.
        assert!(hold_slot(slot(3)));
        let answered = answer_sizes(std::ptr::null_mut(), 3, elements.as_ptr() as u64);
        assert_eq!(answered, [(slot(0), 0x2000), (slot(1), 0x3000), (slot(2), 0x1000)]);
        assert_eq!(*slots, [0x2000, 0x3000, 0x1000, 0xAAAA]);
        // The builder's stores land late: off the answered slots only.
        let title: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
        let kept = keep_answers(slot(0) as usize, &title, &[0x77; 32]).unwrap();
        assert_eq!((&kept[..24], &kept[24..]), (&title[..24], &[0x77; 8][..]));
        for s in [slot(0), slot(1), slot(2)] {
            free_slot(s);
        }
    }
}
