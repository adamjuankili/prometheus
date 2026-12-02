//! `VICTORY_HWRT_CHECK=1` (RT-1b of native ray tracing): the mirror's model
//! ([`super::mirror`]) held against the title's own structures in real
//! frames, before anything is built from it. Needs the title's builder
//! (`VICTORY_BVH_BUILDER=1`): without it there are no structures.
//!
//! 1. At a top-level build (`crate::dxr`), from every
//!    `VICTORY_HWRT_CHECK_FRAMES` frames (600) on: one TLAS is chosen (in
//!    turn among the frame's), with the instance descriptions the title
//!    passed (CPU memory, 64 bytes each); later builds of the same TLAS
//!    replace them until its bytes are copied. Each build of it is read
//!    again when its list is submitted (what the card reads: the title may
//!    write them after its call). Bottom-level builds leave their triangle
//!    count and the size the builder told.
//! 2. At the first use of title memory by address of a list in a later
//!    frame (`crate::memory`, where the arenas are in their common state),
//!    the TLAS's bytes and those of up to [`SAMPLED`] of the bottom levels
//!    its descriptions name are copied from the arenas, as the card holds
//!    them, into memory the CPU reads. Pages with no arena copy are not;
//!    where each structure's header was is kept. When that list is
//!    submitted, the descriptions of the last build of the TLAS submitted
//!    before it become the sample's (lists are recorded in one order and
//!    submitted in another: the copy holds what the submitted builds left).
//! 3. [`WAIT`] frames later the copy is read: the TLAS by the model, every
//!    instance node against the description of its slot (BLAS address,
//!    mask, the low 24 bits of dword 12 against `InstanceID`, dword 13
//!    against contribution and flags, dwords 0-11 against the transform bit
//!    for bit, and the walk's world-to-object inverted against it within
//!    1e-4), and by content against any description (another order, or
//!    other instances); and the sampled bottom levels by the model
//!    (mirrored or why not, triangles found against the triangles their
//!    last build asked for, whether the instance's root is the header's).
//!
//! One line "hwrt check" a sample, at warn level, ending "verdict: agrees"
//! or "verdict: differs" with the first difference.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::mirror::{self, Memory};

/// `VICTORY_HWRT_CHECK=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // The compare line rides on the samples.
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_CHECK") || super::compare::rays() > 0)
}

/// `VICTORY_HWRT_CHECK_FRAMES`: frames between samples (600; at least 30).
fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_HWRT_CHECK_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(600)
            .max(30)
    })
}

/// Bytes of one `D3D12_RAYTRACING_INSTANCE_DESC`.
pub(crate) const DESC_BYTES: usize = 64;
/// Bottom levels copied a sample, at most.
pub(crate) const SAMPLED: usize = 24;
/// Bytes copied of a TLAS / of a bottom level, at most; of a bottom level
/// whose size the builder was not seen to tell.
const TLAS_MOST: u64 = 16 << 20;
const BLAS_MOST: u64 = 4 << 20;
/// Frames between a copy and its reading (the copies' list has run).
const WAIT: u64 = 12;
/// Bottom levels whose last build is remembered.
const ASKED_MOST: usize = 1 << 16;

/// One instance description as the title passed it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Desc {
    pub(crate) transform: [u32; 12],
    pub(crate) id: u32,
    pub(crate) mask: u8,
    pub(crate) contribution: u32,
    pub(crate) flags: u8,
    pub(crate) blas: u64,
}

impl Desc {
    pub(crate) fn parse(b: &[u8]) -> Option<Desc> {
        if b.len() < DESC_BYTES {
            return None;
        }
        let dword = |k: usize| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
        let (w12, w13) = (dword(12), dword(13));
        Some(Desc {
            transform: std::array::from_fn(dword),
            id: w12 & 0x00ff_ffff,
            mask: (w12 >> 24) as u8,
            contribution: w13 & 0x00ff_ffff,
            flags: (w13 >> 24) as u8,
            blas: u64::from(dword(14)) | u64::from(dword(15)) << 32,
        })
    }

    /// The 64 bytes of the `D3D12_RAYTRACING_INSTANCE_DESC` it was read from.
    pub(crate) fn to_bytes(&self) -> [u8; DESC_BYTES] {
        let mut b = [0u8; DESC_BYTES];
        for (k, w) in self.transform.iter().enumerate() {
            b[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        b[48..52].copy_from_slice(&(self.id & 0x00ff_ffff | u32::from(self.mask) << 24).to_le_bytes());
        b[52..56].copy_from_slice(&(self.contribution & 0x00ff_ffff | u32::from(self.flags) << 24).to_le_bytes());
        b[56..64].copy_from_slice(&self.blas.to_le_bytes());
        b
    }

    /// The builder puts it in the structure: it names a bottom level and
    /// some ray can see it.
    fn active(&self) -> bool {
        self.blas != 0 && self.mask != 0
    }
}

/// A title range copied to `offset` of the copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Piece {
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) offset: u64,
}

/// The copied bytes, read as title memory.
pub(crate) struct Copied<'a> {
    /// Sorted by `at`.
    pieces: &'a [Piece],
    bytes: &'a [u8],
}

impl<'a> Copied<'a> {
    pub(crate) fn new(pieces: &'a mut [Piece], bytes: &'a [u8]) -> Self {
        pieces.sort_by_key(|p| p.at);
        Self { pieces, bytes }
    }

    fn dword(&self, at: u64) -> Option<u32> {
        let k = self.pieces.partition_point(|p| p.at <= at).checked_sub(1)?;
        let p = &self.pieces[k];
        let inside = at.checked_sub(p.at).filter(|&o| o + 4 <= p.len)?;
        let from = (p.offset + inside) as usize;
        Some(u32::from_le_bytes(self.bytes.get(from..from + 4)?.try_into().ok()?))
    }
}

impl Memory for Copied<'_> {
    fn read(&self, at: u64, words: &mut [u32]) -> bool {
        for (k, w) in words.iter_mut().enumerate() {
            match self.dword(at + 4 * k as u64) {
                Some(v) => *w = v,
                None => return false,
            }
        }
        true
    }
}

/// What a sample found.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Report {
    pub(crate) descs: usize,
    pub(crate) active: usize,
    /// Instance nodes the model found, and the TLAS's fault if it found none.
    pub(crate) nodes: usize,
    pub(crate) tlas_fault: Option<mirror::Fault>,
    /// Nodes whose slot has no description.
    pub(crate) beyond: usize,
    pub(crate) agree_blas: usize,
    pub(crate) agree_mask: usize,
    pub(crate) agree_id: usize,
    pub(crate) agree_flags: usize,
    pub(crate) agree_words: usize,
    pub(crate) agree_walk: usize,
    pub(crate) sampled: usize,
    pub(crate) mirrored: usize,
    pub(crate) unread: usize,
    pub(crate) other_faults: usize,
    pub(crate) first_fault: Option<mirror::Fault>,
    pub(crate) triangles: u64,
    pub(crate) known: usize,
    pub(crate) asked: u64,
    pub(crate) found_of_known: u64,
    pub(crate) agree_triangles: usize,
    pub(crate) roots_at_header: usize,
    pub(crate) bad_vertices: usize,
    /// Bottom levels whose walk from the header's root gives the same
    /// triangles as the linear reading the decode pass does
    /// (`mirror::linear_records`), of those walked from it.
    pub(crate) linear: usize,
    /// Of those, the leaf nodes the walk found against header dword 3.
    pub(crate) count_is_nodes: usize,
    /// Header dword 0 of the TLAS; of the sampled bottom levels, those with
    /// a built structure's version (6 in the low half) and those still
    /// marked packed (0x100 in the high half: never rehydrated).
    pub(crate) tlas_word0: Option<u32>,
    pub(crate) built_headers: usize,
    pub(crate) packed: usize,
    /// Nodes whose fields are those of some description, wherever it is
    /// (all fields, dwords 0-11 bit for bit); of the others, those whose
    /// BLAS, mask, id, flags and contribution are some description's (the
    /// same instance with another transform).
    pub(crate) by_content: usize,
    pub(crate) same_but_transform: usize,
    /// Nodes whose walk transform inverted is their own dwords 0-11.
    pub(crate) self_consistent: usize,
    /// Nodes held against the description their dword 28 names, not their
    /// slot's.
    pub(crate) by_dword28: usize,
    /// Of the nodes matching exactly one description by content: those
    /// whose dword 28 + k is that description's index, and its own slot.
    pub(crate) tail_is_index: [usize; 4],
    pub(crate) tail_is_slot: [usize; 4],
    /// The first node matched by content away from its slot: slot,
    /// description index, dwords 28-31.
    pub(crate) moved: Option<(u32, u32, [u32; 4])>,
    /// Sampled bottom levels that did not read although an instance node
    /// names them.
    pub(crate) unread_named: usize,
    /// Where the descriptions compared came from, and where the copied
    /// structures' headers were on the card (set by the caller).
    pub(crate) descs_note: String,
    pub(crate) where_note: String,
    /// EXP-0115: the builder's lone leaves against their builds' inputs.
    pub(crate) leaf_note: String,
    pub(crate) first_difference: Option<String>,
}

/// Header dword 0's version of a built structure.
const VERSION: u32 = 6;
/// Header dword 0's high-half mark of a structure still packed.
const PACKED: u32 = 0x100;

impl Report {
    pub(crate) fn agrees(&self) -> bool {
        let n = self.nodes;
        n > 0
            && n >= self.active
            && self.beyond == 0
            && [self.agree_blas, self.agree_mask, self.agree_id, self.agree_flags, self.agree_words, self.agree_walk]
                .iter()
                .all(|&a| a == n)
            && self.mirrored == self.sampled
            && self.agree_triangles == self.known
            && self.bad_vertices == 0
            && self.linear == self.roots_at_header
            && self.packed == 0
            && self.tlas_word0.is_some_and(|w| w & 0xffff == VERSION)
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * (1.0 + b.abs())
}

/// Keeps the first difference a sample found.
fn differs(r: &mut Report, what: String) {
    if r.first_difference.is_none() {
        r.first_difference = Some(what);
    }
}

/// Whether a field agrees; the first that does not is named.
fn field(r: &mut Report, ok: bool, slot: u32, what: &str, ours: String, theirs: String) -> bool {
    if !ok {
        differs(r, format!("slot {slot} {what}: node {ours}, description {theirs}"));
    }
    ok
}

/// The sample's comparison: the TLAS at `tlas` in `mem` against `descs`,
/// and the bottom levels in `sampled` against what their builds asked
/// (`asked`: triangles by address).
pub(crate) fn compare(mem: &impl Memory, tlas: u64, descs: &[Desc], sampled: &[u64], asked: &HashMap<u64, u64>) -> Report {
    let mut r = Report {
        descs: descs.len(),
        active: descs.iter().filter(|d| d.active()).count(),
        ..Report::default()
    };
    let t = match mirror::read_tlas(mem, tlas) {
        Ok(t) => t,
        Err(f) => {
            r.tlas_fault = Some(f);
            differs(&mut r, format!("the TLAS does not read: {f:?}"));
            return r;
        }
    };
    r.nodes = t.instances.len();
    let word0 = |at: u64| {
        let mut w = [0u32];
        mem.read(at, &mut w).then_some(w[0])
    };
    r.tlas_word0 = word0(tlas);
    let (tlas_word0, active) = (r.tlas_word0, r.active);
    if tlas_word0.is_none_or(|w| w & 0xffff != VERSION) {
        differs(&mut r, format!("the TLAS header's dword 0 is {tlas_word0:x?}, not a built structure's version {VERSION}: not built (builder?)"));
    } else if r.nodes == 0 && active > 0 {
        differs(&mut r, format!("the TLAS has no instance nodes for {active} active descriptions: not built (builder?)"));
    }
    for &b in sampled {
        match word0(b) {
            Some(w) if w & 0xffff == VERSION => {
                r.built_headers += 1;
                if (w >> 16) & PACKED != 0 {
                    r.packed += 1;
                    differs(&mut r, format!("BLAS {b:#x} is still packed (header dword 0 {w:#x}): never rehydrated (builder?)"));
                }
            }
            w => differs(&mut r, format!("BLAS {b:#x} header dword 0 is {w:x?}, not a built structure's (builder?)")),
        }
    }
    for i in &t.instances {
        // The title's builder orders its nodes and splits instances itself
        // (0.4.1, B-0140): a node is held against the description its dword
        // 28 names when it holds that one's bottom level and transform, else
        // against its slot's.
        let named = super::compare::desc_of(mem, &t, descs, i);
        r.by_dword28 += usize::from(named.is_some_and(|k| k != i.slot as usize));
        let Some(d) = descs.get(named.unwrap_or(i.slot as usize)) else {
            r.beyond += 1;
            differs(&mut r, format!("slot {} has no description", i.slot));
            continue;
        };
        let s = i.slot;
        r.agree_blas += usize::from(field(&mut r, i.blas == d.blas, s, "BLAS", format!("{:#x}", i.blas), format!("{:#x}", d.blas)));
        r.agree_mask += usize::from(field(&mut r, i.mask == d.mask, s, "mask", format!("{:#x}", i.mask), format!("{:#x}", d.mask)));
        let id = i.words[12] & 0x00ff_ffff;
        r.agree_id += usize::from(field(&mut r, id == d.id, s, "id", format!("{id:#x}"), format!("{:#x}", d.id)));
        let flags = i.flags == d.flags && i.contribution == d.contribution;
        r.agree_flags += usize::from(field(
            &mut r,
            flags,
            s,
            "flags/contribution",
            format!("{:#x}/{:#x}", i.flags, i.contribution),
            format!("{:#x}/{:#x}", d.flags, d.contribution),
        ));
        let words: [u32; 12] = std::array::from_fn(|k| i.words[k]);
        r.agree_words += usize::from(field(&mut r, words == d.transform, s, "dwords 0-11", format!("{words:x?}"), format!("{:x?}", d.transform)));
        let walk = mirror::object_to_world(&i.world_to_object);
        let ok = walk.is_some_and(|w| w.iter().zip(&d.transform).all(|(a, b)| close(*a, f32::from_bits(*b))));
        r.agree_walk += usize::from(field(&mut r, ok, s, "walk transform inverted", format!("{walk:?}"), format!("{:?}", d.transform.map(f32::from_bits))));
    }
    by_content(mem, &t, descs, &mut r);
    let named: std::collections::HashSet<u64> = t.instances.iter().map(|i| i.blas).collect();
    for &b in sampled {
        // Each root an instance names in it (usually the header's).
        let mut roots: Vec<u32> = t.instances.iter().filter(|i| i.blas == b).filter_map(|i| i.root).collect();
        roots.sort_unstable();
        roots.dedup();
        if roots.is_empty() {
            // Named by a description only: its header's root.
            roots.extend(mirror::header_root(mem, b).ok().flatten());
        }
        for root in roots {
            r.sampled += 1;
            match mirror::read_blas(mem, b, root) {
                Ok(bl) => {
                    r.mirrored += 1;
                    let n = bl.records.len() as u64;
                    r.triangles += n;
                    r.bad_vertices += bl.vertices.iter().flatten().flatten().filter(|x| !x.is_finite()).count();
                    if mirror::header_root(mem, b).ok().flatten() == Some(root) {
                        r.roots_at_header += 1;
                        let mut leaves: Vec<u32> = bl.records.iter().map(|p| p >> 3).collect();
                        leaves.dedup();
                        let mut count = [0u32];
                        if mem.read(b + mirror::COUNT_AT, &mut count) && count[0] as usize == leaves.len() {
                            r.count_is_nodes += 1;
                        }
                        match mirror::linear_records(mem, b) {
                            Ok(lin) if lin == bl.records => r.linear += 1,
                            Ok(lin) => differs(
                                &mut r,
                                format!(
                                    "BLAS {b:#x}: not the linear layout: the walk finds {} triangles in {} nodes {:#x}..{:#x}, the header's run {} triangles, dword 3 = {}",
                                    bl.records.len(),
                                    leaves.len(),
                                    leaves.first().copied().unwrap_or(0),
                                    leaves.last().copied().unwrap_or(0),
                                    lin.len(),
                                    count[0]
                                ),
                            ),
                            Err(f) => differs(&mut r, format!("BLAS {b:#x}: the linear reading fails: {f:?}")),
                        }
                        if let Some(&want) = asked.get(&b) {
                            r.known += 1;
                            r.asked += want;
                            r.found_of_known += n;
                            if want == n {
                                r.agree_triangles += 1;
                            } else {
                                differs(&mut r, format!("BLAS {b:#x}: {n} triangles found, its build asked for {want}"));
                            }
                        }
                    }
                }
                Err(f) => {
                    match f {
                        mirror::Fault::Unread(_) => {
                            r.unread += 1;
                            r.unread_named += usize::from(named.contains(&b));
                        }
                        _ => r.other_faults += 1,
                    }
                    r.first_fault.get_or_insert(f);
                    differs(&mut r, format!("BLAS {b:#x} root {root:#x}: {f:?}"));
                }
            }
        }
    }
    r
}

/// The nodes held against the descriptions by content rather than by
/// slot: whether the instances are the descriptions' in another order (the
/// builder's, or another build of the same instances), or other ones; and
/// what the node's last 16 bytes hold (a description index would say the
/// builder orders the nodes itself).
fn by_content(mem: &impl Memory, t: &mirror::Tlas, descs: &[Desc], r: &mut Report) {
    type Identity = (u32, u8, u32, u8, u64);
    let mut by_key: HashMap<([u32; 12], Identity), Vec<u32>> = HashMap::new();
    let mut identities: std::collections::HashSet<Identity> = std::collections::HashSet::new();
    for (k, d) in descs.iter().enumerate() {
        let identity = (d.id, d.mask, d.contribution, d.flags, d.blas);
        by_key.entry((d.transform, identity)).or_default().push(k as u32);
        identities.insert(identity);
    }
    for i in &t.instances {
        let words: [u32; 12] = std::array::from_fn(|k| i.words[k]);
        let identity = (i.words[12] & 0x00ff_ffff, i.mask, i.contribution, i.flags, i.blas);
        let walk = mirror::object_to_world(&i.world_to_object);
        r.self_consistent += usize::from(walk.is_some_and(|w| w.iter().zip(&words).all(|(a, b)| close(*a, f32::from_bits(*b)))));
        let Some(at) = by_key.get(&(words, identity)) else {
            r.same_but_transform += usize::from(identities.contains(&identity));
            continue;
        };
        r.by_content += 1;
        let &[j] = at.as_slice() else { continue };
        let mut tail = [0u32; 4];
        let node = t.address + u64::from(t.elements) + mirror::INSTANCE_BYTES * u64::from(i.slot);
        if mem.read(node + 112, &mut tail) {
            for k in 0..4 {
                r.tail_is_index[k] += usize::from(tail[k] == j);
                r.tail_is_slot[k] += usize::from(tail[k] == i.slot);
            }
        }
        if j != i.slot && r.moved.is_none() {
            r.moved = Some((i.slot, j, tail));
        }
    }
}

/// The line of one sample; `builder`: the structure builder's state
/// (`crate::pipeline::builder_status`), first, since nothing is built
/// without it.
pub(crate) fn line(frame: u64, tlas: u64, r: &Report, copied: u64, asked_bytes: u64, builder: &str) -> String {
    format!(
        "hwrt check: frame {frame} TLAS {tlas:#x}: {builder}; header dword 0 {:x?}, sampled bottom levels with a built header {} ({} still packed); \
         {} descriptions ({} active{}), {} instance nodes ({} beyond, {} held against the description their dword 28 names); agree: BLAS address {}, \
         mask {}, id {}, flags/contribution {}, transform dwords {}, walk transform {}; by content {} (another transform {}), \
         self-consistent {}, dwords 28-31 = description index {:?} / slot {:?}, first moved {}; {} bottom levels sampled: {} mirrored ({} unread, {} of them named by a node, {} other, \
         first {:?}), {} triangles, {} with known builds ({} agree: found {} of {} asked), roots at the header {}, of them linear {} \
         (dword 3 = leaf nodes in {}), non-finite vertex values {}; {:.1} MB copied of {:.1} MB asked (the rest not on the card{}){}; \
         TLAS fault {:?}; verdict: {}{}",
        r.tlas_word0,
        r.built_headers,
        r.packed,
        r.descs,
        r.active,
        if r.descs_note.is_empty() { String::new() } else { format!("; {}", r.descs_note) },
        r.nodes,
        r.beyond,
        r.by_dword28,
        r.agree_blas,
        r.agree_mask,
        r.agree_id,
        r.agree_flags,
        r.agree_words,
        r.agree_walk,
        r.by_content,
        r.same_but_transform,
        r.self_consistent,
        r.tail_is_index,
        r.tail_is_slot,
        match r.moved {
            Some((slot, j, tail)) => format!("slot {slot} = description {j} (dwords 28-31 {tail:x?})"),
            None => "none".into(),
        },
        r.sampled,
        r.mirrored,
        r.unread,
        r.unread_named,
        r.other_faults,
        r.first_fault,
        r.triangles,
        r.known,
        r.agree_triangles,
        r.found_of_known,
        r.asked,
        r.roots_at_header,
        r.linear,
        r.count_is_nodes,
        r.bad_vertices,
        copied as f64 / (1 << 20) as f64,
        asked_bytes as f64 / (1 << 20) as f64,
        if r.where_note.is_empty() { String::new() } else { format!("; {}", r.where_note) },
        if r.leaf_note.is_empty() { String::new() } else { format!("; {}", r.leaf_note) },
        r.tlas_fault,
        if r.agrees() { "agrees" } else { "differs" },
        r.first_difference.as_ref().map(|d| format!(" (first: {d})")).unwrap_or_default(),
    )
}

/// Bottom levels to copy: up to [`SAMPLED`] of the distinct ones the
/// descriptions name, spread over them.
fn pick(descs: &[Desc]) -> Vec<u64> {
    let mut all: Vec<u64> = descs.iter().filter(|d| d.active()).map(|d| d.blas).collect();
    all.sort_unstable();
    all.dedup();
    if all.len() <= SAMPLED {
        return all;
    }
    (0..SAMPLED).map(|k| all[k * all.len() / SAMPLED]).collect()
}

#[derive(Debug, Clone)]
struct Asked {
    triangles: u64,
    size: Option<u64>,
    /// Its geometry descriptions (EXP-0115's leaf probe).
    geometries: Vec<crate::dxr::Geometry>,
}

enum Phase {
    Idle { next: u64 },
    Chosen { frame: u64, tlas: u64, size: u64, descs: Arc<Vec<Desc>> },
    Copied(Box<Sample>),
}

struct Sample {
    frame: u64,
    due: u64,
    tlas: u64,
    /// The descriptions compared: those of the last build of the TLAS
    /// submitted before the copy was ([`copy_submitted`]), else those of the
    /// last build recorded before it, as at its call.
    descs: Arc<Vec<Desc>>,
    /// With descriptions as submitted: the same build's at its call.
    call: Option<Arc<Vec<Desc>>>,
    /// The copy's list was submitted (what it copies is fixed).
    frozen: bool,
    sampled: Vec<u64>,
    pieces: Vec<Piece>,
    asked_bytes: u64,
    /// Where each copied structure's header page was (see [`Where`]): the
    /// TLAS first, then the sampled bottom levels.
    wheres: Vec<Where>,
    /// The copy and its mapping (kept until it is read).
    buffer: Option<(ID3D12Resource, usize)>,
}

// SAFETY: the mapping is of a buffer the sample owns; it is read under the
// mutex once the copies have run.
unsafe impl Send for Sample {}

/// Where a structure's header page was when it was copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Where {
    /// In an arena: copied.
    Arena,
    /// In a title buffer's copy: not copied (the check copies arenas only).
    Buffer,
    /// In a title buffer that has no copy on the card.
    BufferNoCopy,
    /// Nowhere on the card.
    Nowhere,
}

/// The last build of the watched TLAS submitted so far: its descriptions
/// at the call and as they were at the submission (what the card reads).
struct Submitted {
    tlas: u64,
    call: Arc<Vec<Desc>>,
    now: Arc<Vec<Desc>>,
}

struct State {
    phase: Phase,
    asked: HashMap<u64, Asked>,
    samples: u64,
    /// Top-level builds seen in `frame`, and in the frame before.
    frame: u64,
    tops: u64,
    tops_before: u64,
    submitted: Option<Submitted>,
    /// The bottom levels [`wanted`] asked to copy.
    picks: Vec<u64>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(|| {
        tracing::warn!(
            every = every(),
            builder = crate::pipeline::builder_allowed(),
            "VICTORY_HWRT_CHECK=1: the mirror's model is held against the title's structures (line \"hwrt check\"; needs VICTORY_BVH_BUILDER=1)"
        );
        State {
            phase: Phase::Idle { next: 0 },
            asked: HashMap::new(),
            samples: 0,
            frame: 0,
            tops: 0,
            tops_before: 0,
            submitted: None,
            picks: Vec::new(),
        }
    });
    f(s)
}

impl State {
    /// The sample waits for builds of `tlas`: chosen, or copied by a list
    /// not submitted yet.
    fn watching(&self, tlas: u64) -> bool {
        match &self.phase {
            Phase::Chosen { tlas: t, .. } => *t == tlas,
            Phase::Copied(sample) => !sample.frozen && sample.tlas == tlas,
            Phase::Idle { .. } => false,
        }
    }
}

/// A top-level build of `tlas` in `frame`, of at most `size` bytes, with
/// the title's descriptions at the call (`None` when they could not be
/// read). Its descriptions when the sample waits for this TLAS: the caller
/// reads them again when the list is submitted ([`top_submitted`]).
pub(crate) fn top_built(frame: u64, tlas: u64, size: u64, descs: Option<Vec<Desc>>) -> Option<Arc<Vec<Desc>>> {
    with(|s| {
        if s.frame != frame {
            s.tops_before = s.tops;
            s.tops = 0;
            s.frame = frame;
        }
        let index = s.tops;
        s.tops += 1;
        let size = size.min(TLAS_MOST);
        // In turn among the frame's top levels.
        let due = matches!(s.phase, Phase::Idle { next } if frame >= next) && index == s.samples % s.tops_before.max(1);
        let descs = Arc::new(descs?);
        if due {
            s.phase = Phase::Chosen { frame, tlas, size, descs: descs.clone() };
            s.submitted = None;
        } else if let Phase::Chosen { frame: f, tlas: t, size: z, descs: d } = &mut s.phase
            && *t == tlas
        {
            (*f, *z, *d) = (frame, size, descs.clone());
        }
        s.watching(tlas).then_some(descs)
    })
}

/// A list holding a build of `tlas` was submitted: the build's
/// descriptions at its call, and as the title memory held them then.
pub(crate) fn top_submitted(tlas: u64, call: &Arc<Vec<Desc>>, now: Vec<Desc>) {
    with(|s| {
        if s.watching(tlas) {
            s.submitted = Some(Submitted { tlas, call: call.clone(), now: Arc::new(now) });
        }
    });
}

/// The list holding the sample's copy was submitted: what it copies is the
/// TLAS as the builds submitted before it left it, so their last
/// descriptions are the ones to compare.
pub(crate) fn copy_submitted() {
    with(|s| {
        let Phase::Copied(sample) = &mut s.phase else {
            return;
        };
        if sample.frozen {
            return;
        }
        sample.frozen = true;
        if let Some(sub) = s.submitted.take().filter(|sub| sub.tlas == sample.tlas) {
            sample.call = Some(sub.call);
            sample.descs = sub.now;
        }
    });
}

/// A bottom-level build of `dest` asking for `triangles`, of at most `size`
/// bytes when the builder told it.
pub(crate) fn bottom_built(dest: u64, triangles: u64, size: Option<u64>, geometries: Vec<crate::dxr::Geometry>) {
    with(|s| {
        if s.asked.len() >= ASKED_MOST && !s.asked.contains_key(&dest) {
            s.asked.clear();
        }
        s.asked.insert(dest, Asked { triangles, size, geometries });
    });
}

/// At a list's first use of title memory by address in `frame`: the title
/// ranges to copy now, if a sample waits for them: the TLAS, then the
/// bottom levels its descriptions name (as last submitted, if a build of it
/// was).
pub(crate) fn wanted(frame: u64) -> Option<Vec<(u64, u64)>> {
    with(|s| {
        let Phase::Chosen { frame: chosen, tlas, size, descs } = &s.phase else {
            return None;
        };
        if frame <= *chosen {
            return None;
        }
        let descs = match &s.submitted {
            Some(sub) if sub.tlas == *tlas => &sub.now,
            _ => descs,
        };
        let picks = pick(descs);
        let mut ranges = vec![(*tlas, *size)];
        for &b in &picks {
            let len = s.asked.get(&b).and_then(|a| a.size).unwrap_or(BLAS_MOST).min(BLAS_MOST);
            ranges.push((b, len));
        }
        s.picks = picks;
        Some(ranges)
    })
}

/// The copies of what [`wanted`] asked were recorded (`buffer`: none when
/// nothing was on the card or no memory was had); `wheres`: where each
/// range's first page was.
pub(crate) fn copied(frame: u64, buffer: Option<(ID3D12Resource, *mut u8)>, pieces: Vec<Piece>, asked_bytes: u64, wheres: Vec<Where>) {
    with(|s| {
        if !matches!(s.phase, Phase::Chosen { .. }) {
            return;
        }
        let Phase::Chosen { tlas, descs, .. } = std::mem::replace(&mut s.phase, Phase::Idle { next: frame + every() }) else {
            return;
        };
        let sampled = std::mem::take(&mut s.picks);
        s.phase = Phase::Copied(Box::new(Sample {
            frame,
            due: frame + WAIT,
            tlas,
            descs,
            call: None,
            frozen: false,
            sampled,
            pieces,
            asked_bytes,
            wheres,
            buffer: buffer.map(|(b, data)| (b, data as usize)),
        }));
    });
}

/// Where the descriptions came from, and how many of them the title
/// changed after its call.
fn descs_note(sample: &Sample) -> String {
    match &sample.call {
        Some(call) => {
            let same = call.iter().zip(sample.descs.iter()).filter(|(a, b)| a == b).count();
            format!(
                "descriptions as submitted; the same build's at its call: {same} of {} the same{}",
                call.len(),
                if call.len() == sample.descs.len() { String::new() } else { format!(" ({} now)", sample.descs.len()) }
            )
        }
        None if sample.frozen => "descriptions as at the call (no build of it submitted before the copy)".into(),
        None => "descriptions as at the call (the copy's list not submitted yet)".into(),
    }
}

/// Where the copied structures' headers were.
fn where_note(wheres: &[Where]) -> String {
    let Some((tlas, blases)) = wheres.split_first() else {
        return String::new();
    };
    let n = |w: Where| blases.iter().filter(|&&b| b == w).count();
    format!(
        "headers: TLAS {tlas:?}, bottom levels {} in arenas, {} in title buffers' copies (not copied), {} in title buffers with no copy, {} nowhere",
        n(Where::Arena),
        n(Where::Buffer),
        n(Where::BufferNoCopy),
        n(Where::Nowhere)
    )
}

/// Once a frame: a copy that has run is read and its line written.
pub(crate) fn look(frame: u64) {
    let due = with(|s| matches!(&s.phase, Phase::Copied(sample) if frame >= sample.due));
    if !due {
        return;
    }
    let builder = crate::pipeline::builder_status();
    let line = with(|s| {
        let Phase::Copied(sample) = &mut s.phase else {
            return None;
        };
        if frame < sample.due {
            return None;
        }
        let total: u64 = sample.pieces.iter().map(|p| p.len).sum();
        let bytes: &[u8] = match &sample.buffer {
            // SAFETY: the mapping of the copy's buffer, `total` bytes long,
            // written by a list that ran frames ago.
            Some((_, data)) => unsafe { std::slice::from_raw_parts(*data as *const u8, total as usize) },
            None => &[],
        };
        let asked: HashMap<u64, u64> = s.asked.iter().map(|(&k, a)| (k, a.triangles)).collect();
        let mut pieces = sample.pieces.clone();
        let mem = Copied::new(&mut pieces, bytes);
        let mut report = compare(&mem, sample.tlas, &sample.descs, &sample.sampled, &asked);
        report.descs_note = descs_note(sample);
        report.where_note = where_note(&sample.wheres);
        report.leaf_note = super::leaves::probe(&mem, &sample.sampled.iter().filter_map(|b| s.asked.get(b).map(|a| (*b, a.geometries.clone()))).collect::<Vec<_>>());
        let text = line(sample.frame, sample.tlas, &report, total, sample.asked_bytes, &builder);
        // VICTORY_HWRT_COMPARE: rays at this copy's instances, walked as the
        // title walks, for the host's pass at the next build of this TLAS.
        let rays = match mirror::read_tlas(&mem, sample.tlas) {
            Ok(t) if super::compare::rays() > 0 => super::compare::make_rays(&mem, &t, &sample.descs, super::compare::rays(), sample.frame),
            _ => Vec::new(),
        };
        let tlas = sample.tlas;
        s.samples += 1;
        s.phase = Phase::Idle { next: frame + every() };
        s.submitted = None;
        Some((text, tlas, rays))
    });
    if let Some((text, tlas, rays)) = line {
        tracing::warn!(target: "hwrt", "{text}");
        if !rays.is_empty() {
            super::host::queue_compare(tlas, rays);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror::tests::{BLAS_A, BLAS_B, ELEMENTS, Image, TLAS, scene};
    use super::*;

    /// The descriptions the title would have passed for the test scene:
    /// what its instance nodes hold.
    fn descs_of(m: &Image) -> Vec<Desc> {
        let mut out = Vec::new();
        for slot in 0..5u64 {
            let mut w = [0u32; 16];
            assert!(m.read(TLAS + u64::from(ELEMENTS) + 128 * slot, &mut w));
            let mut b = Vec::new();
            for k in 0..12 {
                b.extend(w[k].to_le_bytes());
            }
            b.extend(w[12].to_le_bytes());
            b.extend(w[13].to_le_bytes());
            b.extend((u64::from(w[15]) << 8).to_le_bytes());
            out.push(Desc::parse(&b).unwrap());
        }
        out
    }

    #[test]
    fn a_description_is_read_field_by_field() {
        let mut b = vec![0u8; DESC_BYTES];
        b[0..4].copy_from_slice(&1.5f32.to_bits().to_le_bytes());
        b[48..52].copy_from_slice(&(0x0012_3456u32 | 0x40 << 24).to_le_bytes());
        b[52..56].copy_from_slice(&(0x0000_0007u32 | 0x08 << 24).to_le_bytes());
        b[56..64].copy_from_slice(&0x5_f000_1200u64.to_le_bytes());
        let d = Desc::parse(&b).unwrap();
        assert_eq!((d.id, d.mask, d.contribution, d.flags, d.blas), (0x12_3456, 0x40, 7, 8, 0x5_f000_1200));
        assert_eq!(d.transform[0], 1.5f32.to_bits());
        assert_eq!(Desc::parse(&b[..60]), None);
    }

    #[test]
    fn copied_pieces_read_as_title_memory() {
        let bytes: Vec<u8> = (0..64u8).collect();
        let mut pieces = vec![Piece { at: 0x2000, len: 32, offset: 32 }, Piece { at: 0x1000, len: 32, offset: 0 }];
        let mem = Copied::new(&mut pieces, &bytes);
        let mut w = [0u32; 2];
        assert!(mem.read(0x1004, &mut w));
        assert_eq!(w, [u32::from_le_bytes([4, 5, 6, 7]), u32::from_le_bytes([8, 9, 10, 11])]);
        assert!(mem.read(0x2000, &mut w[..1]));
        assert_eq!(w[0], u32::from_le_bytes([32, 33, 34, 35]));
        // Past a piece, between pieces, before them.
        assert!(!mem.read(0x101c, &mut w));
        assert!(!mem.read(0x1800, &mut w[..1]));
        assert!(!mem.read(0x0ffc, &mut w[..1]));
    }

    #[test]
    fn the_scene_agrees_with_its_own_descriptions() {
        let m = scene();
        let descs = descs_of(&m);
        let asked = HashMap::from([(BLAS_A, 3u64), (BLAS_B, 1u64)]);
        let r = compare(&m, TLAS, &descs, &pick(&descs), &asked);
        assert!(r.agrees(), "{r:?}");
        assert_eq!((r.descs, r.active, r.nodes), (5, 5, 5));
        // A under its header's root and its subtree, and B.
        assert_eq!((r.sampled, r.mirrored, r.known, r.agree_triangles, r.roots_at_header), (3, 3, 2, 2, 2));
        assert_eq!(r.triangles, 3 + 1 + 1);
        let text = line(77, TLAS, &r, 1 << 20, 2 << 20, "builder running (52 programs, 0 refused, 0 not made yet)");
        assert!(text.ends_with("verdict: agrees"), "{text}");
    }

    #[test]
    fn a_difference_is_named() {
        let m = scene();
        let mut descs = descs_of(&m);
        descs[1].mask = 0x80;
        let r = compare(&m, TLAS, &descs, &[], &HashMap::new());
        assert!(!r.agrees());
        assert_eq!((r.agree_mask, r.agree_blas), (4, 5));
        assert_eq!(r.first_difference.as_deref(), Some("slot 1 mask: node 0x40, description 0x80"));
        // A build that asked for other triangles.
        let descs = descs_of(&m);
        let r = compare(&m, TLAS, &descs, &[BLAS_B], &HashMap::from([(BLAS_B, 2u64)]));
        assert!(!r.agrees());
        assert_eq!(r.first_difference.as_deref(), Some("BLAS 0x20000: 1 triangles found, its build asked for 2"));
        // Fewer descriptions than nodes.
        let r = compare(&m, TLAS, &descs[..3], &[], &HashMap::new());
        assert_eq!(r.beyond, 2);
        assert!(!r.agrees());
    }

    /// What the builder left unbuilt (it runs all or none: one program
    /// refused stops all of its stages) is named first, not lost among the
    /// counts.
    #[test]
    fn unbuilt_and_still_packed_structures_are_named() {
        // A TLAS never built: no version in its header.
        let mut m = scene();
        let descs = descs_of(&m);
        m.put(TLAS, &[0u32]);
        let r = compare(&m, TLAS, &descs, &[], &HashMap::new());
        assert!(!r.agrees());
        assert!(r.first_difference.as_deref().unwrap().starts_with("the TLAS header's dword 0 is Some(0)"), "{r:?}");
        // A static never rehydrated: the packed mark.
        let mut m = scene();
        m.put(BLAS_B, &[6 | 0x8100 << 16]);
        let r = compare(&m, TLAS, &descs, &[BLAS_B], &HashMap::new());
        assert_eq!((r.built_headers, r.packed), (1, 1));
        assert!(!r.agrees());
        assert!(r.first_difference.as_deref().unwrap().contains("is still packed"), "{r:?}");
        // The line leads with the builder's state.
        let text = line(9, TLAS, &r, 0, 0, "builder NOT running (53 programs, 1 refused: e63d22c4def9ba6a, 0 not made yet)");
        assert!(text.starts_with("hwrt check: frame 9 TLAS 0x40000: builder NOT running (53 programs, 1 refused: e63d22c4def9ba6a"), "{text}");
    }

    /// Descriptions in another order than the nodes: no longer in place,
    /// all still found by content; a moved transform is the same instance
    /// with another transform.
    #[test]
    fn nodes_are_found_by_content_in_any_order() {
        let m = scene();
        let mut descs = descs_of(&m);
        let r = compare(&m, TLAS, &descs, &[], &HashMap::new());
        assert_eq!((r.by_content, r.self_consistent, r.moved), (5, 5, None));
        descs.reverse();
        let r = compare(&m, TLAS, &descs, &[], &HashMap::new());
        assert!(!r.agrees());
        assert_eq!(r.by_content, 5);
        assert!(r.agree_words < 5, "{r:?}");
        let (slot, j, _) = r.moved.unwrap();
        assert_eq!(j, 4 - slot);
        descs[0].transform[3] ^= 1;
        let r = compare(&m, TLAS, &descs, &[], &HashMap::new());
        assert_eq!((r.by_content, r.same_but_transform), (4, 1));
        let text = line(5, TLAS, &r, 0, 0, "builder running");
        assert!(text.contains("by content 4 (another transform 1), self-consistent 5"), "{text}");
    }

    /// The sample compares the descriptions of the last build submitted
    /// before its copy's list, and keeps that build's at its call; a build
    /// submitted after does not count.
    #[test]
    fn the_sample_takes_the_descriptions_submitted_before_its_copy() {
        let desc = |id: u32| Desc { transform: [0; 12], id, mask: 0xff, contribution: 0, flags: 0, blas: 0x1000 * u64::from(id + 1) };
        let (at_call, at_submit, later) = (vec![desc(1)], vec![desc(2)], vec![desc(3)]);
        let tlas = 0x7_0000_0000;
        let call = top_built(1000, tlas, 4096, Some(at_call.clone())).expect("chosen: watched");
        top_submitted(tlas, &call, at_submit.clone());
        let ranges = wanted(1001).unwrap();
        // The bottom levels of the submitted descriptions are the ones copied.
        assert_eq!(ranges.iter().map(|r| r.0).collect::<Vec<_>>(), vec![tlas, 0x3000]);
        copied(1001, None, Vec::new(), 0, vec![Where::Nowhere, Where::Arena]);
        // Recorded after the copy, submitted after it.
        let after = top_built(1001, tlas, 4096, Some(later.clone())).expect("copy not submitted: watched");
        copy_submitted();
        top_submitted(tlas, &after, later);
        with(|s| {
            let Phase::Copied(sample) = &s.phase else { panic!("not copied") };
            assert!(sample.frozen);
            assert_eq!(*sample.descs, at_submit);
            assert_eq!(sample.call.as_deref(), Some(&at_call));
            assert_eq!(sample.sampled, vec![0x3000]);
            let note = descs_note(sample);
            assert_eq!(note, "descriptions as submitted; the same build's at its call: 0 of 1 the same");
            assert_eq!(
                where_note(&sample.wheres),
                "headers: TLAS Nowhere, bottom levels 1 in arenas, 0 in title buffers' copies (not copied), 0 in title buffers with no copy, 0 nowhere"
            );
            s.phase = Phase::Idle { next: 0 };
        });
    }

    #[test]
    fn many_bottom_levels_are_sampled_across_their_range() {
        let descs: Vec<Desc> = (0..100u64)
            .map(|k| Desc { transform: [0; 12], id: 0, mask: 0xff, contribution: 0, flags: 0, blas: 0x1000 * (k + 1) })
            .collect();
        let p = pick(&descs);
        assert_eq!(p.len(), SAMPLED);
        assert_eq!((p[0], *p.last().unwrap()), (0x1000, 0x1000 * 96));
    }
}
