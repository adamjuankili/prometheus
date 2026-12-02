//! RT-1 of native ray tracing: the host mirror of the title's own
//! ray-tracing structures, as a CPU reference. The card's decode pass is to
//! produce the same records and vertices, and the tests below are its
//! specification; nothing in a run uses this module yet.
//!
//! What a mirror is: for one top-level structure of the title (a TLAS), host
//! instance descriptions and bottom levels (BLASes) such that every
//! candidate an inline ray query reports names exactly the node the title's
//! own walk would have reached, so the title's own code can visit it:
//!
//! - an instance's `InstanceID` is its slot in the title's instance array:
//!   the instance node is [`instance_pointer`]`(elements, id)`;
//! - its `InstanceContributionToHitGroupIndex` is the first record of its
//!   bottom level in the mirror's record table, and host primitive `n` of a
//!   bottom level is record `first + n`: a triangle pointer of the title's
//!   (node and triangle 0-3), ascending;
//! - the three vertices of host primitive `n` are those the node test
//!   weighs ([`bvh::triangle_vertices`]: the vertex neither barycentric
//!   weighs, then I's, then J's), so the host's barycentrics are the
//!   instruction's I and J, and the host's default front face (clockwise
//!   seen from the ray's origin, left-handed, in object space) is the
//!   instruction's positive denominator. Nothing has to be remapped;
//! - its transform is the inverse of the world-to-object transform the
//!   title's walk applies; its mask is the title's; its only flag is
//!   `FORCE_NON_OPAQUE` (the title's culling and winding flags are applied
//!   by the title's own code).
//!
//! The layout, from the title's walks (the 64-bit form in trace program
//! f607780aa8e502d0) and `victory_shader::bvh`. Byte offsets from the
//! structure's address `S`; a node pointer's low three bits are its kind,
//! the node is at `S + (pointer >> 3) * 64`:
//!
//! - header: dword 12 the root (the walk starts there when it is above 0),
//!   dword 13 the byte offset of the elements (a TLAS's 128-byte instance
//!   nodes, slot by slot);
//! - box nodes (kinds 4 and 5): four children, `0xffff_ffff` none; the
//!   walk keeps a child's low 29 bits;
//! - triangle nodes (kinds 0-3): the title keeps one or two triangles in a
//!   node; a kind-0 pointer's node holds triangle 1 too when bit 7 of its
//!   dword 12 is set (the walk then tests `pointer | 1` next);
//! - instance nodes (kind 6, 128 bytes): dword 12 the mask in bits 24-31;
//!   dword 13 the title's flags (bits 24-31) and contribution (low 24);
//!   dword 14 the bottom level's root (low 30 bits, `0x3fff_ffff` none), bit
//!   31 set for a translation only, bit 30 for a static structure; dword 15
//!   the bottom level's address in 256-byte units; bytes 64-111 the
//!   world-to-object transform as the walk applies it: the translation,
//!   then three rows (`object = row . world + translation`).
//!
//! An instance names a bottom level **and a root in it** (its own subtree):
//! bottom levels are mirrored per (address, root).

// The card side (RT-1b) is the first user outside the tests.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{HashMap, HashSet};

use victory_shader::bvh;

/// Title memory by address, as the mirror reads it.
pub(crate) trait Memory {
    /// `words.len()` dwords from byte `at`; false when any is not there.
    fn read(&self, at: u64, words: &mut [u32]) -> bool;
}

/// Header dword 12: the root.
pub(crate) const ROOT_AT: u64 = 48;
/// Header dword 13: the elements' byte offset.
pub(crate) const ELEMENTS_AT: u64 = 52;
pub(crate) const NODE_BYTES: u64 = 64;
pub(crate) const INSTANCE_BYTES: u64 = 128;
/// The bits of a child pointer the walk keeps.
const CHILD: u32 = 0x1fff_ffff;
/// Triangle node dword 12: the node holds triangle 1 too.
const PAIR: u32 = 1 << 7;
/// Instance dword 14: no bottom level.
const NO_ROOT: u32 = 0x3fff_ffff;
const TRANSLATION_ONLY: u32 = 1 << 31;
const FIXED: u32 = 1 << 30;
/// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE`.
pub(crate) const FORCE_NON_OPAQUE: u32 = 0x8;
/// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE`.
pub(crate) const FORCE_OPAQUE: u32 = 0x4;
/// Nodes one structure may have here.
const MOST_NODES: usize = 1 << 22;
/// `InstanceContributionToHitGroupIndex` and `InstanceID` are 24 bits.
pub(crate) const MOST_RECORDS: usize = 1 << 24;

/// The byte address of the node `pointer` names in the structure at
/// `structure`.
pub(crate) fn node_address(structure: u64, pointer: u32) -> u64 {
    structure.wrapping_add(u64::from(pointer >> 3) * NODE_BYTES)
}

/// Why a structure cannot be mirrored (the title's walk then runs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fault {
    /// Memory that is not there.
    Unread(u64),
    /// A node of a kind this level does not hold: an instance or a
    /// procedural node in a bottom level, a triangle in a top level.
    Kind { at: u64, kind: u32 },
    /// A node reached twice.
    Cycle(u64),
    /// More nodes or records than the host takes.
    TooBig(u64),
    /// An instance node off the grid of the elements.
    Slot(u64),
    /// An instance whose transform has no inverse.
    Singular(u32),
}

fn read<const N: usize>(mem: &impl Memory, at: u64) -> Result<[u32; N], Fault> {
    let mut words = [0u32; N];
    if mem.read(at, &mut words) { Ok(words) } else { Err(Fault::Unread(at)) }
}

/// The root a structure's header names, `None` when the walk would not
/// start (0, or negative).
pub(crate) fn header_root(mem: &impl Memory, structure: u64) -> Result<Option<u32>, Fault> {
    let [root] = read::<1>(mem, structure + ROOT_AT)?;
    Ok(((root as i32) > 0).then_some(root))
}

/// Every leaf under `root`, depth first; box nodes are followed. `leaf`
/// gets the pointer and the node's first 32 dwords.
fn leaves(
    mem: &impl Memory,
    structure: u64,
    root: u32,
    mut leaf: impl FnMut(u32, &[u32; 32]) -> Result<(), Fault>,
) -> Result<(), Fault> {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(pointer) = stack.pop() {
        let at = node_address(structure, pointer);
        if !seen.insert(pointer >> 3) {
            return Err(Fault::Cycle(at));
        }
        if seen.len() > MOST_NODES {
            return Err(Fault::TooBig(structure));
        }
        match pointer & 7 {
            // Box nodes: only their children matter here.
            4 | 5 => {
                let words = read::<4>(mem, at)?;
                stack.extend(words.iter().rev().filter(|&&c| c != bvh::NONE).map(|&c| c & CHILD));
            }
            6 => leaf(pointer, &read::<32>(mem, at)?)?,
            _ => {
                let mut words = [0u32; 32];
                words[..16].copy_from_slice(&read::<16>(mem, at)?);
                leaf(pointer, &words)?;
            }
        }
    }
    Ok(())
}

/// A node's first 28 dwords, as the node test takes them.
fn test_words(words: &[u32; 32]) -> [u32; 28] {
    std::array::from_fn(|k| words[k])
}

/// One bottom level of the mirror: the title's triangles under one root.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Blas {
    pub(crate) address: u64,
    pub(crate) root: u32,
    /// Triangle pointers, ascending: host primitive `n` is `records[n]`.
    pub(crate) records: Vec<u32>,
    /// Host primitive `n`'s vertices, in the order the node test weighs
    /// them.
    pub(crate) vertices: Vec<[[f32; 3]; 3]>,
}

/// The bottom level at `address` under `root`.
pub(crate) fn read_blas(mem: &impl Memory, address: u64, root: u32) -> Result<Blas, Fault> {
    let mut nodes: HashMap<u32, [u32; 28]> = HashMap::new();
    let mut records = Vec::new();
    leaves(mem, address, root, |pointer, words| {
        let kind = pointer & 7;
        if kind > 3 {
            return Err(Fault::Kind {
                at: node_address(address, pointer),
                kind,
            });
        }
        records.push(pointer);
        if kind == 0 && words[12] & PAIR != 0 {
            records.push(pointer | 1);
        }
        nodes.insert(pointer >> 3, test_words(words));
        Ok(())
    })?;
    records.sort_unstable();
    records.dedup();
    if records.len() > MOST_RECORDS {
        return Err(Fault::TooBig(address));
    }
    let vertices = records
        .iter()
        .map(|&p| bvh::triangle_vertices(&nodes[&(p >> 3)], p & 3))
        .collect();
    Ok(Blas {
        address,
        root,
        records,
        vertices,
    })
}

/// Header dword 3: the number of the structure's leaf nodes (an
/// assumption the check line tests: [`linear_records`]).
pub(crate) const COUNT_AT: u64 = 12;

/// The host primitive a triangle pointer has in the **linear** layout of a
/// bottom level: two per 64-byte node from the structure's start, triangle
/// 0 and 1 of the node. `None` for triangles 2 and 3, which the title does
/// not keep.
pub(crate) fn linear_primitive(pointer: u32) -> Option<u32> {
    (pointer & 7 < 2).then_some((pointer >> 3) * 2 + (pointer & 1))
}

/// The triangle pointer of host primitive `p` in the linear layout: what
/// the injected code hands the title's walk (no table: InstanceContribution
/// is not needed).
pub(crate) fn linear_pointer(p: u32) -> u32 {
    leaf_pointer(0, p)
}

/// v3 (`VICTORY_HWRT_LEAVES`, design 5a): the triangle pointer of host
/// primitive `p` when the host BLAS starts at node `first` (the header's
/// dword 13 / 64: the leaves' first); `first` 0 is [`linear_pointer`].
pub(crate) fn leaf_pointer(first: u32, p: u32) -> u32 {
    (first + (p >> 1)) << 3 | (p & 1)
}

/// The triangles of a bottom level read **linearly**, as the card's decode
/// pass reads them: the leaf nodes are taken to be the header's dword-3
/// count of 64-byte nodes from its elements' offset (dword 13), each with
/// triangle 0 and, when dword 12 has the pair bit, triangle 1. Ascending
/// pointers. Whether this equals the walk from the header's root
/// ([`read_blas`]) is what the check line tells.
pub(crate) fn linear_records(mem: &impl Memory, address: u64) -> Result<Vec<u32>, Fault> {
    let [count] = read::<1>(mem, address + COUNT_AT)?;
    let [elements] = read::<1>(mem, address + ELEMENTS_AT)?;
    if !u64::from(elements).is_multiple_of(NODE_BYTES) || count as usize > MOST_NODES {
        return Err(Fault::TooBig(address));
    }
    let first = elements / NODE_BYTES as u32;
    let mut records = Vec::with_capacity(count as usize * 2);
    for n in first..first.saturating_add(count) {
        let [d12] = read::<1>(mem, node_address(address, n << 3) + 48)?;
        records.push(n << 3);
        if d12 & PAIR != 0 {
            records.push(n << 3 | 1);
        }
    }
    Ok(records)
}

/// Where the decode pass puts the slots that hold no triangle: zero-area
/// triangles at the structure's bounds corner (header dwords 4-6), the
/// origin when that is not a finite point or cannot be read.
pub(crate) fn empty_point(mem: &impl Memory, address: u64) -> [f32; 3] {
    match read::<3>(mem, address + 16).map(|w| w.map(f32::from_bits)) {
        Ok(c) if c.iter().all(|x| x.is_finite()) => c,
        _ => [0.0; 3],
    }
}

/// The vertices of host primitives `0..slots` of a bottom level in the
/// linear layout: a leaf's triangles in their slots ([`linear_primitive`]),
/// `None` for every other slot (on the card: a zero-area triangle at
/// [`empty_point`], which no ray hits). What the decode pass writes.
pub(crate) fn linear_vertices(mem: &impl Memory, address: u64, slots: u32) -> Result<Vec<Option<[[f32; 3]; 3]>>, Fault> {
    let mut out = vec![None; slots as usize];
    for p in linear_records(mem, address)? {
        let Some(slot) = linear_primitive(p).filter(|&s| s < slots) else {
            continue;
        };
        let mut words = [0u32; 28];
        if !mem.read(node_address(address, p), &mut words[..16]) {
            return Err(Fault::Unread(node_address(address, p)));
        }
        out[slot as usize] = Some(bvh::triangle_vertices(&words, p & 3));
    }
    Ok(out)
}

/// One instance node of a top level, as the title's walk reads it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Instance {
    pub(crate) slot: u32,
    pub(crate) pointer: u32,
    pub(crate) mask: u8,
    /// The title's own flags and contribution (dword 13), for its code.
    pub(crate) flags: u8,
    pub(crate) contribution: u32,
    pub(crate) root: Option<u32>,
    pub(crate) blas: u64,
    pub(crate) translation_only: bool,
    pub(crate) fixed: bool,
    /// `object = rows . world + translation` (identity rows for a
    /// translation only): rows with the translation as their fourth column.
    pub(crate) world_to_object: [[f32; 4]; 3],
    /// Dwords 0-12 as they are (the walk reads neither 0-11 nor the low 24
    /// bits of 12): for `crate::hwrt::check`.
    pub(crate) words: [u32; 13],
}

/// A top level: its elements' offset and its instances by slot.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tlas {
    pub(crate) address: u64,
    pub(crate) elements: u32,
    pub(crate) instances: Vec<Instance>,
}

/// The top level at `address`.
pub(crate) fn read_tlas(mem: &impl Memory, address: u64) -> Result<Tlas, Fault> {
    let [elements] = read::<1>(mem, address + ELEMENTS_AT)?;
    if !u64::from(elements).is_multiple_of(NODE_BYTES) {
        return Err(Fault::Slot(address));
    }
    let mut instances = Vec::new();
    if let Some(root) = header_root(mem, address)? {
        leaves(mem, address, root, |pointer, w| {
            let at = node_address(address, pointer);
            if pointer & 7 != 6 {
                return Err(Fault::Kind { at, kind: pointer & 7 });
            }
            let offset = at - address;
            if offset < u64::from(elements) || !(offset - u64::from(elements)).is_multiple_of(INSTANCE_BYTES) {
                return Err(Fault::Slot(at));
            }
            let f = |k: usize| f32::from_bits(w[k]);
            let translation_only = w[14] & TRANSLATION_ONLY != 0;
            let world_to_object = std::array::from_fn(|r| {
                let row = if translation_only {
                    std::array::from_fn(|c| if c == r { 1.0 } else { 0.0 })
                } else {
                    [f(19 + 3 * r), f(20 + 3 * r), f(21 + 3 * r)]
                };
                [row[0], row[1], row[2], f(16 + r)]
            });
            instances.push(Instance {
                slot: ((offset - u64::from(elements)) / INSTANCE_BYTES) as u32,
                pointer,
                mask: (w[12] >> 24) as u8,
                flags: (w[13] >> 24) as u8,
                contribution: w[13] & 0x00ff_ffff,
                root: (w[14] & NO_ROOT != NO_ROOT).then_some(w[14] & NO_ROOT),
                blas: u64::from(w[15]) << 8,
                translation_only,
                fixed: w[14] & FIXED != 0,
                world_to_object,
                words: std::array::from_fn(|k| w[k]),
            });
            Ok(())
        })?;
    }
    instances.sort_by_key(|i| i.slot);
    Ok(Tlas {
        address,
        elements,
        instances,
    })
}

/// A hit of the title's walk within one instance: its distance, triangle
/// pointer, I and J, and whether the face is the front one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InstanceHit {
    pub(crate) t: f32,
    pub(crate) triangle: u32,
    pub(crate) i: f32,
    pub(crate) j: f32,
    pub(crate) front: bool,
}

impl Instance {
    /// The ray in the instance's object space, as the title's walk turns
    /// it: a product, then two fused multiply-adds, then the translation
    /// (the translation alone for a translation-only instance).
    pub(crate) fn object_ray(&self, origin: [f32; 3], direction: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        if self.translation_only {
            return (std::array::from_fn(|r| origin[r] + self.world_to_object[r][3]), direction);
        }
        let turn = |v: [f32; 3], r: usize| {
            let m = self.world_to_object[r];
            m[2].mul_add(v[2], m[1].mul_add(v[1], m[0] * v[0]))
        };
        (
            std::array::from_fn(|r| turn(origin, r) + self.world_to_object[r][3]),
            std::array::from_fn(|r| turn(direction, r)),
        )
    }
}

/// `D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE`.
pub(crate) const CULL_DISABLE: u32 = 0x1;
/// `D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE`.
pub(crate) const FRONT_COUNTERCLOCKWISE: u32 = 0x2;

/// The title's cull mode of an instance, from its flags (instance dword 13
/// bits 24-31, the D3D12 instance flags), as its walks apply it under a
/// ray that culls back faces: 0 culls nothing (`TRIANGLE_CULL_DISABLE`), -1
/// the faces with a positive denominator (`FRONT_COUNTERCLOCKWISE`: the
/// front is the other side), +1 those with a negative one. A hit is
/// rejected when `sign(denominator) * mode < 0` (read in the 64-bit walks,
/// design 5a).
pub(crate) fn cull_mode(flags: u8) -> i32 {
    let flags = u32::from(flags);
    if flags & CULL_DISABLE != 0 {
        0
    } else if flags & FRONT_COUNTERCLOCKWISE != 0 {
        -1
    } else {
        1
    }
}

/// A host instance's flags and contribution for the title's flags. Without
/// `cull`: `FORCE_NON_OPAQUE` and 0. With it (`VICTORY_HWRT_CULL`): the
/// title's two cull bits as well, so the hardware culls as the title under
/// `RAY_FLAG_CULL_BACK_FACING_TRIANGLES`, and contribution bit 0 set when
/// the facing the hardware reports is swapped (`FRONT_COUNTERCLOCKWISE`):
/// the title's facing is `FrontFace() ^ (contribution & 1)` either way.
/// With `opaque` (`VICTORY_HWRT_GEOMETRY`, a bottom level the title marked
/// all opaque): `FORCE_OPAQUE` in place of `FORCE_NON_OPAQUE` (rays that
/// must see every candidate carry `RAY_FLAG_FORCE_NON_OPAQUE`).
pub(crate) fn host_flags(title: u8, cull: bool, opaque: bool) -> (u32, u32) {
    let kind = if opaque { FORCE_OPAQUE } else { FORCE_NON_OPAQUE };
    if !cull {
        return (kind, 0);
    }
    let bits = u32::from(title) & (CULL_DISABLE | FRONT_COUNTERCLOCKWISE);
    (kind | bits, u32::from(bits & FRONT_COUNTERCLOCKWISE != 0))
}

/// The title's walk of one instance's bottom level from its root, closest
/// hit closer than `extent`: boxes and triangles by the node test, a pair's
/// second triangle after its first, the distance narrowed on every accepted
/// hit (`t >= 0`, below the extent, and not culled by `cull`, a
/// [`cull_mode`]; 0 culls nothing). `Ok(None)`: a miss.
pub(crate) fn walk_instance(
    mem: &impl Memory,
    i: &Instance,
    origin: [f32; 3],
    direction: [f32; 3],
    mut extent: f32,
    cull: i32,
) -> Result<Option<InstanceHit>, Fault> {
    let Some(root) = i.root else { return Ok(None) };
    let (o, d) = i.object_ray(origin, direction);
    let mut best = None;
    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(q) = stack.pop() {
        steps += 1;
        if steps > MOST_NODES {
            return Err(Fault::TooBig(i.blas));
        }
        let at = node_address(i.blas, q);
        let mut v = [0u32; 28];
        let len = if q & 7 == 5 { 28 } else { 16 };
        if !mem.read(at, &mut v[..len]) {
            return Err(Fault::Unread(at));
        }
        let ray = bvh::Ray::new(o, d, extent);
        match q & 7 {
            4 | 5 => stack.extend(bvh::intersect(&v, q & 7, &ray, true).iter().rev().filter(|&&c| c != bvh::NONE).map(|&c| c & CHILD)),
            6 | 7 => return Err(Fault::Kind { at, kind: q & 7 }),
            k => {
                let pair = k == 0 && v[12] & PAIR != 0;
                for r in [Some(q), pair.then_some(q | 1)].into_iter().flatten() {
                    let [num, den, ni, nj] = bvh::intersect(&v, r & 7, &bvh::Ray::new(o, d, extent), true).map(f32::from_bits);
                    let t = num / den;
                    let culled = (if den > 0.0 { 1 } else { -1 }) * cull < 0;
                    if num != f32::INFINITY && t >= 0.0 && t < extent && !culled {
                        extent = t;
                        best = Some(InstanceHit { t, triangle: r, i: ni / den, j: nj / den, front: den > 0.0 });
                    }
                }
            }
        }
    }
    Ok(best)
}

/// The instance node the title's walk reaches for slot `slot` of a top
/// level whose elements start at byte `elements` (a multiple of 64).
pub(crate) fn instance_pointer(elements: u32, slot: u32) -> u32 {
    ((elements / NODE_BYTES as u32 + 2 * slot) << 3) | 6
}

/// What the node test answers for a host candidate at distance `t` with
/// barycentrics `(u, v)`: the numerators over a denominator of 1 for a
/// front face, -1 for a back face. `t_num * rcp(t_den)` is `t` exactly.
pub(crate) fn answer(t: f32, u: f32, v: f32, front: bool) -> [u32; 4] {
    let s: f32 = if front { 1.0 } else { -1.0 };
    [(t * s).to_bits(), s.to_bits(), (u * s).to_bits(), (v * s).to_bits()]
}

/// The inverse of a world-to-object transform, as a row-major 3x4
/// object-to-world (`D3D12_RAYTRACING_INSTANCE_DESC::Transform`).
pub(crate) fn object_to_world(m: &[[f32; 4]; 3]) -> Option<[f32; 12]> {
    let r: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(m[i][j])));
    let t: [f64; 3] = std::array::from_fn(|i| f64::from(m[i][3]));
    let cof = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        r[a][c] * r[b][d] - r[a][d] * r[b][c]
    };
    let det = r[0][0] * cof(0, 0) + r[0][1] * cof(0, 1) + r[0][2] * cof(0, 2);
    if !det.is_finite() || det.abs() < 1e-30 {
        return None;
    }
    // The inverse is the transposed cofactors over the determinant.
    let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
    let mut out = [0f32; 12];
    for i in 0..3 {
        let shift = -(inv[i][0] * t[0] + inv[i][1] * t[1] + inv[i][2] * t[2]);
        out[4 * i..4 * i + 4].copy_from_slice(&[inv[i][0] as f32, inv[i][1] as f32, inv[i][2] as f32, shift as f32]);
    }
    out.iter().all(|x| x.is_finite()).then_some(out)
}

/// One host instance description, before the host BLAS addresses are
/// known.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HostInstance {
    /// Object to world, row-major 3x4.
    pub(crate) transform: [f32; 12],
    /// The title's slot.
    pub(crate) id: u32,
    pub(crate) mask: u8,
    /// The first record of its bottom level.
    pub(crate) contribution: u32,
    pub(crate) flags: u32,
    /// Index into [`Mirror::blases`]; `None`: inactive (no root, or not
    /// mirrored).
    pub(crate) blas: Option<usize>,
}

/// Bytes of one `D3D12_RAYTRACING_INSTANCE_DESC`.
pub(crate) const INSTANCE_DESC_BYTES: usize = 64;

impl HostInstance {
    /// The host's instance description over the host BLAS at `blas` (its
    /// GPU address; 0 makes the instance inactive): the transform, then
    /// `InstanceID` (24 bits) with `InstanceMask` above it, then the
    /// contribution (24 bits) with the flags above it, then the address.
    pub(crate) fn desc(&self, blas: u64) -> [u8; INSTANCE_DESC_BYTES] {
        let mut d = [0u8; INSTANCE_DESC_BYTES];
        for (k, x) in self.transform.iter().enumerate() {
            d[4 * k..4 * k + 4].copy_from_slice(&x.to_le_bytes());
        }
        let id = (self.id & 0x00ff_ffff) | u32::from(self.mask) << 24;
        let contribution = (self.contribution & 0x00ff_ffff) | (self.flags & 0xff) << 24;
        d[48..52].copy_from_slice(&id.to_le_bytes());
        d[52..56].copy_from_slice(&contribution.to_le_bytes());
        let blas = if self.blas.is_some() { blas } else { 0 };
        d[56..64].copy_from_slice(&blas.to_le_bytes());
        d
    }
}

impl Blas {
    /// The host geometry: nine floats a triangle, no indices.
    pub(crate) fn vertex_floats(&self) -> Vec<f32> {
        self.vertices.iter().flatten().flatten().copied().collect()
    }
}

/// The mirror of one top level.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mirror {
    pub(crate) tlas: Tlas,
    pub(crate) blases: Vec<Blas>,
    /// Each bottom level's first record.
    pub(crate) first: Vec<u32>,
    pub(crate) records: Vec<u32>,
    pub(crate) instances: Vec<HostInstance>,
    /// Every visible instance is mirrored: rays may use it. Otherwise the
    /// title's walk runs for every ray of this top level.
    pub(crate) valid: bool,
    pub(crate) faults: Vec<Fault>,
}

impl Mirror {
    /// The triangle pointer of host candidate `primitive` of an instance
    /// with this contribution.
    pub(crate) fn record(&self, contribution: u32, primitive: u32) -> Option<u32> {
        self.records.get((contribution as usize).checked_add(primitive as usize)?).copied()
    }

    /// The instance node of host instance ID `id`.
    pub(crate) fn instance_pointer(&self, id: u32) -> u32 {
        instance_pointer(self.tlas.elements, id)
    }
}

/// The mirror of the top level at `address`. A top level that cannot be
/// read is an error; an instance that cannot be mirrored makes the mirror
/// not valid (its fault is kept).
pub(crate) fn mirror(mem: &impl Memory, address: u64) -> Result<Mirror, Fault> {
    let tlas = read_tlas(mem, address)?;
    let mut m = Mirror {
        tlas: tlas.clone(),
        blases: Vec::new(),
        first: Vec::new(),
        records: Vec::new(),
        instances: Vec::new(),
        valid: true,
        faults: Vec::new(),
    };
    let mut known: HashMap<(u64, u32), Option<usize>> = HashMap::new();
    for i in &tlas.instances {
        let transform = object_to_world(&i.world_to_object);
        if transform.is_none() {
            m.faults.push(Fault::Singular(i.slot));
            m.valid &= i.mask == 0 || i.root.is_none();
        }
        let blas = match i.root {
            None => None,
            Some(root) => *known.entry((i.blas, root)).or_insert_with(|| match read_blas(mem, i.blas, root) {
                Ok(b) if m.records.len() + b.records.len() <= MOST_RECORDS => {
                    m.first.push(m.records.len() as u32);
                    m.records.extend_from_slice(&b.records);
                    m.blases.push(b);
                    Some(m.blases.len() - 1)
                }
                Ok(_) => {
                    m.faults.push(Fault::TooBig(i.blas));
                    None
                }
                Err(f) => {
                    m.faults.push(f);
                    None
                }
            }),
        };
        if blas.is_none() && i.root.is_some() && i.mask != 0 {
            m.valid = false;
        }
        m.instances.push(HostInstance {
            transform: transform.unwrap_or([0.0; 12]),
            id: i.slot,
            mask: i.mask,
            contribution: blas.map_or(0, |b| m.first[b]),
            flags: FORCE_NON_OPAQUE,
            blas: blas.filter(|_| transform.is_some()),
        });
    }
    Ok(m)
}

/// What a host bottom level is built from, by hash: its records (the
/// topology) and its vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Content {
    pub(crate) topology: [u8; 32],
    pub(crate) geometry: [u8; 32],
}

impl Blas {
    pub(crate) fn content(&self) -> Content {
        let mut topology = blake3::Hasher::new();
        topology.update(&self.root.to_le_bytes());
        for r in &self.records {
            topology.update(&r.to_le_bytes());
        }
        let mut geometry = blake3::Hasher::new();
        for v in self.vertices.iter().flatten().flatten() {
            geometry.update(&v.to_bits().to_le_bytes());
        }
        Content {
            topology: *topology.finalize().as_bytes(),
            geometry: *geometry.finalize().as_bytes(),
        }
    }
}

/// What the host does with a bottom level it mirrored before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// The same: the host structure stays.
    Reuse,
    /// The same records, other vertices: an update of the host structure.
    Refit,
    /// New, or other records, or updated too often: a new build.
    Rebuild,
}

/// Updates after a build before the next update is a build.
pub(crate) const MOST_REFITS: u32 = 16;

/// The step for a bottom level whose host structure was made from `had`
/// and updated `refits` times since its build.
pub(crate) fn step(had: Option<(&Content, u32)>, now: &Content) -> Step {
    match had {
        Some((c, _)) if c == now => Step::Reuse,
        Some((c, refits)) if c.topology == now.topology && refits < MOST_REFITS => Step::Refit,
        _ => Step::Rebuild,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Title memory: dwords from `base`.
    #[derive(Default)]
    pub(crate) struct Image {
        base: u64,
        pub(crate) words: Vec<u32>,
    }

    impl Image {
        pub(crate) fn put(&mut self, at: u64, words: &[u32]) {
            let k = ((at - self.base) / 4) as usize;
            if self.words.len() < k + words.len() {
                self.words.resize(k + words.len(), 0);
            }
            self.words[k..k + words.len()].copy_from_slice(words);
        }
    }

    impl Memory for Image {
        fn read(&self, at: u64, out: &mut [u32]) -> bool {
            if at < self.base || !(at - self.base).is_multiple_of(4) {
                return false;
            }
            let k = ((at - self.base) / 4) as usize;
            match self.words.get(k..k + out.len()) {
                Some(w) => {
                    out.copy_from_slice(w);
                    true
                }
                None => false,
            }
        }
    }

    pub(crate) const BLAS_A: u64 = 0x1_0000;
    pub(crate) const BLAS_B: u64 = 0x2_0000;
    pub(crate) const TLAS: u64 = 0x4_0000;
    pub(crate) const ELEMENTS: u32 = 0x100;
    const WIDE: [f32; 6] = [-1000.0, -1000.0, -1000.0, 1000.0, 1000.0, 1000.0];

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn header(root: u32, elements: u32) -> [u32; 16] {
        let mut h = [0u32; 16];
        h[0] = 6;
        h[12] = root;
        h[13] = elements;
        h
    }

    fn box32(children: [u32; 4], boxes: [[f32; 6]; 4]) -> Vec<u32> {
        let mut w = vec![0u32; 32];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                w[4 + 6 * b + k] = x.to_bits();
            }
        }
        w
    }

    /// A 16-bit float for a value it holds exactly.
    fn half(x: f32) -> u16 {
        let h = (0..=0xffffu16).find(|&h| bvh::half_to_f32(h) == x && (x != 0.0 || h == 0)).expect("exact in 16 bits");
        assert_eq!(bvh::half_to_f32(h), x);
        h
    }

    fn box16(children: [u32; 4], boxes: [[f32; 6]; 4]) -> Vec<u32> {
        let mut w = vec![0u32; 16];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                let n = 6 * b + k;
                w[4 + n / 2] |= u32::from(half(*x)) << (16 * (n % 2));
            }
        }
        w
    }

    const OFF: [f32; 6] = [f32::NAN; 6];

    fn box16_off() -> [f32; 6] {
        // 16-bit NaN boxes are written as the NaN half.
        [0.0; 6]
    }

    /// A triangle node: up to five vertices, dword 12 (when vertex 4 is not
    /// used), the id dword.
    fn triangles(vertices: &[[f32; 3]], d12: Option<u32>, id: u32) -> Vec<u32> {
        let mut w = vec![0u32; 16];
        for (n, v) in vertices.iter().enumerate() {
            w[3 * n..3 * n + 3].copy_from_slice(&bits(v));
        }
        if let Some(d) = d12 {
            w[12] = d;
            w[13] = 0x5151_0000;
            w[14] = 0x0000_7777;
        }
        w[15] = id;
        w
    }

    /// An instance node from an object-to-world `(rows, translation)`, with
    /// the walk's world-to-object at bytes 64-111.
    fn instance(o2w: [[f32; 3]; 3], at: [f32; 3], mask: u8, d13: u32, root: u32, blas: u64, translation_only: bool) -> Vec<u32> {
        let mut w = vec![0u32; 32];
        for r in 0..3 {
            w[4 * r..4 * r + 3].copy_from_slice(&bits(&o2w[r]));
            w[4 * r + 3] = at[r].to_bits();
        }
        w[12] = 0x00ab_cdef | u32::from(mask) << 24;
        w[13] = d13;
        w[14] = root | if translation_only { TRANSLATION_ONLY } else { 0 };
        w[15] = (blas >> 8) as u32;
        // The inverse, in f64 (exact for the transforms used here).
        let m: [[f32; 4]; 3] = std::array::from_fn(|r| [o2w[r][0], o2w[r][1], o2w[r][2], at[r]]);
        let inv = object_to_world(&m).expect("invertible");
        let rows: [[f32; 3]; 3] = std::array::from_fn(|r| [inv[4 * r], inv[4 * r + 1], inv[4 * r + 2]]);
        let shift: [f32; 3] = std::array::from_fn(|r| inv[4 * r + 3]);
        w[16..19].copy_from_slice(&bits(&shift));
        for r in 0..3 {
            w[19 + 3 * r..22 + 3 * r].copy_from_slice(&bits(&rows[r]));
        }
        w
    }

    const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    /// A quarter turn about y.
    const TURN: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
    /// x mirrored: the facing of every triangle turns.
    const MIRROR: [[f32; 3]; 3] = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// BLAS A: a 32-bit box over a pair node (a quad at z = 2) and a 16-bit
    /// box over a single triangle at z = 5 whose vertices are stored
    /// permuted. BLAS B: a single triangle node as the root. The TLAS: two
    /// 32-bit boxes over five instances.
    pub(crate) fn scene() -> Image {
        let mut m = Image::default();
        // A: header, box32 at node 1 (2 slots), box16 at 3, then the leaves
        // (the linear layout: two leaf nodes from node 4): a pair node at 4,
        // a single triangle at 5.
        let mut h = header(1 << 3 | 5, 4 * 64);
        h[3] = 2;
        m.put(BLAS_A, &h);
        m.put(BLAS_A + 64, &box32([4 << 3, 3 << 3 | 4, bvh::NONE, bvh::NONE], [WIDE, [-8.0, -8.0, 4.0, 8.0, 8.0, 6.0], OFF, OFF]));
        m.put(
            BLAS_A + 3 * 64,
            &box16([5 << 3, bvh::NONE, bvh::NONE, bvh::NONE], [[-4.0, -4.0, 4.0, 4.0, 4.0, 6.0], box16_off(), box16_off(), box16_off()]),
        );
        let quad = [[-2.0, -2.0, 2.0], [-2.0, 2.0, 2.0], [2.0, -2.0, 2.0], [2.0, 2.0, 2.0]];
        m.put(BLAS_A + 4 * 64, &triangles(&quad, Some(PAIR | 0x0123_4500), 9 | 9 << 8));
        // Input triangle (a, b, c) stored with I = 2, J = 0: a at vertex 1, b
        // at 2, c at 0.
        let (a, b, c) = ([0.0, 3.0, 5.0], [3.0, -3.0, 5.0], [-3.0, -3.0, 5.0]);
        m.put(BLAS_A + 5 * 64, &triangles(&[c, a, b], Some(0x0000_4400), 2));
        // B: a single triangle as the root, dword 12 without the pair bit.
        let mut h = header(1 << 3, 64);
        h[3] = 1;
        m.put(BLAS_B, &h);
        m.put(BLAS_B + 64, &triangles(&[[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 1.0]], Some(0x1234_5600), 9));
        // The TLAS.
        m.put(TLAS, &header(1 << 3 | 5, ELEMENTS));
        let slot = |k: u32| instance_pointer(ELEMENTS, k);
        m.put(TLAS + 64, &box32([slot(0), slot(1), 3 << 3 | 5, bvh::NONE], [WIDE, WIDE, WIDE, OFF]));
        m.put(TLAS + 3 * 64, &box32([slot(2), slot(3), slot(4), bvh::NONE], [WIDE, WIDE, WIDE, OFF]));
        let el = TLAS + u64::from(ELEMENTS);
        m.put(el, &instance(TURN, [10.0, 0.0, 0.0], 0xff, 0x0100_0007, 1 << 3 | 5, BLAS_A, false));
        m.put(el + 128, &instance(MIRROR, [-10.0, 1.0, 0.0], 0x40, 0x0300_0010, 1 << 3 | 5, BLAS_A, false));
        m.put(el + 256, &instance(IDENTITY, [0.0, -6.0, 3.0], 0x40, 0, 1 << 3, BLAS_B, true));
        // The 16-bit box's subtree of A alone, seen by mask 0x01 only.
        m.put(el + 384, &instance(IDENTITY, [0.0, 7.0, -1.0], 0x01, 0, 3 << 3 | 4, BLAS_A, false));
        m.put(el + 512, &instance(IDENTITY, [0.0, 0.0, 0.0], 0xff, 0, NO_ROOT, BLAS_B, false));
        m
    }

    #[test]
    fn a_bottom_level_keeps_the_titles_triangles_in_pointer_order() {
        let m = scene();
        let a = read_blas(&m, BLAS_A, 1 << 3 | 5).unwrap();
        // The pair node's two triangles, then the single one.
        assert_eq!(a.records, [4 << 3, 4 << 3 | 1, 5 << 3]);
        // The subtree under the 16-bit box only.
        let sub = read_blas(&m, BLAS_A, 3 << 3 | 4).unwrap();
        assert_eq!(sub.records, [5 << 3]);
        // A root that is a triangle node, whose dword 12 has no pair bit.
        let b = read_blas(&m, BLAS_B, 1 << 3).unwrap();
        assert_eq!(b.records, [1 << 3]);
        // Both are linear: the leaves are the header's run.
        assert_eq!(linear_records(&m, BLAS_A).unwrap(), a.records);
        assert_eq!(linear_records(&m, BLAS_B).unwrap(), b.records);
    }

    /// The host's own triangle test on the mirror's vertices answers what
    /// the console's node test answers on the title's node, dword for
    /// dword: same distance, same barycentrics, same facing.
    #[test]
    fn mirror_vertices_answer_as_the_titles_node() {
        let m = scene();
        let a = read_blas(&m, BLAS_A, 1 << 3 | 5).unwrap();
        let mut hits = 0;
        for (n, &p) in a.records.iter().enumerate() {
            let words: [u32; 28] = {
                let mut w = [0u32; 28];
                assert!(m.read(node_address(BLAS_A, p), &mut w[..16]));
                w
            };
            for x in -6..=6 {
                for y in -6..=6 {
                    for (z, dz) in [(-10.0, 1.0), (20.0, -1.0)] {
                        let ray = bvh::Ray::new([x as f32 * 0.5 + 0.125, y as f32 * 0.5 - 0.0625, z], [0.03, -0.02, dz], 100.0);
                        let want = bvh::intersect(&words, p & 7, &ray, true);
                        let got = bvh::triangle(&a.vertices[n], &ray).map(f32::to_bits);
                        assert_eq!(got, want, "record {p:#x} ray {ray:?}");
                        hits += usize::from(want != bvh::MISS.map(f32::to_bits));
                    }
                }
            }
        }
        assert!(hits > 100, "{hits}");
    }

    #[test]
    fn a_top_level_gives_each_instance_its_slot_and_transform() {
        let m = scene();
        let t = read_tlas(&m, TLAS).unwrap();
        assert_eq!(t.elements, ELEMENTS);
        assert_eq!(t.instances.iter().map(|i| i.slot).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        for i in &t.instances {
            assert_eq!(instance_pointer(ELEMENTS, i.slot), i.pointer);
        }
        let i1 = &t.instances[1];
        assert_eq!((i1.mask, i1.flags, i1.contribution, i1.root, i1.blas), (0x40, 3, 0x10, Some(1 << 3 | 5), BLAS_A));
        assert!(t.instances[2].translation_only);
        assert_eq!(t.instances[2].world_to_object, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, -3.0]]);
        assert_eq!(t.instances[4].root, None);
        let mirror = mirror(&m, TLAS).unwrap();
        assert!(mirror.valid, "{:?}", mirror.faults);
        // A under its root, B, and A's 16-bit subtree: three bottom levels.
        assert_eq!(mirror.blases.len(), 3);
        assert_eq!(mirror.first, [0, 3, 4]);
        assert_eq!(mirror.records, [4 << 3, 4 << 3 | 1, 5 << 3, 1 << 3, 5 << 3]);
        let ids: Vec<_> = mirror.instances.iter().map(|i| (i.id, i.blas, i.contribution, i.mask, i.flags)).collect();
        assert_eq!(
            ids,
            [
                (0, Some(0), 0, 0xff, FORCE_NON_OPAQUE),
                (1, Some(0), 0, 0x40, FORCE_NON_OPAQUE),
                (2, Some(1), 3, 0x40, FORCE_NON_OPAQUE),
                (3, Some(2), 4, 0x01, FORCE_NON_OPAQUE),
                (4, None, 0, 0xff, FORCE_NON_OPAQUE),
            ]
        );
        // Object to world: the instance's own transform back.
        assert_eq!(mirror.instances[0].transform, [0.0, 0.0, 1.0, 10.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]);
        assert_eq!(mirror.instances[2].transform, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -6.0, 0.0, 0.0, 1.0, 3.0]);
        assert_eq!(mirror.record(3, 0), Some(1 << 3));
        assert_eq!(mirror.record(4, 1), None);
    }

    /// The title's closest hit: distance, instance node, triangle pointer,
    /// I, J, front face.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) struct Hit {
        pub(crate) t: f32,
        pub(crate) instance: u32,
        pub(crate) triangle: u32,
        pub(crate) i: f32,
        pub(crate) j: f32,
        pub(crate) front: bool,
    }

    /// The title's walk, closest hit, over its own structures: boxes and
    /// triangles by the node test, instances by mask, root and transform
    /// (each instance by [`walk_instance`]), the distance narrowed on every
    /// accepted hit.
    pub(crate) fn title_walk(mem: &Image, origin: [f32; 3], direction: [f32; 3], mask: u8) -> Option<Hit> {
        title_walk_at(mem, TLAS, origin, direction, mask)
    }

    /// [`title_walk`] over the top level at `top`.
    pub(crate) fn title_walk_at(mem: &Image, top: u64, origin: [f32; 3], direction: [f32; 3], mask: u8) -> Option<Hit> {
        let tlas = read_tlas(mem, top).unwrap();
        let mut best: Option<Hit> = None;
        let mut extent = f32::INFINITY;
        let mut stack: Vec<u32> = header_root(mem, top).unwrap().into_iter().collect();
        let world = bvh::Ray::new(origin, direction, extent);
        while let Some(p) = stack.pop() {
            let mut w = [0u32; 28];
            assert!(mem.read(node_address(top, p), &mut w));
            match p & 7 {
                4 | 5 => stack.extend(bvh::intersect(&w, p & 7, &bvh::Ray { extent, ..world }, true).iter().rev().filter(|&&c| c != bvh::NONE).map(|&c| c & CHILD)),
                6 => {
                    let i = tlas.instances.iter().find(|i| i.pointer == p).unwrap();
                    if i.mask & mask == 0 {
                        continue;
                    }
                    if let Some(h) = walk_instance(mem, i, origin, direction, extent, 0).unwrap() {
                        extent = h.t;
                        best = Some(Hit {
                            t: h.t,
                            instance: p,
                            triangle: h.triangle,
                            i: h.i,
                            j: h.j,
                            front: h.front,
                        });
                    }
                }
                k => panic!("kind {k} in the top level"),
            }
        }
        best
    }

    /// The host's view: every candidate of every instance the mask lets
    /// through (a brute force standing in for the hardware), handed to the
    /// title's code through the records and [`answer`], which narrows its
    /// distance as its walk does.
    fn host_walk(m: &Mirror, origin: [f32; 3], direction: [f32; 3], mask: u8) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut extent = f32::INFINITY;
        for hi in &m.instances {
            let Some(b) = hi.blas.filter(|_| hi.mask & mask != 0) else {
                continue;
            };
            // World to object from the host's object to world, in f64.
            let o2w: [[f32; 4]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| hi.transform[4 * r + c]));
            let w2o = object_to_world(&o2w).unwrap();
            let apply = |v: [f32; 3], with: f64| -> [f32; 3] {
                std::array::from_fn(|r| {
                    (f64::from(w2o[4 * r]) * f64::from(v[0])
                        + f64::from(w2o[4 * r + 1]) * f64::from(v[1])
                        + f64::from(w2o[4 * r + 2]) * f64::from(v[2])
                        + with * f64::from(w2o[4 * r + 3])) as f32
                })
            };
            let ray = bvh::Ray::new(apply(origin, 1.0), apply(direction, 0.0), f32::INFINITY);
            for (n, v) in m.blases[b].vertices.iter().enumerate() {
                let [num, den, nu, nv] = bvh::triangle(v, &ray);
                if num == f32::INFINITY {
                    continue;
                }
                // The candidate as the hardware reports it.
                let (t, u, w, front) = (num / den, nu / den, nv / den, den > 0.0);
                if t < 0.0 {
                    continue;
                }
                // Injected: the title's pointers and answer.
                let triangle = m.record(hi.contribution, n as u32).unwrap();
                let instance = m.instance_pointer(hi.id);
                let [a0, a1, a2, a3] = answer(t, u, w, front).map(f32::from_bits);
                let t_title = a0 * (1.0 / a1);
                if t_title >= 0.0 && t_title < extent {
                    extent = t_title;
                    best = Some(Hit {
                        t: t_title,
                        instance,
                        triangle,
                        i: a2 / a1,
                        j: a3 / a1,
                        front: a1 > 0.0,
                    });
                }
            }
        }
        best
    }

    #[test]
    fn host_candidates_give_the_titles_own_closest_hits() {
        let m = scene();
        let mirror = mirror(&m, TLAS).unwrap();
        let (mut hits, mut backs, mut slots) = (0, 0, HashSet::new());
        for mask in [0xffu8, 0x40, 0x01] {
            for x in -24..=24 {
                for y in -16..=16 {
                    // Rays along +z, -z, and through the turned instance along -x.
                    // (Offsets that keep the rays off the quad's shared edge.)
                    for (origin, direction) in [
                        ([x as f32 * 0.5 + 0.0312, y as f32 * 0.5 + 0.0117, -30.0], [0.01, 0.02, 1.0]),
                        ([x as f32 * 0.5 + 0.0312, y as f32 * 0.5 + 0.0117, 30.0], [-0.01, 0.015, -1.0]),
                        ([40.0, y as f32 * 0.5 + 0.0117, x as f32 * 0.25 + 0.0312], [-1.0, 0.01, 0.02]),
                    ] {
                        let want = title_walk(&m, origin, direction, mask);
                        let got = host_walk(&mirror, origin, direction, mask);
                        // The transforms here are exact: the same numbers both ways.
                        assert_eq!(got, want, "mask {mask:#x} origin {origin:?} direction {direction:?}");
                        if let Some(h) = want {
                            hits += 1;
                            backs += usize::from(!h.front);
                            slots.insert(h.instance);
                        }
                    }
                }
            }
        }
        // Every visible instance is hit, both faces are seen.
        assert_eq!(slots.len(), 4, "{slots:?}");
        assert!(hits > 500 && backs > 50, "{hits} {backs}");
    }

    #[test]
    fn a_turned_instance_agrees_within_rounding() {
        // 30 degrees about z, translated by fractions: the host inverts the
        // inverse, so its numbers differ in the last bits.
        let mut m = scene();
        let (s, c) = (0.5f32, 0.75f32.sqrt());
        let turned = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        m.put(TLAS + u64::from(ELEMENTS), &instance(turned, [0.3, -0.7, 1.1], 0xff, 0, 1 << 3 | 5, BLAS_A, false));
        let mirror = mirror(&m, TLAS).unwrap();
        let (mut compared, mut near_edges) = (0, 0);
        for x in -20..=20 {
            for y in -20..=20 {
                let origin = [x as f32 * 0.21 + 0.003, y as f32 * 0.19 - 0.007, -30.0];
                let direction = [0.013, -0.021, 1.0];
                let want = title_walk(&m, origin, direction, 0xff);
                let got = host_walk(&mirror, origin, direction, 0xff);
                // Rays within rounding of an edge may fall on either side.
                let near = |h: &Hit| h.i < 1e-3 || h.j < 1e-3 || 1.0 - h.i - h.j < 1e-3;
                if want.as_ref().is_some_and(near) || got.as_ref().is_some_and(near) {
                    near_edges += 1;
                    continue;
                }
                compared += 1;
                match (want, got) {
                    (None, None) => {}
                    (Some(w), Some(g)) => {
                        assert_eq!((w.instance, w.triangle, w.front), (g.instance, g.triangle, g.front), "{origin:?}");
                        assert!((w.t - g.t).abs() <= 1e-4 * w.t.max(1.0), "{w:?} {g:?}");
                        assert!((w.i - g.i).abs() <= 1e-4 && (w.j - g.j).abs() <= 1e-4, "{w:?} {g:?}");
                    }
                    _ => panic!("{origin:?}: title {want:?} host {got:?}"),
                }
            }
        }
        assert!(compared > 1500 && near_edges < 100, "{compared} {near_edges}");
    }

    #[test]
    fn the_injected_answer_gives_back_distance_weights_and_facing() {
        for front in [true, false] {
            for t in [0.0f32, 1e-7, 0.3, 5.0, 1234.5678, f32::MAX] {
                let [a, b, c, d] = answer(t, 0.25, 0.125, front).map(f32::from_bits);
                assert_eq!(a * (1.0 / b), t);
                assert_eq!((c / b, d / b), (0.25, 0.125));
                assert_eq!(b > 0.0, front);
            }
        }
    }

    #[test]
    fn structures_that_cannot_be_mirrored_say_why() {
        let mut m = scene();
        // An instance node off the elements' grid (half-way into slot 0's).
        m.put(TLAS + 3 * 64, &box32([instance_pointer(ELEMENTS, 2), 5 << 3 | 6, bvh::NONE, bvh::NONE], [WIDE, WIDE, OFF, OFF]));
        assert_eq!(read_tlas(&m, TLAS), Err(Fault::Slot(TLAS + 5 * 64)));
        // A bottom level holding an instance node.
        let mut m = scene();
        m.put(BLAS_A + 64, &box32([3 << 3, 6 << 3 | 6, bvh::NONE, bvh::NONE], [WIDE, WIDE, OFF, OFF]));
        m.put(BLAS_A + 6 * 64, &[0u32; 32]);
        assert_eq!(read_blas(&m, BLAS_A, 1 << 3 | 5), Err(Fault::Kind { at: BLAS_A + 6 * 64, kind: 6 }));
        let got = mirror(&m, TLAS).unwrap();
        assert!(!got.valid);
        assert!(got.faults.contains(&Fault::Kind { at: BLAS_A + 6 * 64, kind: 6 }));
        // A cycle.
        let mut m = scene();
        m.put(BLAS_A + 64, &box32([3 << 3, 1 << 3 | 5, bvh::NONE, bvh::NONE], [WIDE, WIDE, OFF, OFF]));
        assert_eq!(read_blas(&m, BLAS_A, 1 << 3 | 5), Err(Fault::Cycle(BLAS_A + 64)));
        // Memory that is not there.
        let m = scene();
        assert_eq!(read_blas(&m, 0x9_0000, 1 << 3), Err(Fault::Unread(0x9_0040)));
        // A singular transform on a visible instance.
        let mut m = scene();
        let mut w = instance(IDENTITY, [0.0; 3], 0xff, 0, 1 << 3, BLAS_B, false);
        w[19..28].fill(0);
        m.put(TLAS + u64::from(ELEMENTS) + 512, &w);
        let got = mirror(&m, TLAS).unwrap();
        assert!(!got.valid && got.faults.contains(&Fault::Singular(4)));
    }

    /// A bottom level laid out as the linear reading assumes: the header's
    /// leaf count of nodes from its elements' offset, after the boxes.
    pub(crate) const BLAS_C: u64 = 0x3_0000;

    pub(crate) fn put_linear(m: &mut Image) {
        let mut h = header(1 << 3 | 5, 3 * 64);
        h[3] = 3;
        m.put(BLAS_C, &h);
        m.put(BLAS_C + 64, &box32([3 << 3, 4 << 3, 5 << 3, bvh::NONE], [WIDE, WIDE, WIDE, OFF]));
        let quad = [[-2.0, -2.0, 1.0], [-2.0, 2.0, 1.0], [2.0, -2.0, 1.0], [2.0, 2.0, 1.0]];
        m.put(BLAS_C + 3 * 64, &triangles(&quad, Some(PAIR), 9 | 9 << 8));
        m.put(BLAS_C + 4 * 64, &triangles(&[[0.0, 1.0, 3.0], [1.0, -1.0, 3.0], [-1.0, -1.0, 3.0]], Some(0), 9));
        let far: Vec<[f32; 3]> = quad.iter().map(|v| [v[0], v[1], 7.0]).collect();
        m.put(BLAS_C + 5 * 64, &triangles(&far, Some(PAIR | 0x100), 9 | 9 << 8));
    }

    #[test]
    fn a_linear_bottom_level_reads_as_its_walk() {
        let mut m = scene();
        put_linear(&mut m);
        let walk = read_blas(&m, BLAS_C, 1 << 3 | 5).unwrap();
        assert_eq!(walk.records, [3 << 3, 3 << 3 | 1, 4 << 3, 5 << 3, 5 << 3 | 1]);
        assert_eq!(linear_records(&m, BLAS_C).unwrap(), walk.records);
        // Two slots a node from the structure's start: nodes 3-5 are slots 6-11.
        let slots = linear_vertices(&m, BLAS_C, 12).unwrap();
        let active: Vec<usize> = (0..12).filter(|&s| slots[s].is_some()).collect();
        assert_eq!(active, [6, 7, 8, 10, 11]);
        for s in active {
            let p = linear_pointer(s as u32);
            assert_eq!(linear_primitive(p), Some(s as u32));
            let n = walk.records.iter().position(|&r| r == p).unwrap();
            assert_eq!(slots[s], Some(walk.vertices[n]), "slot {s}");
        }
        assert_eq!(linear_primitive(3 << 3 | 2), None);
        // A header whose run starts one node early takes A's box for a leaf:
        // not linear, and the reading says so.
        let mut h = header(1 << 3 | 5, 3 * 64);
        h[3] = 3;
        m.put(BLAS_A, &h);
        assert_ne!(linear_records(&m, BLAS_A).unwrap(), read_blas(&m, BLAS_A, 1 << 3 | 5).unwrap().records);
    }

    #[test]
    fn host_descriptions_carry_the_slot_mask_and_first_record() {
        let m = scene();
        let got = mirror(&m, TLAS).unwrap();
        let d = got.instances[2].desc(0xabc0_0000_0100);
        // The layout of the host's own structure, field by field.
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_INSTANCE_DESC;
            assert_eq!(std::mem::size_of::<D3D12_RAYTRACING_INSTANCE_DESC>(), INSTANCE_DESC_BYTES);
            // SAFETY: 64 plain bytes into a plain 64-byte structure.
            let desc: D3D12_RAYTRACING_INSTANCE_DESC = unsafe { std::mem::transmute(d) };
            assert_eq!(desc.Transform, got.instances[2].transform);
            assert_eq!(desc._bitfield1, 2 | 0x40 << 24);
            assert_eq!(desc._bitfield2, 3 | FORCE_NON_OPAQUE << 24);
            assert_eq!(desc.AccelerationStructure, 0xabc0_0000_0100);
        }
        assert_eq!(u32::from_le_bytes(d[48..52].try_into().unwrap()), 2 | 0x40 << 24);
        // No root: inactive whatever address is given.
        let none = got.instances[4].desc(0xabc0_0000_0100);
        assert_eq!(&none[56..64], &[0u8; 8]);
        // Nine floats a triangle, in record order.
        let b = &got.blases[1];
        assert_eq!(b.vertex_floats().len(), 9 * b.records.len());
        assert_eq!(&b.vertex_floats()[..3], &b.vertices[0][0]);
    }

    #[test]
    fn a_bottom_level_is_kept_refit_or_built_by_what_changed() {
        let m = scene();
        let a = read_blas(&m, BLAS_A, 1 << 3 | 5).unwrap();
        let c = a.content();
        assert_eq!(step(None, &c), Step::Rebuild);
        assert_eq!(step(Some((&c, 3)), &c), Step::Reuse);
        // Moved vertices, same triangles: an update, until too many.
        let mut moved = a.clone();
        moved.vertices[0][0][2] += 0.5;
        let cm = moved.content();
        assert_eq!(cm.topology, c.topology);
        assert_eq!(step(Some((&c, 0)), &cm), Step::Refit);
        assert_eq!(step(Some((&c, MOST_REFITS)), &cm), Step::Rebuild);
        // Other triangles: a build.
        let sub = read_blas(&m, BLAS_A, 3 << 3 | 4).unwrap();
        assert_eq!(step(Some((&c, 0)), &sub.content()), Step::Rebuild);
    }
}
