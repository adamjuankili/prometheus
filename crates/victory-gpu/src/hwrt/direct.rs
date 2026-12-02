//! RT-4 of native ray tracing (EXP-0035, `VICTORY_HWRT_DIRECT`): the
//! title's structures written by the host from the title's own inputs,
//! instead of by the title's builder, holding only what the title's code
//! reads once the walk is the hardware's: headers, instance nodes, triangle
//! leaves in the linear layout ([`super::mirror`]).
//!
//! This step: the **top level**, as a CPU model the card's pass is to write
//! word for word. From the instance descriptions of a top-level build (slot
//! `k` = description `k`, as the host TLAS's `InstanceID`):
//!
//! - node 0, the header: dword 0 the version (6), dword 3 the active
//!   instances, dwords 4-9 their world bounds, dword 12 the root, dword 13
//!   the elements' byte offset;
//! - from node 1, 32-bit box nodes (two node slots each): a flat tree over
//!   the active instances in slot order, four children a node, no sort. It
//!   is there for walks that stay emulated: they find every hit (boxes hold
//!   their instances), more slowly than over the title's tree;
//! - from the elements' offset, one 128-byte instance node a description
//!   (inactive ones too, named by no box): dwords 0-11 the description's
//!   transform, 12 its id and mask, 13 its contribution and flags, 14 the
//!   bottom level's root (its header's) with bit 31 for a transform that only
//!   translates, 15 the bottom level's address / 256, 16-27 the walk's
//!   world-to-object (translation, then three rows), 29 the box node naming
//!   it.
//!
//! Open (EXP-0035): the header's dword 14 (the parent table the title's walk
//! restarts its stack from) and instance dwords 28, 30, 31 and bit 30 of
//! dword 14 ("static") are written 0; the check line reports what the
//! title's builder puts in dwords 28-31.

use super::check::Desc;
use super::mirror::{self, Memory};

/// The header's version of a built structure.
const VERSION: u32 = 6;
/// A 32-bit box node's kind, and the node slots it takes.
const BOX32: u32 = 5;
const BOX32_SLOTS: u32 = 2;
/// Children of a box node.
const WIDTH: usize = 4;
/// A child slot with nothing in it.
const NONE: u32 = 0xffff_ffff;
/// A box that holds everything (an instance whose bottom level's bounds are
/// not known).
const WIDE: [f32; 6] = [-1e30, -1e30, -1e30, 1e30, 1e30, 1e30];
const NO_ROOT: u32 = 0x3fff_ffff;
const TRANSLATION_ONLY: u32 = 1 << 31;

/// What an instance node needs of its bottom level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bottom {
    /// The root its header names (`None`: the walk would not start).
    pub(crate) root: Option<u32>,
    /// Its object-space bounds (min x y z, max x y z), when its header holds
    /// plausible ones (dwords 4-9).
    pub(crate) bounds: Option<[f32; 6]>,
}

/// A bottom level's root and bounds, from its header in `mem`.
pub(crate) fn bottom(mem: &impl Memory, blas: u64) -> Option<Bottom> {
    let root = mirror::header_root(mem, blas).ok()?;
    let mut w = [0u32; 6];
    let bounds = mem.read(blas + 16, &mut w).then(|| w.map(f32::from_bits)).filter(|b| {
        b.iter().all(|x| x.is_finite()) && (0..3).all(|k| b[k] <= b[k + 3]) && b.iter().any(|&x| x != 0.0)
    });
    Some(Bottom { root, bounds })
}

/// The most bytes [`top`] writes for `instances` descriptions (all active):
/// the header, the box nodes of every level, the instance nodes. A top
/// level the title made room for that is smaller stays the builder's.
pub(crate) fn bytes_at_most(instances: u32) -> u64 {
    let (mut boxes, mut level) = (0u64, u64::from(instances));
    while level > 0 {
        level = level.div_ceil(WIDTH as u64);
        boxes += level;
        if level == 1 {
            break;
        }
    }
    64 * (1 + u64::from(BOX32_SLOTS) * boxes) + 128 * u64::from(instances)
}

/// A top level as the host writes it: dwords from the structure's address.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Top {
    pub(crate) words: Vec<u32>,
    pub(crate) elements: u32,
    /// Box nodes written.
    pub(crate) boxes: u32,
    /// Instances some ray can reach (a bottom level with a root, a mask).
    pub(crate) active: u32,
    /// The box nodes, lower levels first: byte offset, then four children
    /// (`0x8000_0000 | slot` an instance, else an earlier box's index here,
    /// `0xffff_ffff` none); and each level's range in it. For the card's
    /// bounds pass (`hwrt::put`), which writes the boxes the CPU cannot know.
    pub(crate) tree: Vec<[u32; 5]>,
    pub(crate) level_ranges: Vec<(u32, u32)>,
}

/// The world bounds of `local` under the object-to-world `t` (row-major
/// 3x4): the eight corners turned.
fn world_bounds(t: &[f32; 12], local: &[f32; 6]) -> [f32; 6] {
    let mut out = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for corner in 0..8 {
        let p = [local[if corner & 1 == 0 { 0 } else { 3 }], local[if corner & 2 == 0 { 1 } else { 4 }], local[if corner & 4 == 0 { 2 } else { 5 }]];
        for r in 0..3 {
            let x = t[4 * r] * p[0] + t[4 * r + 1] * p[1] + t[4 * r + 2] * p[2] + t[4 * r + 3];
            out[r] = out[r].min(x);
            out[r + 3] = out[r + 3].max(x);
        }
    }
    out
}

fn union(a: &[f32; 6], b: &[f32; 6]) -> [f32; 6] {
    std::array::from_fn(|k| if k < 3 { a[k].min(b[k]) } else { a[k].max(b[k]) })
}

/// The instance node of description `d` over bottom level `b`.
fn instance_node(d: &Desc, b: Option<&Bottom>, parent: u32) -> [u32; 32] {
    let mut w = [0u32; 32];
    w[..12].copy_from_slice(&d.transform);
    w[12] = d.id & 0x00ff_ffff | u32::from(d.mask) << 24;
    w[13] = d.contribution & 0x00ff_ffff | u32::from(d.flags) << 24;
    let t = d.transform.map(f32::from_bits);
    let rotation_is_identity = (0..3).all(|r| (0..3).all(|c| t[4 * r + c] == if r == c { 1.0 } else { 0.0 }));
    let root = b.and_then(|b| b.root).unwrap_or(NO_ROOT);
    w[14] = root | if rotation_is_identity { TRANSLATION_ONLY } else { 0 };
    w[15] = (d.blas >> 8) as u32;
    // The walk's world-to-object: the inverse, translation first.
    let o2w: [[f32; 4]; 3] = std::array::from_fn(|r| [t[4 * r], t[4 * r + 1], t[4 * r + 2], t[4 * r + 3]]);
    if let Some(inv) = mirror::object_to_world(&o2w) {
        for r in 0..3 {
            w[16 + r] = inv[4 * r + 3].to_bits();
            for c in 0..3 {
                w[19 + 3 * r + c] = inv[4 * r + c].to_bits();
            }
        }
    }
    w[29] = parent;
    w
}

/// The top level of `descs`, each description's bottom level looked up by
/// address with `bottom_of`.
pub(crate) fn top(descs: &[Desc], bottom_of: impl Fn(u64) -> Option<Bottom>) -> Top {
    let bottoms: Vec<Option<Bottom>> = descs.iter().map(|d| if d.blas == 0 { None } else { bottom_of(d.blas) }).collect();
    let active: Vec<usize> = (0..descs.len()).filter(|&k| descs[k].mask != 0 && bottoms[k].is_some_and(|b| b.root.is_some())).collect();
    // The levels of the tree, leaves first: (pointer index into the level
    // below or the slot, bounds). Box nodes are numbered once all are known.
    let leaf_bounds: Vec<[f32; 6]> = active
        .iter()
        .map(|&k| bottoms[k].and_then(|b| b.bounds).map_or(WIDE, |l| world_bounds(&descs[k].transform.map(f32::from_bits), &l)))
        .collect();
    // Box nodes, root last: children (as indices of the level below) and
    // their bounds.
    let mut levels: Vec<Vec<(Vec<usize>, [f32; 6])>> = Vec::new();
    let mut below: Vec<[f32; 6]> = leaf_bounds.clone();
    while !below.is_empty() {
        let level: Vec<(Vec<usize>, [f32; 6])> = (0..below.len())
            .step_by(WIDTH)
            .map(|from| {
                let children: Vec<usize> = (from..(from + WIDTH).min(below.len())).collect();
                let bounds = children.iter().skip(1).fold(below[children[0]], |a, &c| union(&a, &below[c]));
                (children, bounds)
            })
            .collect();
        below = level.iter().map(|n| n.1).collect();
        let done = level.len() == 1;
        levels.push(level);
        if done {
            break;
        }
    }
    let boxes: u32 = levels.iter().map(|l| l.len() as u32).sum();
    // Root first: the top level's nodes from node 1, then each level below.
    let mut first = Vec::with_capacity(levels.len());
    let mut next = 1u32;
    for level in levels.iter().rev() {
        first.push(next);
        next += BOX32_SLOTS * level.len() as u32;
    }
    first.reverse();
    let elements = 64 * next;
    let pointer_of_box = |level: usize, k: usize| (first[level] + BOX32_SLOTS * k as u32) << 3 | BOX32;
    let mut words = vec![0u32; (elements / 4) as usize + 32 * descs.len()];
    let mut parent = vec![0u32; descs.len()];
    let mut tree: Vec<[u32; 5]> = Vec::new();
    let mut level_ranges: Vec<(u32, u32)> = Vec::new();
    let mut level_start = Vec::new();
    for (l, level) in levels.iter().enumerate() {
        level_start.push(tree.len() as u32);
        level_ranges.push((tree.len() as u32, level.len() as u32));
        for (k, (children, _)) in level.iter().enumerate() {
            let mut w = [0u32; 28];
            for slot in 0..WIDTH {
                let (pointer, bounds) = match children.get(slot) {
                    Some(&c) if l == 0 => {
                        let s = active[c];
                        parent[s] = pointer_of_box(0, k);
                        (mirror::instance_pointer(elements, s as u32), leaf_bounds[c])
                    }
                    Some(&c) => (pointer_of_box(l - 1, c), levels[l - 1][c].1),
                    None => (NONE, [f32::NAN; 6]),
                };
                w[slot] = pointer;
                for (n, x) in bounds.iter().enumerate() {
                    w[4 + 6 * slot + n] = x.to_bits();
                }
            }
            let at = (16 * (first[l] + BOX32_SLOTS * k as u32)) as usize;
            words[at..at + 28].copy_from_slice(&w);
            let child = |slot: usize| match children.get(slot) {
                Some(&c) if l == 0 => 0x8000_0000 | active[c] as u32,
                Some(&c) => level_start[l - 1] + c as u32,
                None => NONE,
            };
            tree.push([4 * at as u32, child(0), child(1), child(2), child(3)]);
        }
    }
    for (s, d) in descs.iter().enumerate() {
        let at = (elements / 4) as usize + 32 * s;
        words[at..at + 32].copy_from_slice(&instance_node(d, bottoms[s].as_ref(), parent[s]));
    }
    // The header.
    words[0] = VERSION;
    words[3] = active.len() as u32;
    if let Some(root) = levels.last().map(|l| l[0].1) {
        for (n, x) in root.iter().enumerate() {
            words[4 + n] = x.to_bits();
        }
        words[12] = pointer_of_box(levels.len() - 1, 0);
    }
    words[13] = elements;
    Top { words, elements, boxes, active: active.len() as u32, tree, level_ranges }
}

#[cfg(test)]
mod tests {
    use super::super::mirror::tests::{BLAS_A, BLAS_B, ELEMENTS, Image, TLAS, scene, title_walk_at};
    use super::*;

    /// Where the tests put the host's top level.
    const DIRECT: u64 = 0x8_0000;

    /// The scene's descriptions as the title would pass them for slots
    /// `0..n` (what its instance nodes hold).
    fn descs_of(m: &Image, n: u64) -> Vec<Desc> {
        (0..n)
            .map(|slot| {
                let mut w = [0u32; 16];
                assert!(m.read(TLAS + u64::from(ELEMENTS) + 128 * slot, &mut w));
                let mut b = Vec::new();
                for k in 0..14 {
                    b.extend(w[k].to_le_bytes());
                }
                b.extend((u64::from(w[15]) << 8).to_le_bytes());
                Desc::parse(&b).unwrap()
            })
            .collect()
    }

    /// The scene with true bounds in its bottom levels' headers.
    fn bounded() -> Image {
        let mut m = scene();
        m.put(BLAS_A + 16, &[-3.0f32, -3.0, 2.0, 3.0, 3.0, 5.0].map(f32::to_bits));
        m.put(BLAS_B + 16, &[-1.0f32, -1.0, 1.0, 1.0, 1.0, 1.0].map(f32::to_bits));
        m
    }

    fn slot_of(elements: u32, pointer: u32) -> u32 {
        ((pointer >> 3) - elements / 64) / 2
    }

    /// The instance nodes read as the title's walk reads them are the
    /// title's builder's, slot for slot; the title's walk over the host's
    /// top level finds the hits it finds over the title's (the scene's
    /// three whole-bottom-level instances; slot 3 names a subtree, slot 4
    /// no root, which descriptions cannot say).
    #[test]
    fn the_titles_walk_finds_the_same_hits_in_the_hosts_top_level() {
        for with_bounds in [false, true] {
            let mut m = if with_bounds { bounded() } else { scene() };
            let descs = descs_of(&m, 3);
            let t = top(&descs, |b| bottom(&m, b));
            assert_eq!((t.active, t.boxes), (3, 1));
            m.put(DIRECT, &t.words);
            let theirs = mirror::read_tlas(&m, TLAS).unwrap();
            let ours = mirror::read_tlas(&m, DIRECT).unwrap();
            assert_eq!(ours.instances.len(), 3);
            for (a, b) in ours.instances.iter().zip(&theirs.instances) {
                assert_eq!((a.slot, a.mask, a.flags, a.contribution, a.root, a.blas), (b.slot, b.mask, b.flags, b.contribution, b.root, b.blas));
                assert_eq!(a.words[..12], b.words[..12]);
                assert_eq!(a.world_to_object, b.world_to_object, "slot {}", a.slot);
            }
            let mut hits = 0;
            for x in -24..=24 {
                for y in -16..=16 {
                    for (o, d) in [
                        ([x as f32 * 0.5 + 0.0312, y as f32 * 0.5 + 0.0117, -30.0], [0.01, 0.02, 1.0]),
                        ([x as f32 * 0.5 + 0.0312, y as f32 * 0.5 + 0.0117, 30.0], [-0.01, 0.015, -1.0]),
                        ([40.0, y as f32 * 0.5 + 0.0117, x as f32 * 0.25 + 0.0312], [-1.0, 0.01, 0.02]),
                    ] {
                        let want = title_walk_at(&m, TLAS, o, d, 0xfe);
                        let got = title_walk_at(&m, DIRECT, o, d, 0xfe);
                        let key = |h: Option<mirror::tests::Hit>, e: u32| h.map(|h| (slot_of(e, h.instance), h.t, h.triangle, h.i, h.j, h.front));
                        assert_eq!(key(got, t.elements), key(want, ELEMENTS), "ray {o:?} {d:?}");
                        hits += usize::from(want.is_some());
                    }
                }
            }
            assert!(hits > 300, "{hits}");
        }
    }

    /// Many instances: a tree of three levels whose boxes hold their
    /// instances (the walk finds the closest hit of all of them), parents
    /// named, inactive descriptions in no box.
    #[test]
    fn a_tree_of_many_instances_holds_every_hit() {
        let mut m = bounded();
        let base = descs_of(&m, 3);
        let mut descs = Vec::new();
        for k in 0..37u32 {
            let mut d = base[(k % 3) as usize];
            let t = d.transform.map(f32::from_bits);
            let shift = [(k % 7) as f32 * 9.0 - 27.0, (k / 7) as f32 * 9.0 - 20.0, (k % 5) as f32];
            d.transform = std::array::from_fn(|n| if n % 4 == 3 { (t[n] + shift[n / 4]).to_bits() } else { d.transform[n] });
            d.id = k;
            if k == 11 {
                d.mask = 0;
            }
            descs.push(d);
        }
        let t = top(&descs, |b| bottom(&m, b));
        assert_eq!(t.active, 36);
        // 36 leaves: 9 nodes, then 3, then the root.
        assert_eq!(t.boxes, 9 + 3 + 1);
        // Within the bound for 37 (10 + 3 + 1 boxes, all active).
        assert!(4 * t.words.len() as u64 <= bytes_at_most(37));
        assert_eq!(bytes_at_most(37), 64 * (1 + 2 * 14) + 128 * 37);
        assert_eq!((bytes_at_most(0), bytes_at_most(1), bytes_at_most(4), bytes_at_most(5)), (64, 64 * 3 + 128, 64 * 3 + 512, 64 * 7 + 640));
        m.put(DIRECT, &t.words);
        let tlas = mirror::read_tlas(&m, DIRECT).unwrap();
        assert_eq!(tlas.instances.len(), 36);
        assert!(tlas.instances.iter().all(|i| i.words.len() == 13));
        // Every reachable instance names its box node in dword 29.
        for i in &tlas.instances {
            let mut w = [0u32; 1];
            assert!(m.read(DIRECT + u64::from(t.elements) + 128 * u64::from(i.slot) + 4 * 29, &mut w));
            assert_eq!(w[0] & 7, BOX32, "slot {}", i.slot);
        }
        let (mut hits, mut checked) = (0, 0);
        for x in -40..=40 {
            for y in -30..=30 {
                let (o, d) = ([x as f32 * 0.9 + 0.031, y as f32 * 0.9 + 0.017, -40.0], [0.002, 0.001, 1.0]);
                let got = title_walk_at(&m, DIRECT, o, d, 0xff);
                // Every instance tried, closest first.
                let mut best: Option<(f32, u32)> = None;
                for i in &tlas.instances {
                    if let Some(h) = mirror::walk_instance(&m, i, o, d, best.map_or(f32::INFINITY, |b| b.0), 0).unwrap() {
                        best = Some((h.t, i.slot));
                    }
                }
                checked += 1;
                assert_eq!(got.map(|h| (h.t, slot_of(t.elements, h.instance))), best, "ray {o:?}");
                hits += usize::from(best.is_some());
            }
        }
        assert!(hits > 200 && checked > 4000, "{hits} {checked}");
    }

    /// No active instance: no root, the walk does not start.
    #[test]
    fn a_top_level_of_nothing_has_no_root() {
        let m = scene();
        let mut descs = descs_of(&m, 2);
        for d in &mut descs {
            d.mask = 0;
        }
        let t = top(&descs, |b| bottom(&m, b));
        assert_eq!((t.active, t.boxes, t.words[12]), (0, 0, 0));
        assert_eq!(t.elements, 64);
    }
}
