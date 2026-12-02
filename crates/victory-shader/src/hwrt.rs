//! Native hardware ray tracing by candidate injection (design `native-rt.md` section 5, RT-2):
//! which loops of a program are the title's 64-bit BVH walks, and what the rewrite needs of
//! each. The lowering (`emit/lower.rs`, `emit/lower/hwrt.rs`) does the rewrite.
//!
//! The title's walk, as its 64-bit trace programs have it (one loop, one node test): the loop
//! header holds the node pointer `N` and the structure base `B` (256-byte units) as phis; the
//! node test reads the 64-bit pointer `(B << 5) + N` and the ray (extent, origin, direction,
//! inverse direction), each the value of a header phi on its way (a pop from the title's LDS
//! stack, a restore of the world ray after a bottom level) or a value from before the loop; one
//! block leaves the loop (the lane's "go on" state, which a first accepted hit clears in an
//! occlusion walk), and the back edge is behind it. Such a loop is a [`Walk`]; anything else
//! stays emulated, with the reason counted ([`census`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Exit, Program, Reg, Value};

/// A natural loop of the IR: its header, its blocks, the blocks that branch back to the header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop {
    pub header: usize,
    /// Per block of the program.
    pub inside: Vec<bool>,
    pub latches: Vec<usize>,
}

/// Every natural loop of `p` (the IR's control flow is reducible: a back edge goes to a block
/// that dominates its source), by reverse postorder of the header.
pub fn loops(p: &Program) -> Vec<Loop> {
    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = ir::idoms(&p.blocks, &order, &index);
    let dominates = |h: usize, mut b: usize| loop {
        if b == h {
            return true;
        }
        if idom[b] == b || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };
    let mut out = Vec::new();
    for &h in &order {
        let latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| index[q] != usize::MAX && index[q] >= index[h] && dominates(h, q))
            .collect();
        if latches.is_empty() {
            continue;
        }
        let mut inside = vec![false; p.blocks.len()];
        inside[h] = true;
        let mut work = latches.clone();
        while let Some(b) = work.pop() {
            if std::mem::replace(&mut inside[b], true) {
                continue;
            }
            work.extend(p.blocks[b].preds.iter().copied().filter(|&q| index[q] != usize::MAX));
        }
        out.push(Loop { header: h, inside, latches });
    }
    out
}

/// Where a value is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Def {
    /// Phi `k` of block `b`.
    Phi(usize, usize),
    /// Instruction `i` of block `b`.
    Inst(usize, usize),
}

/// Every value's definition (program inputs have none).
pub fn defs(p: &Program) -> HashMap<Value, Def> {
    let mut out = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            out.insert(phi.value, Def::Phi(b, k));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                out.insert(v, Def::Inst(b, i));
            }
        }
    }
    out
}

/// A ray operand of the node test, as it is on the walk's first iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayAt {
    /// The header phi with this index (its value on entry).
    Phi(usize),
    /// A value made before the loop.
    Before(Value),
}

/// A 64-bit walk loop the lowering rewrites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Walk {
    pub header: usize,
    /// The node test: block and instruction.
    pub test: (usize, usize),
    /// Header phi indices of the node pointer `N` and of the structure base `B` (256 bytes).
    pub node: usize,
    pub base: usize,
    /// Extent, origin x y z, direction x y z.
    pub ray: [RayAt; 7],
    /// The one block that leaves the loop, and its successor inside it.
    pub exiting: usize,
    pub stay: usize,
    /// The back edge: its index among the header's predecessors (its source is `exiting`, or
    /// `stay` when only `exiting` leads there).
    pub back: usize,
    /// The instance mask the title's own test can accept (a superset; 0xff when unknown).
    pub mask: u8,
    /// The extent is a header phi the title can narrow (a closer hit). The title's walks all
    /// carry it so, the occlusion walks too (they leave on the first accepted hit as well).
    pub narrows: bool,
    /// A texture read in the loop steers it ([`textures_steer`]: an alpha test), so its hit
    /// code may turn triangles down; reads that only fetch a hit's attributes do not count.
    pub textures: bool,
    /// What a texture read reaches that steers the walk ([`textures_steer_why`]).
    pub steer: Option<String>,
}

/// What the recognition says of one node test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found {
    /// A 64-bit walk the rewrite takes.
    Walk(Walk),
    /// A 64-bit node test left emulated, and why.
    Not(&'static str),
    /// The 32-bit form (descriptor bases), and its shape: RT-3.
    Narrow(Narrow),
}

/// The shapes of the 32-bit form's node tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Narrow {
    /// The node is an SGPR's (`v_mov_b32 v, s`): the wave walks one node at a time, each lane
    /// testing its own ray (the TLAS walks).
    Wave,
    /// A lane's own node, in a loop inside a wave walk's loop (the BLAS walk of the instance the
    /// wave visits; its base in the descriptor, an SGPR).
    LaneInWave,
    /// A lane's own node elsewhere.
    Lane,
    /// In no loop.
    NoLoop,
}

pub const NO_LOOP: &str = "a node test in no loop";
pub const SEVERAL: &str = "several node tests in one loop";
pub const POINTER: &str = "a pointer not (base << 5) + node";
pub const NODE: &str = "a node pointer not from the loop header";
pub const BASE: &str = "a base not from the loop header";
pub const BASE_HIGH: &str = "a base with a high dword";
pub const RAY: &str = "a ray not from the loop's entry";
pub const EXITS: &str = "not one way out of the loop";
pub const ENDS: &str = "a loop that ends the program inside";
pub const LATCH: &str = "a back edge not behind the way out";

/// The node tests of `p`, by site (block, instruction), with what the rewrite can do there.
pub fn find(p: &Program) -> Vec<((usize, usize), Found)> {
    find_in(p, None)
}

/// [`find`], with the program's per-lane form: a value written under a lane guard keeps the
/// old one in the lanes outside it (the forms of `ir::without_skips`, where the title's stack pop
/// is such a write), which the node pointer is then traced through.
pub fn find_in(p: &Program, st: Option<&crate::structure::Structured>) -> Vec<((usize, usize), Found)> {
    let mut sites = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => sites.push(((b, i), true)),
                "image_bvh_intersect_ray" => sites.push(((b, i), false)),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    if sites.is_empty() {
        return out;
    }
    let ls = loops(p);
    let defs = defs(p);
    for &(site, wide) in &sites {
        if !wide {
            out.push((site, Found::Narrow(narrow(p, &ls, &defs, &sites, site))));
            continue;
        }
        // The innermost loop holding it: the one with the fewest blocks.
        let Some(l) = ls
            .iter()
            .filter(|l| l.inside[site.0])
            .min_by_key(|l| l.inside.iter().filter(|&&x| x).count())
        else {
            out.push((site, Found::Not(NO_LOOP)));
            continue;
        };
        let others = sites.iter().filter(|(s, _)| *s != site && l.inside[s.0]).count();
        let found = if others > 0 {
            Found::Not(SEVERAL)
        } else {
            match walk(p, l, &defs, site, st) {
                Ok(w) => Found::Walk(w),
                Err(why) => Found::Not(why),
            }
        };
        out.push((site, found));
    }
    out
}

/// The innermost loop holding block `b`: the one with the fewest blocks.
fn innermost(ls: &[Loop], b: usize) -> Option<&Loop> {
    ls.iter().filter(|l| l.inside[b]).min_by_key(|l| l.inside.iter().filter(|&&x| x).count())
}

/// Whether the 32-bit test at `site` walks a node of the wave (its pointer an SGPR's, moved).
fn wave_node(p: &Program, defs: &HashMap<Value, Def>, site: (usize, usize)) -> bool {
    let inst = &p.blocks[site.0].insts[site.1];
    let Fields::Image { addr, .. } = &inst.fields else { return false };
    let Some(&Operand::Vector { reg, .. }) = addr.first() else { return false };
    let Some(v) = read_v(inst, reg) else { return false };
    match defs.get(&v) {
        Some(&Def::Inst(b, i)) => {
            let def = &p.blocks[b].insts[i];
            def.name() == "v_mov_b32"
                && matches!(&def.fields, Fields::Valu(x) if matches!(x.src.first(), Some(Operand::Scalar { code, .. }) if *code < ir::VCC))
        }
        _ => false,
    }
}

/// The shape of the 32-bit test at `site` ([`Narrow`]); `sites` are all the program's tests (and
/// whether each is the 64-bit form).
fn narrow(p: &Program, ls: &[Loop], defs: &HashMap<Value, Def>, sites: &[((usize, usize), bool)], site: (usize, usize)) -> Narrow {
    let Some(l) = innermost(ls, site.0) else { return Narrow::NoLoop };
    if wave_node(p, defs, site) {
        return Narrow::Wave;
    }
    let size = |l: &Loop| l.inside.iter().filter(|&&x| x).count();
    let in_wave = sites.iter().any(|&(s, wide)| {
        !wide
            && s != site
            && wave_node(p, defs, s)
            && innermost(ls, s.0).is_some_and(|o| size(o) > size(l) && l.inside.iter().zip(&o.inside).all(|(&a, &b)| !a || b))
    });
    if in_wave { Narrow::LaneInWave } else { Narrow::Lane }
}

/// The value one VGPR operand reads at `inst`.
fn read_v(inst: &ir::Inst, reg: u8) -> Option<Value> {
    inst.read(Reg::V(reg))
}

/// The VGPRs of the node test's address operands, in order.
fn address_regs(inst: &ir::Inst) -> Option<Vec<u8>> {
    let Fields::Image { addr, .. } = &inst.fields else { return None };
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        } else {
            return None;
        }
    }
    (regs.len() == 12).then_some(regs)
}

/// The header phis `v` is, through phis, `v_cndmask_b32` and `v_mov_b32` inside the loop. Values
/// made elsewhere (a pop, a load, a value from before the loop) end the search there.
fn header_phis(p: &Program, l: &Loop, defs: &HashMap<Value, Def>, v: Value, st: Option<&crate::structure::Structured>) -> Vec<usize> {
    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut work = vec![v];
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 4096 {
            continue;
        }
        match defs.get(&v) {
            Some(&Def::Phi(b, k)) if b == l.header => {
                if !found.contains(&k) {
                    found.push(k);
                }
            }
            Some(&Def::Phi(b, k)) if l.inside[b] => work.extend(p.blocks[b].phis[k].args.iter().copied()),
            Some(&Def::Inst(b, i)) if l.inside[b] => {
                let inst = &p.blocks[b].insts[i];
                // A VGPR write keeps the old value in lanes outside EXEC: where the IR has a
                // skip left out (`ir::without_skips`), the pop of the title's stack is such a
                // write, and the lanes that do not pop keep the header's node.
                // (Only the old value: not a source the instruction computes from.)
                if let Some(&(reg @ Reg::V(_), _)) = inst.writes.iter().find(|w| w.1 == v)
                    && (!ir::operand_reads(p, inst).contains(&reg) || st.is_some_and(|st| st.guards[b][i].is_some()))
                {
                    work.extend(inst.read(reg));
                }
                match inst.name() {
                    "v_cndmask_b32" | "v_mov_b32" => {
                        // The selected or moved values; not EXEC, not the lane mask.
                        let Fields::Valu(valu) = &inst.fields else { continue };
                        let take = if inst.name() == "v_mov_b32" { 1 } else { 2 };
                        for src in valu.src.iter().take(take) {
                            match *src {
                                Operand::Vector { reg, .. } => work.extend(read_v(inst, reg)),
                                Operand::Scalar { code, .. } if code != EXEC => {
                                    work.extend(inst.read(Reg::S(code)))
                                }
                                _ => {}
                            }
                        }
                    }
                    // A scalar copy (the 32-bit form's descriptor dword and node).
                    "s_mov_b32" => {
                        if let Fields::Sop { src, .. } = &inst.fields
                            && let Some(Operand::Scalar { code, .. }) = src.first()
                            && *code != EXEC
                        {
                            work.extend(inst.read(Reg::S(*code)));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    found
}

/// The 32-bit form's walk: the wave's TLAS loop (one node an SGPR holds, a lane mask SGPR of the
/// lanes that want it) and a lane's BLAS loop inside it (EXP-0034).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveWalk {
    /// The TLAS loop's header, its node test, and the header phis of the wave's node, the lane
    /// mask and the structure base (256-byte units, the descriptor's dword 0).
    pub header: usize,
    pub test: (usize, usize),
    pub node: usize,
    pub lanes: usize,
    pub base: usize,
    /// Extent, origin x y z, direction x y z at the TLAS test.
    pub ray: [RayAt; 7],
    /// The blocks leaving the TLAS loop (scalar branches on the wave's next node), each with its
    /// successor inside the loop.
    pub exits: Vec<usize>,
    pub exit_stays: Vec<(usize, usize)>,
    /// The BLAS loop: header, node test, the header phi of the lane's node, its way out and that
    /// block's successor inside it, and the back edge's index among the header's predecessors.
    pub blas_header: usize,
    pub blas_test: (usize, usize),
    pub blas_node: usize,
    pub blas_exiting: usize,
    pub blas_stay: usize,
    pub blas_back: usize,
    /// The BLAS loop's header phi of the BLAS test's extent, where the title narrows it there.
    pub blas_extent: Option<usize>,
    /// The BLAS test's descriptor dword 0 (the BLAS base in 256-byte units) as the test reads it.
    pub blas_base: Value,
}

pub const WAVE_NODE: &str = "a wave node not from the TLAS loop's header";
pub const WAVE_LANES: &str = "no lane mask in the TLAS loop's header";
pub const WAVE_BASE: &str = "a TLAS base not from the loop's header";
pub const WAVE_BLAS: &str = "not one lane BLAS loop in the TLAS loop";
pub const WAVE_BLAS_NODE: &str = "a BLAS node not from its loop's header";
pub const WAVE_BLAS_BASE: &str = "a BLAS base made in the BLAS loop";
pub const WAVE_BLAS_EXIT: &str = "not one way out of the BLAS loop";

/// The SGPR (and its value) the descriptor operand of a node test names as dword 0.
fn descriptor_word0(inst: &ir::Inst) -> Option<(u8, Value)> {
    let Fields::Image { rsrc: Operand::Scalar { code, .. }, .. } = &inst.fields else { return None };
    Some((*code, inst.read(Reg::S(*code))?))
}

/// The wave walk whose TLAS test is at `site` (a [`Narrow::Wave`] test), with its BLAS loop.
pub fn wave_walk(p: &Program, site: (usize, usize)) -> Result<WaveWalk, &'static str> {
    let ls = loops(p);
    let defs = defs(p);
    let l1 = innermost(&ls, site.0).ok_or(NO_LOOP)?;
    let header = &p.blocks[l1.header];
    let own = |l: &Loop, phis: &[usize], reg: Reg| phis.iter().copied().find(|&k| p.blocks[l.header].phis[k].reg == reg);
    let inst = &p.blocks[site.0].insts[site.1];
    // The wave's node: `v_mov_b32 v, sN` of the header's sN.
    let Fields::Image { addr, .. } = &inst.fields else { return Err(POINTER) };
    let Some(&Operand::Vector { reg: node_v, .. }) = addr.first() else { return Err(POINTER) };
    let node_value = read_v(inst, node_v).ok_or(WAVE_NODE)?;
    let mov = inst_of(p, l1, &defs, node_value).ok_or(WAVE_NODE)?;
    let Fields::Valu(mv) = &mov.fields else { return Err(WAVE_NODE) };
    let Some(&Operand::Scalar { code: node_s, .. }) = mv.src.first() else { return Err(WAVE_NODE) };
    let node_from = mov.read(Reg::S(node_s)).ok_or(WAVE_NODE)?;
    let node = own(l1, &header_phis(p, l1, &defs, node_from, None), Reg::S(node_s)).ok_or(WAVE_NODE)?;
    // The base: the descriptor's dword 0, a copy of a header SGPR.
    let (_, word0) = descriptor_word0(inst).ok_or(WAVE_BASE)?;
    let base_phis = header_phis(p, l1, &defs, word0, None);
    let [base] = base_phis[..] else { return Err(WAVE_BASE) };
    // The lane mask: a header SGPR the header block ANDs with a lane's bit (`v_and_b32 v, sM, v`).
    let mut lanes = None;
    for i in &header.insts {
        if i.name() != "v_and_b32" {
            continue;
        }
        let Fields::Valu(x) = &i.fields else { continue };
        if let Some(&Operand::Scalar { code, .. }) = x.src.first()
            && let Some(v) = i.read(Reg::S(code))
            && let Some(k) = header.phis.iter().position(|ph| ph.value == v)
            && k != node
            && k != base
        {
            lanes = Some(k);
            break;
        }
    }
    let lanes = lanes.ok_or(WAVE_LANES)?;
    let regs: Vec<u8> = {
        let mut r = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                r.extend((0..dwords).map(|k| reg + k));
            }
        }
        r
    };
    if regs.len() != 11 {
        return Err(POINTER);
    }
    let mut ray = [RayAt::Before(Value(0)); 7];
    for (k, at) in ray.iter_mut().enumerate() {
        let v = read_v(inst, regs[1 + k]).ok_or(RAY)?;
        let phis = header_phis(p, l1, &defs, v, None);
        *at = match own(l1, &phis, Reg::V(regs[1 + k])) {
            Some(k) => RayAt::Phi(k),
            None if phis.is_empty() && before(l1, &defs, v) => RayAt::Before(v),
            None => return Err(RAY),
        };
    }
    let exits: Vec<usize> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, blk)| l1.inside[*b] && blk.exit.successors().iter().any(|&s| !l1.inside[s]))
        .map(|(b, _)| b)
        .collect();
    // The BLAS loop: the one 32-bit test with a lane's node in a loop inside this one.
    let mut blas = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| l1.inside[*b]) {
        for (i, x) in blk.insts.iter().enumerate() {
            if x.name() == "image_bvh_intersect_ray" && (b, i) != site && !wave_node(p, &defs, (b, i)) {
                blas.push((b, i));
            }
        }
    }
    let [blas_test] = blas[..] else { return Err(WAVE_BLAS) };
    let l2 = innermost(&ls, blas_test.0).filter(|l| l.header != l1.header).ok_or(WAVE_BLAS)?;
    let bt = &p.blocks[blas_test.0].insts[blas_test.1];
    let Fields::Image { addr: baddr, .. } = &bt.fields else { return Err(WAVE_BLAS) };
    let Some(&Operand::Vector { reg: bnode_v, .. }) = baddr.first() else { return Err(WAVE_BLAS_NODE) };
    let bnode = read_v(bt, bnode_v).ok_or(WAVE_BLAS_NODE)?;
    let blas_node = own(l2, &header_phis(p, l2, &defs, bnode, None), Reg::V(bnode_v)).ok_or(WAVE_BLAS_NODE)?;
    let (_, bword0) = descriptor_word0(bt).ok_or(WAVE_BLAS_BASE)?;
    // The BLAS base is the instance's: made before the BLAS loop (through scalar copies in it).
    if !header_phis(p, l2, &defs, bword0, None).is_empty() {
        return Err(WAVE_BLAS_BASE);
    }
    let blas_base = bword0;
    let out2: Vec<usize> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, blk)| l2.inside[*b] && blk.exit.successors().iter().any(|&s| !l2.inside[s]))
        .map(|(b, _)| b)
        .collect();
    let [blas_exiting] = out2[..] else { return Err(WAVE_BLAS_EXIT) };
    let Exit::Branch { taken, not_taken } = p.blocks[blas_exiting].exit else { return Err(WAVE_BLAS_EXIT) };
    let blas_stay = match (l2.inside[taken], l2.inside[not_taken]) {
        (true, false) => taken,
        (false, true) => not_taken,
        _ => return Err(WAVE_BLAS_EXIT),
    };
    let [q] = l2.latches[..] else { return Err(WAVE_BLAS_EXIT) };
    if !(q == blas_exiting || (q == blas_stay && p.blocks[q].preds == [blas_exiting])) {
        return Err(WAVE_BLAS_EXIT);
    }
    let blas_back = p.blocks[l2.header].preds.iter().position(|&x| x == q).ok_or(WAVE_BLAS_EXIT)?;
    let mut exit_stays = Vec::new();
    for &b in &exits {
        let Exit::Branch { taken, not_taken } = p.blocks[b].exit else { return Err(EXITS) };
        match (l1.inside[taken], l1.inside[not_taken]) {
            (true, false) => exit_stays.push((b, taken)),
            (false, true) => exit_stays.push((b, not_taken)),
            _ => return Err(EXITS),
        }
    }
    // The extent the BLAS test reads: a BLAS-loop header phi of its own register where narrowed.
    let blas_extent = match baddr.get(1) {
        Some(&Operand::Vector { reg, .. }) => read_v(bt, reg)
            .and_then(|v| own(l2, &header_phis(p, l2, &defs, v, None), Reg::V(reg))),
        _ => None,
    };
    if let Some(e) = blas_extent {
        let arg = p.blocks[l2.header].phis[e].args[blas_back];
        if matches!(defs.get(&arg), Some(&Def::Phi(b, _)) | Some(&Def::Inst(b, _)) if b == q && q != blas_exiting) {
            return Err(WAVE_BLAS_EXIT);
        }
    }
    Ok(WaveWalk {
        header: l1.header,
        test: site,
        node,
        lanes,
        base,
        ray,
        exits,
        blas_header: l2.header,
        blas_test,
        blas_node,
        blas_exiting,
        blas_stay,
        blas_back,
        blas_extent,
        exit_stays,
        blas_base,
    })
}

/// Whether `v` is made outside the loop (or is a program input).
fn before(l: &Loop, defs: &HashMap<Value, Def>, v: Value) -> bool {
    match defs.get(&v) {
        Some(&Def::Phi(b, _)) | Some(&Def::Inst(b, _)) => !l.inside[b],
        None => true,
    }
}

/// The instruction that writes `v`, inside the loop.
fn inst_of<'a>(p: &'a Program, l: &Loop, defs: &HashMap<Value, Def>, v: Value) -> Option<&'a ir::Inst> {
    match defs.get(&v) {
        Some(&Def::Inst(b, i)) if l.inside[b] => Some(&p.blocks[b].insts[i]),
        _ => None,
    }
}

/// An inline integer constant operand.
fn int_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn walk(p: &Program, l: &Loop, defs: &HashMap<Value, Def>, site: (usize, usize), st: Option<&crate::structure::Structured>) -> Result<Walk, &'static str> {
    let inst = &p.blocks[site.0].insts[site.1];
    let regs = address_regs(inst).ok_or(POINTER)?;
    let lo = read_v(inst, regs[0]).ok_or(POINTER)?;
    // The pointer's low dword: `v_add_co_u32 lo, carry, shifted, N` (either order).
    let add = inst_of(p, l, defs, lo).ok_or(POINTER)?;
    if add.name() != "v_add_co_u32" {
        return Err(POINTER);
    }
    let Fields::Valu(valu) = &add.fields else { return Err(POINTER) };
    let srcs: Vec<Value> = valu
        .src
        .iter()
        .filter_map(|s| match *s {
            Operand::Vector { reg, .. } => read_v(add, reg),
            _ => None,
        })
        .collect();
    let [a, b] = srcs[..] else { return Err(POINTER) };
    let is_shift = |v: Value| {
        inst_of(p, l, defs, v).is_some_and(|i| {
            i.name() == "v_lshlrev_b64"
                && matches!(&i.fields, Fields::Valu(x) if x.src.first().and_then(int_const) == Some(5))
                && i.writes.first().is_some_and(|w| w.1 == v)
        })
    };
    let (shifted, node) = if is_shift(a) {
        (a, b)
    } else if is_shift(b) {
        (b, a)
    } else {
        return Err(POINTER);
    };
    let shift = inst_of(p, l, defs, shifted).ok_or(POINTER)?;
    let Fields::Valu(sv) = &shift.fields else { return Err(POINTER) };
    let Some(Operand::Vector { reg: base_reg, .. }) = sv.src.get(1).copied() else { return Err(POINTER) };
    let base_lo = read_v(shift, base_reg).ok_or(POINTER)?;
    let base_hi = read_v(shift, base_reg + 1).ok_or(POINTER)?;
    // The base's high dword is 0 (a `v_mov_b32 x, 0` in the loop, or a zero from before it).
    let zero = inst_of(p, l, defs, base_hi).is_some_and(|i| {
        i.name() == "v_mov_b32" && matches!(&i.fields, Fields::Valu(x) if x.src.first().and_then(int_const) == Some(0))
    });
    if !zero {
        return Err(BASE_HIGH);
    }
    // The high dword: `v_add_co_ci_u32 hi, carry, 0, shifted_hi, carry`.
    let hi = read_v(inst, regs[1]).ok_or(POINTER)?;
    let add_hi = inst_of(p, l, defs, hi).ok_or(POINTER)?;
    if add_hi.name() != "v_add_co_ci_u32"
        || !matches!(&add_hi.fields, Fields::Valu(x) if x.src.first().and_then(int_const) == Some(0))
    {
        return Err(POINTER);
    }
    let node_phis = header_phis(p, l, defs, node, st);
    // The header phi of the operand's own register, which the iteration's other values only
    // stand in for on the lanes that pop or restart (the title's stack, its parent table: under
    // the injection a lane has a node, so it does neither).
    let header = &p.blocks[l.header];
    let own = |phis: &[usize], reg: Reg| phis.iter().copied().find(|&k| header.phis[k].reg == reg);
    let reg_of = |i: &ir::Inst, v: Value| i.reads.iter().find(|r| r.1 == v).map(|r| r.0);
    let node_reg = reg_of(add, node).ok_or(NODE)?;
    let node = own(&node_phis, node_reg).ok_or(NODE)?;
    let base_phis = header_phis(p, l, defs, base_lo, st);
    let base = own(&base_phis, Reg::V(base_reg)).ok_or(BASE)?;
    let mut ray = [RayAt::Before(Value(0)); 7];
    for (k, at) in ray.iter_mut().enumerate() {
        let v = read_v(inst, regs[2 + k]).ok_or(RAY)?;
        let phis = header_phis(p, l, defs, v, st);
        *at = match own(&phis, Reg::V(regs[2 + k])) {
            Some(k) => RayAt::Phi(k),
            None if phis.is_empty() && before(l, defs, v) => RayAt::Before(v),
            None => return Err(RAY),
        };
    }
    // One way out, by a lane branch whose other way stays in the loop.
    let mut exiting = Vec::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| l.inside[*b]) {
        match block.exit {
            Exit::End | Exit::Indirect => return Err(ENDS),
            _ => {}
        }
        if block.exit.successors().iter().any(|&s| !l.inside[s]) {
            exiting.push(b);
        }
    }
    let [exiting] = exiting[..] else { return Err(EXITS) };
    let Exit::Branch { taken, not_taken } = p.blocks[exiting].exit else { return Err(EXITS) };
    let stay = match (l.inside[taken], l.inside[not_taken]) {
        (true, false) => taken,
        (false, true) => not_taken,
        _ => return Err(EXITS),
    };
    // One back edge, from the way out or from a block only it leads to; what it brings of the
    // node, the base and the extent is made at or before the way out.
    let [q] = l.latches[..] else { return Err(LATCH) };
    if !(q == exiting || (q == stay && p.blocks[q].preds == [exiting])) {
        return Err(LATCH);
    }
    let header = &p.blocks[l.header];
    let back = header.preds.iter().position(|&x| x == q).ok_or(LATCH)?;
    let mut carried = vec![node, base];
    if let RayAt::Phi(e) = ray[0] {
        carried.push(e);
    }
    for k in carried {
        let made_in_latch = match defs.get(&header.phis[k].args[back]) {
            Some(&Def::Phi(b, _)) | Some(&Def::Inst(b, _)) => b == q && q != exiting,
            None => false,
        };
        if made_in_latch {
            return Err(LATCH);
        }
    }
    let narrows = matches!(ray[0], RayAt::Phi(_));
    // Texture reads that steer the walk (an alpha test), not those that only fetch what the
    // title keeps of a hit ([`textures_steer`]).
    let mut carried_values = vec![header.phis[node].args[back], header.phis[base].args[back]];
    if let RayAt::Phi(e) = ray[0] {
        carried_values.push(header.phis[e].args[back]);
    }
    let steer = textures_steer_why(p, l, &carried_values);
    let textures = steer.is_some();
    Ok(Walk {
        header: l.header,
        test: site,
        node,
        base,
        ray,
        exiting,
        stay,
        back,
        mask: mask(p, l, defs),
        narrows,
        textures,
        steer,
    })
}


/// Whether a texture read in loop `l` (an `image_*` other than the node test) can steer the
/// walk: its result reaches, through the loop's instructions and phis, a scalar register (a lane
/// mask, EXEC, VCC, SCC: every branch of the form), a store, or `carried` (what the back edge
/// brings of the node, the base and the extent). Texture reads that reach none of those only
/// make values the title keeps of a hit (its attributes): the walk takes the same nodes and the
/// same hits whatever they read, so for the opaque path such a loop is as one without them.
pub fn textures_steer(p: &Program, l: &Loop, carried: &[Value]) -> bool {
    textures_steer_why(p, l, carried).is_some()
}

/// [`textures_steer`], with what the texture values reach first (for the census and the tests).
pub fn textures_steer_why(p: &Program, l: &Loop, carried: &[Value]) -> Option<String> {
    let inside = || p.blocks.iter().enumerate().filter(|(b, _)| l.inside[*b]).map(|(_, x)| x);
    let source = |i: &ir::Inst| i.name().starts_with("image_") && !i.name().contains("_bvh");
    if !inside().any(|block| block.insts.iter().any(source)) {
        return None;
    }
    let mut tainted = std::collections::HashSet::new();
    loop {
        let before = tainted.len();
        for block in inside() {
            for phi in &block.phis {
                if phi.args.iter().any(|a| tainted.contains(a)) {
                    tainted.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if source(inst) || inst.reads.iter().any(|(_, v)| tainted.contains(v)) {
                    for &(_, v) in &inst.writes {
                        tainted.insert(v);
                    }
                }
            }
        }
        if tainted.len() == before {
            break;
        }
    }
    let scalar = |r: &Reg| !matches!(r, Reg::V(_));
    for block in inside() {
        if block.phis.iter().any(|phi| scalar(&phi.reg) && tainted.contains(&phi.value)) {
            return Some("a scalar phi".to_string());
        }
        for inst in &block.insts {
            let n = inst.name();
            let reads_tainted = inst.reads.iter().any(|(_, v)| tainted.contains(v));
            let store = n.contains("store") || n.starts_with("ds_") || n.contains("atomic");
            if inst.writes.iter().any(|(r, v)| scalar(r) && tainted.contains(v)) || (store && reads_tainted) {
                return Some(format!("{n} ({})", if store { "a store" } else { "a scalar register" }));
            }
        }
    }
    carried.iter().any(|v| tainted.contains(v)).then(|| "the node, base or extent the back edge brings".to_string())
}

/// (Offline, for the census) The instructions in loop `l` that read an instance node's dword 12
/// (the mask in bits 24-31) or what is made of it, each with its operands: constants, or where
/// a register's value comes from (an instruction's name, in the loop or before it).
pub fn mask_tests(p: &Program, l: &Loop) -> Vec<String> {
    let defs = defs(p);
    let mut d12 = std::collections::HashSet::new();
    for block in p.blocks.iter().enumerate().filter(|(b, _)| l.inside[*b]).map(|(_, x)| x) {
        for inst in &block.insts {
            if inst.name() != "global_load_dwordx4" {
                continue;
            }
            let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), offset, .. } = inst.fields else { continue };
            let Some(addr) = read_v(inst, reg) else { continue };
            let or48 = offset == 48
                || inst_of(p, l, &defs, addr).is_some_and(|a| {
                    a.name() == "v_or_b32" && matches!(&a.fields, Fields::Valu(x) if x.src.first().and_then(int_const) == Some(48))
                });
            if or48 && let Some(&(_, v)) = inst.writes.first() {
                d12.insert(v);
            }
        }
    }
    if d12.is_empty() {
        // No such load: the loads the loop makes instead (name, offset).
        return p
            .blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| l.inside[*b])
            .flat_map(|(b, x)| x.insts.iter().map(move |i| (b, i)))
            .filter(|(_, i)| i.name().contains("load"))
            .map(|(b, i)| match &i.fields {
                Fields::Flat { offset, .. } => format!("no dword 12 load; B{b} {} offset {offset}", i.name()),
                _ => format!("no dword 12 load; B{b} {}", i.name()),
            })
            .collect();
    }
    // What is made of it (two steps: the shift or the and, then the test).
    let mut out = Vec::new();
    for round in 0..2 {
        let mut more = Vec::new();
        for block in p.blocks.iter().enumerate().filter(|(b, _)| l.inside[*b]).map(|(_, x)| x) {
            for inst in &block.insts {
                if !inst.reads.iter().any(|(_, v)| d12.contains(v)) {
                    continue;
                }
                let operands: Vec<String> = match &inst.fields {
                    Fields::Valu(x) => x
                        .src
                        .iter()
                        .map(|s| match int_const(s) {
                            Some(k) => format!("{k:#x}"),
                            None => {
                                let v = match *s {
                                    Operand::Vector { reg, .. } => read_v(inst, reg),
                                    _ => inst.reads.iter().find(|(r, _)| !matches!(r, Reg::V(_))).map(|r| r.1),
                                };
                                match v {
                                    Some(v) if d12.contains(&v) => "d12".to_string(),
                                    Some(v) => match defs.get(&v) {
                                        Some(Def::Inst(b, i)) => format!("{} ({})", p.blocks[*b].insts[*i].name(), if l.inside[*b] { "in the loop" } else { "before" }),
                                        Some(Def::Phi(b, _)) => format!("phi ({})", if l.inside[*b] { "in the loop" } else { "before" }),
                                        None => "?".to_string(),
                                    },
                                    None => "?".to_string(),
                                }
                            }
                        })
                        .collect(),
                    _ => vec!["(not a VALU)".to_string()],
                };
                out.push(format!("{round}: {} [{}]", inst.name(), operands.join(", ")));
                if round == 0 {
                    more.extend(inst.writes.iter().filter(|(r, _)| matches!(r, Reg::V(_))).map(|w| w.1));
                }
            }
        }
        d12.extend(more);
    }
    out
}

/// The instance mask the title's own test in loop `l` can accept: the bits of an instance
/// node's dword 12 (mask in bits 24-31) a shift right by 24 or more keeps
/// (`v_lshrrev_b32 x, k, d12`), or a constant AND keeps (`v_and_b32 x, M << 24, d12`), or a
/// one-bit field takes (`v_bfe_u32 x, d12, 24 + j, 1`), ORed together (a superset is safe: the
/// title's test still rejects the rest); 0xff when no such test is seen. Dword 12 is the first
/// of four dwords loaded from a node address `| 48`.
pub fn mask(p: &Program, l: &Loop, defs: &HashMap<Value, Def>) -> u8 {
    // The values loaded as a node's dword 12, and what phis carry them.
    let mut d12 = std::collections::HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| l.inside[*b]) {
        for inst in &block.insts {
            if inst.name() != "global_load_dwordx4" {
                continue;
            }
            let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), offset, .. } = inst.fields else { continue };
            let Some(addr) = read_v(inst, reg) else { continue };
            let or48 = offset == 48
                || inst_of(p, l, defs, addr).is_some_and(|a| {
                    a.name() == "v_or_b32"
                        && matches!(&a.fields, Fields::Valu(x) if x.src.first().and_then(int_const) == Some(48))
                });
            if or48 && let Some(&(_, v)) = inst.writes.first() {
                d12.insert(v);
            }
        }
        let _ = b;
    }
    // Phis that join such a value with others carry it.
    for _ in 0..8 {
        let mut more = Vec::new();
        for block in p.blocks.iter() {
            for phi in &block.phis {
                if !d12.contains(&phi.value) && phi.args.iter().any(|a| d12.contains(a)) {
                    more.push(phi.value);
                }
            }
        }
        if more.is_empty() {
            break;
        }
        d12.extend(more);
    }
    let mut bits = 0u32;
    let mut seen = false;
    for block in p.blocks.iter().enumerate().filter(|(b, _)| l.inside[*b]).map(|(_, x)| x) {
        for inst in &block.insts {
            let Fields::Valu(x) = &inst.fields else { continue };
            let reads_d12 = |op: &Operand| matches!(*op, Operand::Vector { reg, .. } if read_v(inst, reg).is_some_and(|v| d12.contains(&v)));
            if !x.src.iter().any(reads_d12) {
                continue;
            }
            // A test of dword 12 against another register (a mask the code computes or loads):
            // the title may accept any bit, so the hardware mask stays 0xff. (Moves and selects
            // only carry the value.)
            let other = x.src.iter().any(|s| match s {
                Operand::Vector { .. } => !reads_d12(s),
                Operand::Scalar { code, .. } => *code != EXEC && *code != ir::VCC && *code != ir::VCC + 1,
                _ => false,
            });
            if other && !matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32") {
                return 0xff;
            }
            match inst.name() {
                "v_lshrrev_b32" if x.src.len() == 2 && reads_d12(&x.src[1]) => {
                    if let Some(k @ 24..=31) = int_const(&x.src[0]) {
                        bits |= 0xff << (k - 24);
                        seen = true;
                    }
                }
                "v_and_b32" if x.src.len() == 2 => {
                    for (c, v) in [(0, 1), (1, 0)] {
                        if reads_d12(&x.src[v])
                            && let Some(m) = int_const(&x.src[c])
                            && m & 0x00ff_ffff == 0
                            && m != 0
                        {
                            bits |= m >> 24;
                            seen = true;
                        }
                    }
                }
                "v_bfe_u32" if x.src.len() == 3 && reads_d12(&x.src[0]) => {
                    if let (Some(at @ 24..=31), Some(w)) = (int_const(&x.src[1]), int_const(&x.src[2])) {
                        bits |= ((1u32 << w.min(8)) - 1) << (at - 24);
                        seen = true;
                    }
                }
                _ => {}
            }
        }
    }
    if seen && bits & 0xff != 0 { (bits & 0xff) as u8 } else { 0xff }
}

/// The run's tally of what the recognition found in the programs translated with
/// `VICTORY_HWRT=1`: programs with a node test (64-bit, 32-bit), and 64-bit loops rewritten or
/// not, by reason.
#[derive(Debug, Default, Clone)]
pub struct Census {
    pub programs: u32,
    pub wide_programs: u32,
    pub narrow_programs: u32,
    pub rewritten: u32,
    /// Of those, with an instance mask recovered from the title's own test (else 0xff).
    pub masked: u32,
    /// Of those, the ones the opaque path takes (`VICTORY_HWRT_OPAQUE=1`): narrowing, no texture
    /// reads in the loop.
    pub plain: u32,
    /// Node tests of the 32-bit form, by shape (RT-3).
    pub narrow: BTreeMap<Narrow, u32>,
    /// The 32-bit form's wave walks rewritten (RT-3).
    pub waves: u32,
    pub not: BTreeMap<&'static str, u32>,
}

impl Census {
    /// Adds what [`find`] found in one program; `refused` is a reason the lowering gave for a
    /// walk it could not rewrite after all, by header.
    pub fn add(&mut self, found: &[((usize, usize), Found)], refused: &HashMap<usize, &'static str>) {
        if found.is_empty() {
            return;
        }
        self.programs += 1;
        let wide = found.iter().any(|f| !matches!(f.1, Found::Narrow(_)));
        self.wide_programs += u32::from(wide);
        self.narrow_programs += u32::from(found.iter().any(|f| matches!(f.1, Found::Narrow(_))));
        for (_, f) in found {
            match f {
                Found::Walk(w) => match refused.get(&w.header) {
                    Some(why) => *self.not.entry(why).or_default() += 1,
                    None => {
                        self.rewritten += 1;
                        self.masked += u32::from(w.mask != 0xff);
                        self.plain += u32::from(w.narrows && !w.textures);
                    }
                },
                Found::Not(why) => *self.not.entry(why).or_default() += 1,
                Found::Narrow(form) => *self.narrow.entry(*form).or_default() += 1,
            }
        }
    }

    /// The census line.
    pub fn line(&self) -> String {
        let not: Vec<String> = self.not.iter().map(|(why, n)| format!("{n} {why}")).collect();
        format!(
            "hwrt census: {} programs with node tests ({} with the 64-bit form, {} with the 32-bit form); 64-bit walk loops rewritten {} ({} with the title's instance mask), not rewritten: {}; 32-bit wave walks rewritten {}; 32-bit node tests (RT-3): {} ({} the wave's node, {} a lane's inside a wave walk, {} a lane's elsewhere, {} in no loop)",
            self.programs,
            self.wide_programs,
            self.narrow_programs,
            self.rewritten,
            self.masked,
            if not.is_empty() { "none".to_string() } else { not.join(", ") },
            self.waves,
            self.narrow.values().sum::<u32>(),
            self.narrow.get(&Narrow::Wave).copied().unwrap_or(0),
            self.narrow.get(&Narrow::LaneInWave).copied().unwrap_or(0),
            self.narrow.get(&Narrow::Lane).copied().unwrap_or(0),
            self.narrow.get(&Narrow::NoLoop).copied().unwrap_or(0),
        ) + &format!("; rewritten loops the opaque path takes (narrowing, no texture reads; with VICTORY_HWRT_OPAQUE=1): {}", self.plain)
    }
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// Counts one translated program into the run's census and returns the line.
pub fn census(found: &[((usize, usize), Found)], refused: &HashMap<usize, &'static str>, waves: u32) -> String {
    let mut c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = c.get_or_insert_with(Census::default);
    c.add(found, refused);
    c.waves += waves;
    c.line()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

    /// The shapes of synthetic walk loops ([`walk_program`]).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Form {
        /// The title's: the way out branches to a block that sets EXEC and falls into the header.
        Title,
        /// The way out sets EXEC and branches to the header itself (`s_cbranch_execnz`).
        Direct,
        /// The title's, without the extent narrowed in the loop.
        Fixed,
        /// Two node tests in the loop.
        Twice,
        /// The pointer is not `(B << 5) + N` (the base is not shifted).
        Unshifted,
    }

    /// A walk loop in the title's 64-bit form, per thread: a 64-byte record (base `B` in 256-byte
    /// units, -, node `N`, extent, origin, direction, inverse direction) loaded from the table's
    /// SRV, then a loop: `ptr = (B << 5) + N`, the node test into v28-v31, `B` replaced by dword 3
    /// of an instance's answer (a stand-in for the title's instance step), the extent narrowed to
    /// dword 0, `N` = dword 0; lanes leave when `N` is -1. The result (N, extent) is stored to
    /// the UAV.
    pub(crate) fn walk_program(form: Form) -> NativeProgram {
        let mut w = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0x3450_0086, // v_lshlrev_b32 v40, 6, v0
            0xE038_1000,
            0x8002_0A28, // buffer_load_dwordx4 v[10:13], v40, s[8:11], 0 offen
            0xE038_1010,
            0x8002_0E28, // buffer_load_dwordx4 v[14:17], v40, s[8:11], 0 offen offset:16
            0xE038_1020,
            0x8002_1228, // buffer_load_dwordx4 v[18:21], v40, s[8:11], 0 offen offset:32
            0xE030_1030,
            0x8002_1628, // buffer_load_dword v22, v40, s[8:11], 0 offen offset:48
            0xBE98_0380, // s_mov_b32 s24, 0
            0xBE99_0B81, // s_brev_b32 s25, 1
            0xBE9A_03C1, // s_mov_b32 s26, -1
            0xBE9B_03FF,
            0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            0xBE87_037E, // s_mov_b32 s7, exec_lo
            0xBE86_037E, // s_mov_b32 s6, exec_lo
        ];
        let direct = form == Form::Direct;
        if !direct {
            w.extend([
                0xBF82_0001, // s_branch header
                0x877E_0600, // latch: s_and_b32 exec_lo, s0, s6
            ]);
        }
        let header = w.len();
        w.extend([
            0xBE80_037E, // s_mov_b32 s0, exec_lo
            0x7E16_0280, // v_mov_b32 v11, 0
        ]);
        if form == Form::Unshifted {
            w.extend([0x7E30_030A, 0x7E32_030B]); // v_mov_b32 v24, v10; v_mov_b32 v25, v11
        } else {
            w.extend([0xD6FF_0018, 0x0002_1485]); // v_lshlrev_b64 v[24:25], 5, v[10:11]
        }
        let test = [
            0xD70F_6A1A,
            0x0002_1918, // v_add_co_u32 v26, vcc_lo, v24, v12
            0x5036_3280, // v_add_co_ci_u32 v27, vcc_lo, 0, v25, vcc_lo
            // image_bvh64_intersect_ray v[28:31], [v26, v27, v13, v14 .. v22], s[24:27]
            0xF19C_9F07,
            0x0006_1C1A,
            0x0F0E_0D1B,
            0x1312_1110,
            0x0016_1514,
        ];
        w.extend(test);
        if form == Form::Twice {
            w.extend(test);
        }
        w.extend([
            0x7D84_38C1, // v_cmp_eq_u32 vcc_lo, -1, v28
            0x0214_3F0A, // v_cndmask_b32 v10, v10, v31, vcc_lo
        ]);
        if form != Form::Fixed {
            w.push(0x1E1A_390D); // v_min_f32 v13, v13, v28
        }
        w.extend([
            0x7E18_031C, // v_mov_b32 v12, v28
            0x7DA4_18C1, // v_cmpx_eq_u32 exec_lo, -1, v12 (the lanes done)
            0x8A06_7E06, // s_andn2_b32 s6, s6, exec_lo
        ]);
        if direct {
            w.push(0x877E_0600); // s_and_b32 exec_lo, s0, s6
            let back = header as i32 - (w.len() as i32 + 1);
            w.push(0xBF89_0000 | (back as u32 & 0xffff)); // s_cbranch_execnz header
        } else {
            let back = header as i32 - 1 - (w.len() as i32 + 1);
            w.push(0xBF85_0000 | (back as u32 & 0xffff)); // s_cbranch_scc1 latch
        }
        w.extend([
            0xBEFE_0307, // s_mov_b32 exec_lo, s7
            0x3452_0084, // v_lshlrev_b32 v41, 4, v0
            0xE078_1000,
            0x8003_0C29, // buffer_store_dwordx4 v[12:15], v41, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ]);
        let table = |kind, at| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 48,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    fn found(form: Form) -> (Program, Vec<((usize, usize), Found)>) {
        let n = walk_program(form);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let f = find(&p);
        (p, f)
    }

    #[test]
    fn the_title_s_walk_forms_are_found() {
        for form in [Form::Title, Form::Direct, Form::Fixed] {
            let (p, f) = found(form);
            let [(site, Found::Walk(w))] = &f[..] else { panic!("{form:?}: {f:?}") };
            assert_eq!(*site, w.test);
            assert_eq!(p.blocks[site.0].insts[site.1].name(), "image_bvh64_intersect_ray");
            let header = &p.blocks[w.header];
            assert_eq!(header.phis[w.node].reg, Reg::V(12), "{form:?}");
            assert_eq!(header.phis[w.base].reg, Reg::V(10), "{form:?}");
            assert_eq!(w.narrows, form != Form::Fixed, "{form:?}");
            // The ray as it enters: the extent a phi where it narrows, the rest from before.
            match (form, w.ray[0]) {
                (Form::Fixed, RayAt::Before(_)) => {}
                (_, RayAt::Phi(k)) => assert_eq!(header.phis[k].reg, Reg::V(13)),
                other => panic!("{other:?}"),
            }
            assert!(w.ray[1..].iter().all(|r| matches!(r, RayAt::Before(_))), "{form:?}: {:?}", w.ray);
            // The back edge: from the way out itself, or from the block only it leads to.
            let from = header.preds[w.back];
            match form {
                Form::Direct => assert_eq!(from, w.exiting),
                _ => {
                    assert_eq!(from, w.stay);
                    assert_eq!(p.blocks[from].preds, [w.exiting]);
                }
            }
            // No instance-mask test in these: every instance is the title's to test.
            assert_eq!(w.mask, 0xff);
        }
    }

    #[test]
    fn other_shapes_stay_emulated_with_their_reason() {
        let (_, f) = found(Form::Twice);
        assert_eq!(f.len(), 2);
        assert!(f.iter().all(|(_, x)| *x == Found::Not(SEVERAL)), "{f:?}");
        let (_, f) = found(Form::Unshifted);
        assert_eq!(f.iter().map(|x| x.1.clone()).collect::<Vec<_>>(), [Found::Not(POINTER)]);
        let mut c = Census::default();
        c.add(&f, &HashMap::new());
        assert_eq!(c.rewritten, 0);
        assert!(c.line().contains("1 a pointer not (base << 5) + node"), "{}", c.line());
        let (_, f) = found(Form::Title);
        c.add(&f, &HashMap::new());
        assert_eq!((c.programs, c.rewritten), (2, 1));
    }

    #[test]
    fn a_node_test_outside_a_loop_is_no_walk() {
        // The node test once per thread, as `intersect_tests` runs it: no loop.
        let n = walk_program(Form::Title);
        let words: Vec<u32> = n.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // Up to the header, then the test and the end.
        let header = words.iter().position(|&x| x == 0xBE80_037E).unwrap();
        let mut w: Vec<u32> = words[..header - 2].to_vec();
        w.extend([0xD6FF_0018, 0x0002_1485, 0xD70F_6A1A, 0x0002_1918, 0x5036_3280]);
        w.extend([0xF19C_9F07, 0x0006_1C1A, 0x0F0E_0D1B, 0x1312_1110, 0x0016_1514, 0xBF81_0000]);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p = ir::build(&code, false, 48).expect("ir::build");
        assert_eq!(find(&p).into_iter().map(|x| x.1).collect::<Vec<_>>(), [Found::Not(NO_LOOP)]);
    }

    /// The shader book (`known-shaders.bin`: stage, hash, length, container), whole.
    pub(crate) fn book(path: &std::path::Path) -> Vec<(u8, [u8; 32], Vec<u8>)> {
        let data = std::fs::read(path).expect("the shader book");
        let mut out = Vec::new();
        let mut at = 0;
        while at + 37 <= data.len() {
            let stage = data[at];
            let hash: [u8; 32] = data[at + 1..at + 33].try_into().unwrap();
            let len = u32::from_le_bytes(data[at + 33..at + 37].try_into().unwrap()) as usize;
            let Some(container) = data.get(at + 37..at + 37 + len) else { break };
            out.push((stage, hash, container.to_vec()));
            at += 37 + len;
        }
        out
    }

    fn hex(h: &[u8]) -> String {
        h.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The compute programs of the book with a node test, with their names (16 hex digits).
    pub(crate) fn walkers(path: &std::path::Path) -> Vec<(String, crate::NativeProgram, Vec<u8>)> {
        let mut out = Vec::new();
        for (stage, hash, container) in book(path) {
            if stage != 5 {
                continue;
            }
            let Ok(c) = crate::Container::parse(&container) else { continue };
            let Some(dxil) = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC)) else { continue };
            let Ok(programs) = crate::native_programs(dxil.data) else { continue };
            for n in programs.into_iter().filter(|n| n.stage == crate::HwStage::Cs) {
                let Ok(list) = crate::gfx10::decode(&n.code) else { continue };
                if list.iter().any(|i| matches!(i.name(), Some("image_bvh64_intersect_ray" | "image_bvh_intersect_ray"))) {
                    out.push((hex(&hash[..8]), n, container.clone()));
                }
            }
        }
        out
    }

    fn dump(p: &Program, out: &mut String) {
        use std::fmt::Write;
        let ls = loops(p);
        for (b, block) in p.blocks.iter().enumerate() {
            let heads: Vec<usize> = ls.iter().filter(|l| l.inside[b]).map(|l| l.header).collect();
            let _ = writeln!(out, "B{b} @{:#x} preds {:?} loops {heads:?}", block.offset, block.preds);
            for phi in &block.phis {
                let _ = writeln!(out, "  phi {:?} %{} <- {:?}", phi.reg, phi.value.0, phi.args.iter().map(|v| v.0).collect::<Vec<_>>());
            }
            for i in &block.insts {
                let w: Vec<String> = i.writes.iter().map(|(r, v)| format!("{r:?}=%{}", v.0)).collect();
                let r: Vec<String> = i.reads.iter().map(|(r, v)| format!("{r:?}=%{}", v.0)).collect();
                let _ = writeln!(out, "  {:06x} {:<60} W[{}] R[{}]", i.machine.offset, i.machine.text(p.wave64), w.join(" "), r.join(" "));
            }
            let _ = writeln!(out, "  exit {:?}", block.exit);
        }
    }

    /// `VICTORY_HWRT_BOOK=<known-shaders.bin> VICTORY_HWRT_DUMP=<folder>`: the IR of every walker
    /// (exploration; nothing of the title's is kept in the tree).
    #[test]
    #[ignore]
    fn dump_walkers() {
        let Some(path) = std::env::var_os("VICTORY_HWRT_BOOK") else { return };
        let dir = std::path::PathBuf::from(std::env::var_os("VICTORY_HWRT_DUMP").expect("dump folder"));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, n, _) in walkers(std::path::Path::new(&path)) {
            let mut out = String::new();
            match crate::spill::build(&n) {
                Ok(p) => {
                    dump(&p, &mut out);
                    // The forms a wave64 program is tried in on a 32-lane host.
                    for (form, q) in [("deep", ir::without_skips(&p, true)), ("skips", ir::without_skips(&p, false)), ("early", ir::without_early_outs(&p))] {
                        if let Some(q) = q.filter(|_| n.wave64) {
                            let mut more = String::new();
                            dump(&q, &mut more);
                            std::fs::write(dir.join(format!("{name}.{form}.txt")), more).unwrap();
                        }
                    }
                }
                Err(e) => out = format!("ir: {e}"),
            }
            std::fs::write(dir.join(format!("{name}.txt")), out).unwrap();
        }
    }

    /// `VICTORY_HWRT_BOOK=<known-shaders.bin>`: which header phis the node operand of each 64-bit
    /// test comes from (exploration).
    #[test]
    #[ignore]
    fn book_node_sources() {
        let Some(path) = std::env::var_os("VICTORY_HWRT_BOOK") else { return };
        for (name, n, _) in walkers(std::path::Path::new(&path)) {
            let Ok(p) = crate::spill::build(&n) else { continue };
            let forms = [("plain", Some(p.clone())), ("deep", ir::without_skips(&p, true)), ("skips", ir::without_skips(&p, false)), ("early", ir::without_early_outs(&p))];
            for (form, q) in forms {
                let Some(p) = q else { continue };
                let name = format!("{name} {form}");
            let (ls, defs) = (loops(&p), defs(&p));
            let st = crate::structure::structure(&p).ok();
            for (b, block) in p.blocks.iter().enumerate() {
                for inst in block.insts.iter().filter(|i| i.name() == "image_bvh64_intersect_ray") {
                    let Some(l) = ls.iter().filter(|l| l.inside[b]).min_by_key(|l| l.inside.iter().filter(|&&x| x).count()) else { continue };
                    let regs = address_regs(inst).unwrap();
                    let lo = read_v(inst, regs[0]).unwrap();
                    let Some(add) = inst_of(&p, l, &defs, lo) else { continue };
                    let srcs: Vec<Value> = add.reads.iter().filter(|r| matches!(r.0, Reg::V(_))).map(|r| r.1).collect();
                    for s in srcs {
                        let phis: Vec<Reg> = header_phis(&p, l, &defs, s, st.as_ref()).iter().map(|&k| p.blocks[l.header].phis[k].reg).collect();
                        println!("{name} B{b}: source %{} -> {phis:?}", s.0);
                    }
                }
            }
            }
        }
    }

    /// `VICTORY_HWRT_BOOK=<known-shaders.bin>`: the census of the title's walkers, offline, one
    /// line per program and the totals.
    #[test]
    #[ignore]
    fn book_census() {
        let Some(path) = std::env::var_os("VICTORY_HWRT_BOOK") else { return };
        let mut c = Census::default();
        let mut waves = (0, 0);
        for (name, n, _) in walkers(std::path::Path::new(&path)) {
            let p = match crate::spill::build(&n) {
                Ok(p) => p,
                Err(e) => {
                    println!("{name}: ir: {e}");
                    continue;
                }
            };
            let found = find(&p);
            let what: Vec<String> = found
                .iter()
                .map(|(s, f)| match f {
                    Found::Walk(w) => format!(
                        "B{}:{} walk header B{} out B{} mask {:#04x} {}",
                        s.0,
                        s.1,
                        w.header,
                        w.exiting,
                        w.mask,
                        if w.narrows { "narrows" } else { "first-hit" }
                    ),
                    Found::Not(why) => format!("B{}:{} not: {why}", s.0, s.1),
                    Found::Narrow(Narrow::Wave) => match wave_walk(&p, *s) {
                        Ok(w) => {
                            waves.0 += 1;
                            format!("B{}:{} wave walk: TLAS B{} (exits {:?}) BLAS B{} out B{}", s.0, s.1, w.header, w.exits, w.blas_header, w.blas_exiting)
                        }
                        Err(why) => {
                            waves.1 += 1;
                            format!("B{}:{} wave walk not: {why}", s.0, s.1)
                        }
                    },
                    Found::Narrow(form) => format!("B{}:{} 32-bit {form:?}", s.0, s.1),
                })
                .collect();
            println!("{name} wave{}: {}", if n.wave64 { 64 } else { 32 }, what.join("; "));
            c.add(&found, &HashMap::new());
        }
        println!("{}", c.line());
        println!("wave walks recognised {}, not {}", waves.0, waves.1);
    }
}
