//! Device-memory fences at the ray-tracing structure builder's own waits (EXP-0110).
//!
//! The builder's threads hand work to each other through memory: a refit writes a node's
//! bounds, then counts itself in at the parent with an atomic, and the thread that comes second
//! reads both children. The console orders those accesses with its waits: `s_waitcnt_vscnt`
//! until the stores (and atomics that return nothing) are done, `s_waitcnt vmcnt` until the
//! loads and the atomics that return are. The IR leaves the waits out, so the translation used
//! to put a device-memory fence before and after every atomic of the builder's programs
//! (`super::builder_fences`). Most of those order nothing the console orders: the top-level
//! build's instance loader grows the scene bounds with 168 float min/max atomics, six in a row
//! with no wait between, and got 340 fences.
//!
//! [`at_waits`] places the fences where the console waits instead: at each wait that covers a
//! write made since the last fence on some way to it (a store or an atomic that returns nothing
//! for `vscnt`, an atomic that returns for `vmcnt`; a partial count counts as covering). Each
//! order the console keeps (a write, a wait covering it, a later access) keeps its fence; where
//! the console does not wait, it does not order either, and no fence is made.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{self, Fields, NULL, Operand};
use crate::ir::{Program, Reg};
use crate::native::NativeProgram;

/// Where the fences go: before IR instruction (block, index), or at a block's end (before its
/// exit).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Fences {
    pub before: HashSet<(usize, usize)>,
    pub at_end: HashSet<usize>,
}

/// What a wait waits for: (`vmcnt`, `vscnt`).
fn waits_for(i: &gfx10::Instruction, wave64: bool) -> Option<(bool, bool)> {
    let name = i.name()?;
    match (name, i.fields(wave64)) {
        ("s_waitcnt", Fields::Sopp { imm }) => {
            let vm = u32::from(imm & 0xF) | u32::from(imm >> 14 & 3) << 4;
            Some((vm != 63, false))
        }
        ("s_waitcnt_vscnt" | "s_waitcnt_vmcnt", Fields::Sop { dst, imm, .. }) => {
            // (a count from a register: taken as waiting)
            let by_reg = !matches!(dst, None | Some(Operand::Scalar { code: NULL, .. }));
            let waits = by_reg || imm.is_none_or(|k| k & 0x3F != 0x3F);
            Some(if name == "s_waitcnt_vscnt" { (false, waits) } else { (waits, false) })
        }
        _ => None,
    }
}

/// What an IR instruction leaves to wait for: (an atomic that returns, a store or an atomic
/// that returns nothing). Scratch is the thread's own and is not counted.
fn writes(inst: &crate::ir::Inst) -> (bool, bool) {
    let name = inst.name();
    let memory = matches!(inst.fields, Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Image { .. })
        && !name.starts_with("scratch_");
    if !memory {
        return (false, false);
    }
    if name.contains("_atomic") {
        let returns = inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_)));
        return (returns, !returns);
    }
    (false, name.contains("_store"))
}

/// The fences for `p` (built from `native`'s code) at the console's waits (module docs), or
/// `None` if the code does not decode.
pub(super) fn at_waits(p: &Program, native: &NativeProgram) -> Option<Fences> {
    let code = gfx10::decode(&native.patched_code()).ok()?;
    let waits: Vec<(usize, (bool, bool))> =
        code.iter().filter_map(|i| waits_for(i, native.wave64).map(|w| (i.offset, w))).collect();
    // each block's code: from its offset to the next block's
    let mut starts: Vec<usize> = p.blocks.iter().map(|b| b.offset).collect();
    starts.sort_unstable();
    starts.dedup();
    let end_of = |at: usize| starts.iter().copied().find(|&s| s > at).unwrap_or(usize::MAX);
    // per block: the waits before each instruction (by index; `insts.len()` = at the end)
    let n = p.blocks.len();
    let mut gaps: Vec<HashMap<usize, (bool, bool)>> = vec![HashMap::new(); n];
    for (b, block) in p.blocks.iter().enumerate() {
        let (lo, hi) = (block.offset, end_of(block.offset));
        for &(at, (vm, vs)) in waits.iter().filter(|(at, _)| (lo..hi).contains(at)) {
            let k = block.insts.iter().position(|i| i.machine.offset > at).unwrap_or(block.insts.len());
            let e = gaps[b].entry(k).or_insert((false, false));
            e.0 |= vm;
            e.1 |= vs;
        }
    }
    // (returning atomic pending, store pending) at each block's entry, to a fixed point
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![(false, false); n];
    let mut seen = vec![false; n];
    let walk = |b: usize, mut st: (bool, bool), fences: Option<&mut Fences>| -> (bool, bool) {
        let mut fences = fences;
        let block = &p.blocks[b];
        for k in 0..=block.insts.len() {
            if let Some(&(vm, vs)) = gaps[b].get(&k)
                && (vm && st.0 || vs && st.1)
            {
                st = (false, false);
                if let Some(f) = fences.as_deref_mut() {
                    if k < block.insts.len() {
                        f.before.insert((b, k));
                    } else {
                        f.at_end.insert(b);
                    }
                }
            }
            if let Some(inst) = block.insts.get(k) {
                let (r, s) = writes(inst);
                st = (st.0 || r, st.1 || s);
            }
        }
        st
    };
    let entry_of = |b: usize, out: &[(bool, bool)], seen: &[bool]| {
        p.blocks[b]
            .preds
            .iter()
            .filter(|&&q| seen[q])
            .fold((false, false), |a, &q| (a.0 || out[q].0, a.1 || out[q].1))
    };
    for _ in 0..4 * n + 4 {
        let mut changed = false;
        for &b in &order {
            let st = walk(b, entry_of(b, &out, &seen), None);
            if !seen[b] || out[b] != st {
                out[b] = st;
                seen[b] = true;
                changed = true;
            }
        }
        if !changed {
            let mut fences = Fences::default();
            for &b in &order {
                walk(b, entry_of(b, &out, &seen), Some(&mut fences));
            }
            return Some(fences);
        }
    }
    None
}
