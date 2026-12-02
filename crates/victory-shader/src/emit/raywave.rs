//! Native ray tracing of the 32-bit form (EXP-0034, RT-3): the wave's TLAS walk with a lane's
//! BLAS walk inside it ([`crate::hwrt::WaveWalk`]), driven by a waterfall over instances.
//!
//! Every lane has its own ray query; the wave visits one instance at a time:
//!
//! 1. **TLAS header** (the wave): on entry (mode INIT) the context of the walk's TLAS
//!    (`B << 8`, the same for the wave) starts each lane's query; a lane with a candidate is
//!    *pending*. Then, each turn, a lane that was offered an instance and did not go into its BLAS
//!    (the title's own mask test refused it) asks for its next candidate. The wave's node is the
//!    instance node of the smallest pending slot (`WaveActiveMin`), its lane mask the ballot of the
//!    lanes whose candidate is in it, its base the TLAS; no lane pending: the lane mask is 0 and
//!    the title's walk ends by itself.
//! 2. **BLAS header** (a lane): the candidate's triangle pointer (the linear layout).
//! 3. **BLAS node test**: the candidate's answer `(t*s, s, u*s, v*s)`.
//! 4. **BLAS way out** (a lane): commit where the title narrowed the extent, `Proceed()`; the lane
//!    stays for the next triangle only where the title stays and the next candidate is in the same
//!    instance; otherwise it leaves, pending with its next candidate (or done).
//! 5. **TLAS way out** (the wave): the wave stays while a lane is pending.
//!
//! The lane state lives in thread-private variables (internal globals): mode, pending, the TLAS
//! base, `elements`, the slot being visited, offered, went in.

use super::rayquery::{EMULATE, HW, INIT, QUERY_FLAGS, REFUSED, emitted};
use super::{Attr, Bin, Lower, Term, V, Val, Why, flags, pred};
use crate::hwrt::{RayAt, WaveWalk};

/// The thread-private state of one wave walk.
const MODE: usize = 0;
const PEND: usize = 1;
const TLAS: usize = 2;
const ELEMENTS: usize = 3;
const SLOT: usize = 4;
const OFFERED: usize = 5;
const ENTERED: usize = 6;
/// The context's table version, and the v3 leaves' first node of the BLAS being walked.
const VERSION: usize = 7;
const FIRST: usize = 8;
const VARS: usize = 9;

/// One wave walk being rewritten in this lowering.
pub(super) struct WaveRun {
    pub w: WaveWalk,
    query: V,
    vars: [V; VARS],
    /// The lane's mode as the BLAS header loaded it (for the BLAS node test).
    blas_mode: Option<V>,
    /// The constant 0 (a triangle step, for the node test).
    zero: V,
}

thread_local! {
    /// Wave walks the last lowering on this thread rewrote (for the census).
    static WAVES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Wave walks the last lowering on this thread rewrote.
pub(crate) fn take_waves() -> u32 {
    WAVES.with(std::cell::Cell::take)
}

impl<'a> Lower<'a> {
    /// The wave walks of the program, set up with their queries and variables (with the 64-bit
    /// walks, `hwrt_setup`).
    pub(super) fn hwrt_wave_setup(&mut self, sites: &[(usize, usize)]) {
        WAVES.with(|n| n.set(0));
        let p = self.x.p;
        for &site in sites {
            let w = match crate::hwrt::wave_walk(p, site) {
                Ok(w) => w,
                Err(_why) => {
                    #[cfg(test)]
                    super::rayquery::SEEN.with(|s| s.borrow_mut().push(format!("wave walk at {site:?}: {_why}")));
                    continue;
                }
            };
            let refuse = |why: &'static str| {
                #[cfg(test)]
                super::rayquery::SEEN.with(|s| s.borrow_mut().push(format!("wave walk B{}: {why}", w.header)));
                REFUSED.with(|r| r.borrow_mut().insert(w.header, why))
            };
            let header = &p.blocks[w.header];
            // The lane mask must be read as data: a join the structure keeps as per-lane booleans
            // would not see the injected one.
            let lanes = header.phis[w.lanes].value;
            if self.x.st.masks.contains_key(&lanes) {
                let atoms = self.x.st.bools.support(self.x.st.masks[&lanes]);
                if !atoms.iter().all(|a| matches!(a, crate::structure::Atom::Opaque(v) | crate::structure::Atom::Phi(v) if *v == lanes)) {
                    refuse("a wave walk's lane mask the structure joins");
                    continue;
                }
            }
            let used = [w.node, w.lanes, w.base].map(|k| header.phis[k].value);
            let blas_node = p.blocks[w.blas_header].phis[w.blas_node].value;
            if used.iter().chain([&blas_node]).any(|v| self.bad.contains_key(v))
                || self.x.st.wide.contains(&w.blas_exiting)
                || w.exits.iter().any(|b| self.x.st.wide.contains(b))
            {
                refuse("a wave walk register without a host value");
                continue;
            }
            let i32t = self.s.t.i32;
            let vars = std::array::from_fn(|n| self.s.m.private_global(&format!("hwrt{}_{n}", self.waves.len()), i32t));
            let entry = self.s.entry;
            let qf = self.s.m.i32(QUERY_FLAGS);
            let query = self.s.op(entry, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[qf]);
            self.s.flags |= flags::RAYTRACING_TIER_1_1 | flags::WAVE_OPS;
            self.s.hwrt = true;
            let zero = self.s.m.i32(0);
            self.waves.push(WaveRun { w, query, vars, blas_mode: None, zero });
            WAVES.with(|n| n.set(self.waves.len() as u32));
        }
    }

    fn wave_of(&self, f: impl Fn(&WaveWalk) -> bool) -> Option<usize> {
        self.waves.iter().position(|r| f(&r.w))
    }

    fn wave_load(&mut self, k: usize, var: usize) -> V {
        let g = self.waves[k].vars[var];
        self.s.m.load(self.cur, g)
    }

    fn wave_store(&mut self, k: usize, var: usize, x: V) {
        let g = self.waves[k].vars[var];
        self.s.m.store(self.cur, g, x);
    }

    /// An edge into the TLAS header from outside (DXIL block `via`): the walk starts (INIT).
    pub(super) fn hwrt_wave_edge(&mut self, to: usize, via: usize) {
        let Some(k) = self.wave_of(|w| w.header == to) else { return };
        let init = self.s.m.i32(INIT);
        let g = self.waves[k].vars[MODE];
        self.s.m.store(via, g, init);
    }

    /// The wave's TLAS header and the lane's BLAS header, after their phis.
    pub(super) fn hwrt_wave_header(&mut self, b: usize) {
        if let Some(k) = self.wave_of(|w| w.header == b) {
            self.wave_tlas_header(k);
        }
        if let Some(k) = self.wave_of(|w| w.blas_header == b) {
            self.wave_blas_header(k);
        }
    }

    fn wave_tlas_header(&mut self, k: usize) {
        let (w, query) = (self.waves[k].w.clone(), self.waves[k].query);
        let header = &self.x.p.blocks[w.header];
        let (node_v, lanes_v, base_v) = (header.phis[w.node].value, header.phis[w.lanes].value, header.phis[w.base].value);
        let vals = [node_v, lanes_v, base_v].map(|v| self.vals.get(&v).copied());
        let [Some(Val::I32(node)), Some(Val::I32(lanes)), Some(Val::I32(base))] = vals else {
            REFUSED.with(|r| r.borrow_mut().insert(w.header, "a wave walk's node, mask or base without a host value"));
            return;
        };
        let mut ray = [node; 7];
        for (n, at) in w.ray.iter().enumerate() {
            let v = match *at {
                RayAt::Phi(p) => header.phis[p].value,
                RayAt::Before(v) => v,
            };
            match self.i32_of(v) {
                Ok(x) => ray[n] = x,
                Err(_) => {
                    REFUSED.with(|r| r.borrow_mut().insert(w.header, "a wave walk's ray without a host value"));
                    return;
                }
            }
        }
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        // 1. Entry.
        let mode = self.wave_load(k, MODE);
        let init = self.s.m.i32(INIT);
        let first = self.s.m.cmp(self.cur, pred::EQ, mode, init);
        let (start, started) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(first, start, started));
        self.cur = start;
        let (found, which, version) = self.hwrt_context(base);
        self.wave_store(k, VERSION, version);
        let finite = self.hwrt_finite(&ray);
        let go = self.s.m.bin(start, Bin::And, found, finite);
        let (hw, emulate) = (self.s.m.i32(HW), self.s.m.i32(EMULATE));
        let m = self.s.m.select(start, found, hw, emulate);
        self.wave_store(k, MODE, m);
        for var in [PEND, OFFERED, ENTERED] {
            self.wave_store(k, var, zero);
        }
        self.wave_store(k, TLAS, base);
        let (trace, traced) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(start, Term::CondBr(go, trace, traced));
        self.cur = trace;
        let elements = self.hwrt_elements(base);
        self.wave_store(k, ELEMENTS, elements);
        let mode_traced = self.hwrt_trace(query, which, &ray, 0xff);
        // (HW with a candidate, MISS without: pending or not)
        let pend = self.s.m.cmp(self.cur, pred::EQ, mode_traced, hw);
        let pend = self.s.m.cast(self.cur, super::Cast::ZExt, pend, i32t);
        self.wave_store(k, PEND, pend);
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(traced));
        self.s.m.terminate(traced, Term::Br(started));
        self.cur = started;
        let mode = self.wave_load(k, MODE);
        let is_hw = self.s.m.cmp(started, pred::EQ, mode, hw);
        let (pick, picked) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(started, Term::CondBr(is_hw, pick, picked));
        self.cur = pick;
        // A lane offered an instance its BLAS walk did not take: its next candidate.
        let (offered, entered, pend) = (self.wave_load(k, OFFERED), self.wave_load(k, ENTERED), self.wave_load(k, PEND));
        let refused = self.s.m.cmp(pick, pred::EQ, entered, zero);
        let was = self.s.m.cmp(pick, pred::NE, offered, zero);
        let refused = self.s.m.bin(pick, Bin::And, refused, was);
        let pending = self.s.m.cmp(pick, pred::NE, pend, zero);
        let refused = self.s.m.bin(pick, Bin::And, refused, pending);
        let (skip, skipped) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pick, Term::CondBr(refused, skip, skipped));
        self.cur = skip;
        let i1 = self.s.t.i1;
        let more = self.s.op(skip, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[query]);
        emitted(1);
        let more = self.s.m.cast(skip, super::Cast::ZExt, more, i32t);
        self.wave_store(k, PEND, more);
        self.s.m.terminate(skip, Term::Br(skipped));
        self.cur = skipped;
        self.wave_store(k, OFFERED, zero);
        self.wave_store(k, ENTERED, zero);
        // The pending lanes' slots, and the wave's pick.
        let pend = self.wave_load(k, PEND);
        let pending = self.s.m.cmp(skipped, pred::NE, pend, zero);
        let (get, got) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(skipped, Term::CondBr(pending, get, got));
        let id = self.s.op(get, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 202, &[query]);
        self.s.m.terminate(get, Term::Br(got));
        let none = self.s.m.i32(u32::MAX);
        let slot = self.s.m.phi(got, i32t);
        self.s.m.set_phi(slot, vec![(id, get), (none, skipped)]);
        self.cur = got;
        let (umin, unsigned) = (self.s.m.i8(2), self.s.m.i8(1));
        let chosen = self.s.op(got, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[slot, umin, unsigned]);
        let any = self.s.m.cmp(got, pred::NE, chosen, none);
        let offered = self.s.m.cmp(got, pred::EQ, slot, chosen);
        let offered = self.s.m.bin(got, Bin::And, offered, pending);
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self.s.op(got, "waveActiveBallot", Attr::NoUnwind, four, 116, &[offered]);
        let mask = self.s.m.extract(got, ballot, 0);
        let offered32 = self.s.m.cast(got, super::Cast::ZExt, offered, i32t);
        self.wave_store(k, OFFERED, offered32);
        self.wave_store(k, SLOT, chosen);
        let elements = self.wave_load(k, ELEMENTS);
        let tlas = self.wave_load(k, TLAS);
        let two = self.s.m.i32(2);
        let at = self.s.m.bin(got, Bin::Mul, chosen, two);
        let at = self.s.m.bin(got, Bin::Add, elements, at);
        let three = self.s.m.i32(3);
        let at = self.s.m.bin(got, Bin::Shl, at, three);
        let six = self.s.m.i32(6);
        let at = self.s.m.bin(got, Bin::Or, at, six);
        let node_hw = self.s.m.select(got, any, at, node);
        let lanes_hw = self.s.m.select(got, any, mask, zero);
        let base_hw = self.s.m.select(got, any, tlas, base);
        self.s.m.terminate(got, Term::Br(picked));
        self.cur = picked;
        let joined = |l: &mut Self, hwv: V, old: V| {
            let phi = l.s.m.phi(picked, i32t);
            l.s.m.set_phi(phi, vec![(hwv, got), (old, started)]);
            phi
        };
        // The lane mask as the structure's per-lane booleans read it (a join at the header): the
        // lane's own bit of the injected mask in a wave the query drives (as `atom` makes the join).
        if self.x.st.masks.contains_key(&lanes_v) && !self.mask_phis.contains_key(&lanes_v) {
            let i1 = self.s.t.i1;
            let blk = self.block[w.header].expect("reachable");
            let orig = self.s.m.phi(blk, i1);
            self.pending_masks.push((orig, w.header, w.lanes));
            let bit = self.s.m.phi(picked, i1);
            self.s.m.set_phi(bit, vec![(offered, got), (orig, started)]);
            self.mask_phis.insert(lanes_v, bit);
        }
        let node_now = joined(self, node_hw, node);
        let lanes_now = joined(self, lanes_hw, lanes);
        let base_now = joined(self, base_hw, base);
        self.vals.insert(node_v, Val::I32(node_now));
        self.vals.insert(lanes_v, Val::I32(lanes_now));
        self.vals.insert(base_v, Val::I32(base_now));
    }

    fn wave_blas_header(&mut self, k: usize) {
        let (w, query) = (self.waves[k].w.clone(), self.waves[k].query);
        let node_v = self.x.p.blocks[w.blas_header].phis[w.blas_node].value;
        let Some(&Val::I32(node)) = self.vals.get(&node_v) else { return };
        let i32t = self.s.t.i32;
        let mode = self.wave_load(k, MODE);
        let hw = self.s.m.i32(HW);
        let is_hw = self.s.m.cmp(self.cur, pred::EQ, mode, hw);
        let (pick, picked) = (self.s.m.new_block(), self.s.m.new_block());
        let top = self.cur;
        self.s.m.terminate(top, Term::CondBr(is_hw, pick, picked));
        self.cur = pick;
        let prim = self.s.op(pick, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 204, &[query]);
        // v3: the leaves' first node of this BLAS, read on the lane's first BLAS step of the turn.
        let (version, entered) = (self.wave_load(k, VERSION), self.wave_load(k, ENTERED));
        let (zero, three) = (self.s.m.i32(0), self.s.m.i32(3));
        let fresh = self.s.m.cmp(pick, pred::EQ, entered, zero);
        let v3 = self.s.m.cmp(pick, pred::EQ, version, three);
        let read = self.s.m.bin(pick, Bin::And, fresh, v3);
        let (get, got) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pick, Term::CondBr(read, get, got));
        self.cur = get;
        // The BLAS base: dword 15 of the instance node being visited (the title's own descriptor
        // base), at `(tlas << 8) + ((elements + 2 slot) << 6) + 60`.
        let (tlas, elements, slot) = (self.wave_load(k, TLAS), self.wave_load(k, ELEMENTS), self.wave_load(k, SLOT));
        let c = self.cur;
        let (two, six, eight, k24) = (self.s.m.i32(2), self.s.m.i32(6), self.s.m.i32(8), self.s.m.i32(24));
        let inode = self.s.m.bin(c, Bin::Mul, slot, two);
        let inode = self.s.m.bin(c, Bin::Add, elements, inode);
        let at = self.s.m.bin(c, Bin::Shl, inode, six);
        let lo = self.s.m.bin(c, Bin::Shl, tlas, eight);
        let hi = self.s.m.bin(c, Bin::LShr, tlas, k24);
        // (a carry into the high dword where the sum wraps)
        let sum = self.s.m.bin(c, Bin::Add, lo, at);
        let wrapped = self.s.m.cmp(c, pred::IULT, sum, lo);
        let carry = self.s.m.cast(c, super::Cast::ZExt, wrapped, self.s.t.i32);
        let (lo, hi) = (sum, self.s.m.bin(c, Bin::Add, hi, carry));
        let (lo, hi) = self.address_plus(lo, hi, 60);
        let (h, byte) = self.memory(lo, hi, None, false);
        let base = self.memory_words(h, byte, 1)[0];
        let first = self.hwrt_elements(base);
        self.wave_store(k, FIRST, first);
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(got));
        self.cur = got;
        let leaves = self.wave_load(k, FIRST);
        let at = self.hwrt_triangle(prim, version, leaves);
        let one = self.s.m.i32(1);
        self.wave_store(k, ENTERED, one);
        let pj = self.cur;
        self.s.m.terminate(pj, Term::Br(picked));
        self.cur = picked;
        let node_now = self.s.m.phi(picked, i32t);
        self.s.m.set_phi(node_now, vec![(at, pj), (node, top)]);
        self.vals.insert(node_v, Val::I32(node_now));
        self.waves[k].blas_mode = Some(mode);
    }

    /// At the BLAS node test of a wave walk: the lane's mode and the query.
    pub(super) fn hwrt_wave_test_state(&self, b: usize, i: usize) -> Option<(V, V, V)> {
        let r = self.waves.iter().find(|r| r.w.blas_test == (b, i))?;
        let mode = r.blas_mode?;
        // (the step is always a triangle's: 0)
        Some((mode, r.zero, r.query))
    }

    /// The BLAS loop's way out `b` (a lane), and the TLAS loop's ways out (the wave): `cond`
    /// takes the lane or wave to `taken`.
    pub(super) fn hwrt_wave_leave(&mut self, b: usize, cond: V, taken: usize, not_taken: usize) -> Result<V, Why> {
        if let Some(k) = self.wave_of(|w| w.blas_exiting == b) {
            return self.wave_blas_leave(k, b, cond, taken, not_taken);
        }
        let Some(k) = self.wave_of(|w| w.exits.contains(&b)) else { return Ok(cond) };
        let stay = self.waves[k].w.exit_stays.iter().find(|e| e.0 == b).map(|e| e.1).ok_or("a wave walk's way out")?;
        // The wave stays while a lane is pending.
        let (pend, mode) = (self.wave_load(k, PEND), self.wave_load(k, MODE));
        let c = self.cur;
        let (zero, hw) = (self.s.m.i32(0), self.s.m.i32(HW));
        let pending = self.s.m.cmp(c, pred::NE, pend, zero);
        let is_hw = self.s.m.cmp(c, pred::EQ, mode, hw);
        let pending = self.s.m.bin(c, Bin::And, pending, is_hw);
        let i1 = self.s.t.i1;
        let any = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1, 113, &[pending]);
        Ok(if taken == stay {
            self.s.m.bin(c, Bin::Or, cond, any)
        } else {
            let yes = self.s.m.bool(true);
            let none = self.s.m.bin(c, Bin::Xor, any, yes);
            self.s.m.bin(c, Bin::And, cond, none)
        })
    }

    fn wave_blas_leave(&mut self, k: usize, b: usize, cond: V, taken: usize, not_taken: usize) -> Result<V, Why> {
        let Some(mode) = self.waves[k].blas_mode else { return Ok(cond) };
        let (w, query) = (self.waves[k].w.clone(), self.waves[k].query);
        if taken != w.blas_stay && not_taken != w.blas_stay {
            return Err("a wave walk's BLAS way out");
        }
        let crate::structure::LaneExit::Branch { when, taken: lane_taken, .. } = self.x.st.exits[b] else {
            return Err("a wave walk's BLAS way out");
        };
        let lane = self.boolean(when, self.cur)?;
        let header = &self.x.p.blocks[w.blas_header];
        let extent = match w.blas_extent {
            Some(e) => Some((self.i32_of(header.phis[e].value)?, self.i32_of(header.phis[e].args[w.blas_back])?)),
            None => None,
        };
        let c = self.cur;
        let yes = self.s.m.bool(true);
        let stays = if lane_taken == w.blas_stay { lane } else { self.s.m.bin(c, Bin::Xor, lane, yes) };
        let hw = self.s.m.i32(HW);
        let is_hw = self.s.m.cmp(c, pred::EQ, mode, hw);
        let (call, called) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(is_hw, call, called));
        let mut at = call;
        if let Some((was, now)) = extent {
            let narrowed = self.s.m.cmp(call, pred::NE, was, now);
            let (keep, kept) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(call, Term::CondBr(narrowed, keep, kept));
            let void = self.s.t.void;
            self.s.op(keep, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[query]);
            emitted(2);
            self.s.m.terminate(keep, Term::Br(kept));
            at = kept;
        }
        let i1 = self.s.t.i1;
        let i32t = self.s.t.i32;
        let more = self.s.op(at, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[query]);
        emitted(1);
        self.cur = at;
        let more32 = self.s.m.cast(at, super::Cast::ZExt, more, i32t);
        self.wave_store(k, PEND, more32);
        let (get, got) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(at, Term::CondBr(more, get, got));
        let id = self.s.op(get, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 202, &[query]);
        self.cur = get;
        let slot = self.wave_load(k, SLOT);
        let same = self.s.m.cmp(get, pred::EQ, id, slot);
        emitted(3);
        self.s.m.terminate(get, Term::Br(got));
        self.s.m.terminate(got, Term::Br(called));
        let no = self.s.m.bool(false);
        let same_got = self.s.m.phi(got, i1);
        self.s.m.set_phi(same_got, vec![(same, get), (no, at)]);
        self.cur = called;
        let again = self.s.m.phi(called, i1);
        self.s.m.set_phi(again, vec![(same_got, got), (no, c)]);
        // A lane of the query leaves unless the title stays and the next triangle is here.
        let keep = self.s.m.bin(called, Bin::And, stays, again);
        let not_keep = self.s.m.bin(called, Bin::Xor, keep, yes);
        let leave = self.s.m.bin(called, Bin::And, is_hw, not_keep);
        let leave_cond = if taken == w.blas_stay { no } else { yes };
        // Where the query keeps the lane, the title's own stay holds (it stays: `keep`).
        Ok(self.s.m.select(called, leave, leave_cond, cond))
    }

    /// The wave walks' variables need nothing at the end (they are memory).
    pub(super) fn hwrt_wave_fill(&mut self) {
        self.waves.clear();
    }
}
