//! Native hardware ray tracing by candidate injection (design `native-rt.md` sections 5 and 5a,
//! RT-2), the lowering's part: a 64-bit walk loop ([`crate::hwrt::Walk`]) gets an inline ray
//! query (DXR 1.1) that picks its nodes, while the title's own code visits them.
//!
//! The four points, per lane, with a loop-carried `mode` and `step`:
//!
//! 1. **Entry** (the header's first iteration, `mode == INIT`): the walk's base `B` on entry is
//!    the TLAS (`B << 8` its title address); the first of the 4 contexts of the HWRT table
//!    (`t4, space900`) with that address and `valid == 1`, and a finite ray (the ray phis' values
//!    on entry), start `TraceRayInline(t<k>, RAY_FLAG_NONE, mask, {origin, 0, direction,
//!    extent})` and `Proceed()`: a candidate makes `mode = HW`, none `MISS`; no context or no
//!    finite ray `EMULATE`, the title's walk as before.
//! 2. **Header** (`mode == HW`): the node pointer `N` and base `B` the iteration sees are the
//!    candidate's: on an instance step the instance node of `CandidateInstanceID()` in the TLAS
//!    (`B` the TLAS), on a triangle step the triangle pointer of `CandidatePrimitiveIndex()` in the
//!    bottom level the title's own instance step went into (`B` as the title left it).
//! 3. **Node test**: `HW` reads nothing and answers all ones (an instance) or
//!    `(t*s, s, u*s, v*s)`, `s = FrontFace ? 1 : -1`; `MISS` answers as `VICTORY_BVH_MISS`
//!    (a box with no child, a triangle missed) so the title's walk ends by itself; `EMULATE` tests.
//! 4. **The way out** (`mode == HW`): after an instance step the title went into the bottom level
//!    (its `B` changed): `step = TRIANGLE`, no `Proceed`. Otherwise, where the title goes on:
//!    `CommitNonOpaqueTriangleHit()` when it narrowed the extent on a triangle, then `Proceed()`;
//!    none left: the lane leaves the loop. Where the title leaves (a first accepted hit, its
//!    iteration cap) it leaves.

use super::super::bitcode::Ty;
use super::{Attr, Bin, Lower, Term, V, Val, Why, flags, pred};
use crate::hwrt::{RayAt, Walk};

/// `mode`: the title's own walk.
pub(super) const EMULATE: u32 = 0;
/// `mode`: the query has a candidate; the iteration visits it.
pub(super) const HW: u32 = 1;
/// `mode`: the query had none; every node test misses until the title's walk ends.
pub(super) const MISS: u32 = 2;
/// `mode`: the loop was just entered.
pub(super) const INIT: u32 = 3;
/// `mode` (`VICTORY_HWRT_OPAQUE=1`): the opaque trace's committed hit; the iteration visits it
/// (its instance step, then its triangle step). The node test sees it as `HW`.
pub(super) const OPAQUE: u32 = 4;
/// `RAY_FLAG_FORCE_OPAQUE`.
const FORCE_OPAQUE: u32 = 0x1;
/// `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` (`VICTORY_HWRT_OPAQUE=2`).
const CULL_BACK_FACING: u32 = 0x10;
/// `COMMITTED_TRIANGLE_HIT`.
const COMMITTED_TRIANGLE: u32 = 1;
/// `mode` (`VICTORY_HWRT_GEOMETRY=1`): the candidate path after a start over (every triangle a
/// candidate, `RAY_FLAG_FORCE_NON_OPAQUE`): as `HW`, with no committed hit shown at its end.
pub(super) const HW_ALL: u32 = 5;

/// What a trace is for ([`Lower::hwrt_trace_as`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Trace {
    /// A walk's entry: `HW` with a candidate, else `MISS`.
    Plain,
    /// The opaque path's entry (`RAY_FLAG_FORCE_OPAQUE`): `OPAQUE` with a committed triangle.
    Opaque,
    /// `VICTORY_HWRT_GEOMETRY`'s entry (no forcing): `HW` with a candidate, else `OPAQUE` with
    /// a committed (opaque) triangle, else `MISS`.
    Geometry,
    /// A start over: as `Plain`, in `HW_ALL` with `VICTORY_HWRT_GEOMETRY`.
    Again,
}
/// `RAY_FLAG_FORCE_NON_OPAQUE`.
const FORCE_NON_OPAQUE: u32 = 0x2;

/// The bindings (`native-rt.md` 5a): `t0`-`t3, space900` the contexts' TLASes, `t4` the table.
/// The contexts walkers bind ([`super::super::hwrt_contexts`]); the table is the binding after
/// their TLASes.
fn contexts() -> u32 {
    super::super::hwrt_contexts()
}

/// The blocks of `w`'s loop: its header and every block that reaches the back edge's source
/// without passing the header (the natural loop).
fn loop_blocks(p: &crate::ir::Program, w: &Walk) -> std::collections::HashSet<usize> {
    let mut body = std::collections::HashSet::from([w.header]);
    let Some(&source) = p.blocks[w.header].preds.get(w.back) else {
        return body;
    };
    let mut stack = vec![source];
    while let Some(b) = stack.pop() {
        if body.insert(b) {
            stack.extend(p.blocks[b].preds.iter().copied());
        }
    }
    body
}

/// Whether one of `walks` lies inside another's loop ([`super::super::hwrt_one_query`]: then
/// each keeps a query of its own).
pub(crate) fn walks_nest(p: &crate::ir::Program, walks: &[&Walk]) -> bool {
    let bodies: Vec<std::collections::HashSet<usize>> = walks.iter().map(|w| loop_blocks(p, w)).collect();
    walks.iter().enumerate().any(|(i, a)| bodies.iter().enumerate().any(|(j, body)| i != j && body.contains(&a.header)))
}
/// Bytes of one context in the HWRT table.
const CONTEXT_BYTES: u32 = 32;
/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`: the host structures hold triangles only.
pub(super) const QUERY_FLAGS: u32 = 0x200;

/// One walk being rewritten in this lowering.
pub(super) struct Run {
    pub w: Walk,
    /// The ray query (made in the entry block).
    query: V,
    /// Loop-carried state at the header (DXIL phis) and what flows into them.
    phis: [V; STATE],
    incoming: [Vec<(V, usize)>; STATE],
    /// This iteration's state, made at the header: mode, step (1 instance), TLAS base, `elements`,
    /// the instance the title is in (its slot).
    now: Option<[V; STATE]>,
    /// The state the back edge carries, made at the way out.
    next: Option<[V; STATE]>,
    /// `VICTORY_HWRT_OPAQUE=1` takes this walk ([`super::super::hwrt_opaque`]).
    opaque: bool,
    /// `VICTORY_HWRT_GEOMETRY=1` takes this walk (a narrowing one the opaque path does not):
    /// its committed opaque hit is shown to the title at the end.
    geometry: bool,
    /// Made at the header of an opaque walk: whether the iteration visits the committed hit
    /// (mode `OPAQUE`), the mode the node test sees (`OPAQUE` as `HW`), and the ray (for a start
    /// over at the way out).
    committed: Option<V>,
    seen_mode: Option<V>,
    ray: Option<[V; 7]>,
}

/// Indices into [`Run::phis`].
const MODE: usize = 0;
const STEP: usize = 1;
const TLAS: usize = 2;
const ELEMENTS: usize = 3;
const INSTANCE_ID: usize = 4;
/// The context's table version (3: v3 primitives), and the v3 leaves' first node of the bottom
/// level at the base kept with it.
const VERSION: usize = 5;
const FIRST: usize = 6;
const FIRST_BASE: usize = 7;
const STATE: usize = 8;

thread_local! {
    /// Why walks [`crate::hwrt::find`] found were not rewritten in the last lowering on this
    /// thread, by header (for the census line).
    pub(super) static REFUSED: std::cell::RefCell<std::collections::HashMap<usize, &'static str>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// What the lowering left out, by header, since the last call (for the census).
pub(crate) fn take_refused() -> std::collections::HashMap<usize, &'static str> {
    REFUSED.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

#[cfg(test)]
thread_local! {
    /// The tests' count of what the lowerings on this thread emitted: `TraceRayInline`,
    /// `Proceed`, `CommitNonOpaqueTriangleHit` calls, same-instance checks (the skip), v3 leaf reads.
    pub(crate) static EMITTED: std::cell::Cell<[u32; 5]> = const { std::cell::Cell::new([0; 5]) };
    /// What each lowering on this thread found, for the tests' reports.
    pub(crate) static SEEN: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`super::super::hwrt_skip`].
fn skip_on() -> bool {
    super::super::hwrt_skip()
}

pub(super) fn emitted(_k: usize) {
    #[cfg(test)]
    EMITTED.with(|e| {
        let mut n = e.get();
        n[_k] += 1;
        e.set(n);
    });
}

impl<'a> Lower<'a> {
    /// Finds the walks to rewrite and makes their state phis and queries (after the loop
    /// counters, before any block is lowered).
    pub(super) fn hwrt_setup(&mut self) {
        REFUSED.with(|r| r.borrow_mut().clear());
        if !super::super::hwrt() || self.s.threads.is_none() || self.s.mesh.is_some() {
            return;
        }
        let p = self.x.p;
        let found = crate::hwrt::find_in(p, Some(self.x.st));
        #[cfg(test)]
        SEEN.with(|s| {
            let walks = found.iter().filter(|f| matches!(f.1, crate::hwrt::Found::Walk(_))).count();
            let other: Vec<String> = found
                .iter()
                .filter_map(|f| match f.1 {
                    crate::hwrt::Found::Not(why) => Some(why.to_string()),
                    _ => None,
                })
                .collect();
            s.borrow_mut().push(format!("{} node tests, {walks} walks, not: {other:?}", found.len()));
        });
        // The 32-bit form's wave walks (`raywave`), by their TLAS tests.
        let waves: Vec<(usize, usize)> = found
            .iter()
            .filter(|f| f.1 == crate::hwrt::Found::Narrow(crate::hwrt::Narrow::Wave))
            .map(|f| f.0)
            .collect();
        #[cfg(test)]
        SEEN.with(|s| s.borrow_mut().push(format!("{} wave tests", waves.len())));
        if !waves.is_empty() && !super::intersect::no_hit() && !super::intersect::bvh_miss() {
            self.hwrt_wave_setup(&waves);
        }
        // (VICTORY_HWRT_ONE_QUERY: one query for every walk, when none lies inside another's loop)
        let share = super::super::hwrt_one_query() && {
            let walks: Vec<&Walk> = found
                .iter()
                .filter_map(|f| match &f.1 {
                    crate::hwrt::Found::Walk(w) => Some(w),
                    _ => None,
                })
                .collect();
            !walks_nest(p, &walks)
        };
        let mut shared: Option<V> = None;
        for (_, found) in found {
            let crate::hwrt::Found::Walk(w) = found else { continue };
            let refuse = |why: &'static str| REFUSED.with(|r| r.borrow_mut().insert(w.header, why));
            if super::intersect::no_hit() || super::intersect::bvh_miss() {
                refuse("node tests answer no hit (VICTORY_BVH_MISS or _NO_HIT)");
                continue;
            }
            let header = &p.blocks[w.header];
            let phi_ok = |k: usize| !self.bad.contains_key(&header.phis[k].value);
            let ray_ok = w.ray.iter().all(|r| match *r {
                RayAt::Phi(k) => phi_ok(k),
                RayAt::Before(v) => !self.bad.contains_key(&v),
            });
            let carried_ok = !self.bad.contains_key(&header.phis[w.base].args[w.back])
                && match w.ray[0] {
                    RayAt::Phi(e) => !self.bad.contains_key(&header.phis[e].args[w.back]),
                    RayAt::Before(_) => true,
                };
            if !phi_ok(w.node) || !phi_ok(w.base) || !ray_ok || !carried_ok {
                refuse("a walk register without a host value");
                continue;
            }
            let Some(blk) = self.block[w.header] else {
                refuse("an unreachable walk");
                continue;
            };
            let i32t = self.s.t.i32;
            let phis = [(); STATE].map(|_| self.s.m.phi(blk, i32t));
            let entry = self.s.entry;
            let flags = self.s.m.i32(QUERY_FLAGS);
            let query = match shared {
                Some(q) => q,
                None => {
                    let q = self.s.op(entry, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
                    if share {
                        shared = Some(q);
                    }
                    q
                }
            };
            self.s.flags |= flags::RAYTRACING_TIER_1_1;
            self.s.hwrt = true;
            let opaque = (super::super::hwrt_opaque() && w.narrows && !w.textures) || (super::super::hwrt_bound() && w.narrows);
            let geometry = super::super::hwrt_geometry() && w.narrows && !opaque;
            self.walks.push(Run {
                w,
                query,
                phis,
                incoming: Default::default(),
                now: None,
                next: None,
                opaque,
                geometry,
                committed: None,
                seen_mode: None,
                ray: None,
            });
        }
    }

    pub(super) fn walk_of(&self, f: impl Fn(&Walk) -> bool) -> Option<usize> {
        self.walks.iter().position(|r| f(&r.w))
    }

    /// An edge into the header `to` from DXIL block `via`: the state on entry (`INIT`), or along
    /// a back edge the state the way out made.
    pub(super) fn hwrt_edge(&mut self, to: usize, via: usize, back: bool) {
        let Some(k) = self.walk_of(|w| w.header == to) else { return };
        let values = if back {
            match self.walks[k].next {
                Some(next) => next,
                // (a back edge not behind the way out: the recognition refuses those)
                None => [EMULATE, 1, 0, 0, u32::MAX, 0, 0, u32::MAX].map(|x| self.s.m.i32(x)),
            }
        } else {
            [INIT, 1, 0, 0, u32::MAX, 0, 0, u32::MAX].map(|x| self.s.m.i32(x))
        };
        for (n, v) in values.into_iter().enumerate() {
            self.walks[k].incoming[n].push((v, via));
        }
    }

    /// Point 1 and 2, at the top of header `b` (after its phis). A walk whose registers have no
    /// host value here is left as it is (its state then stays unused).
    pub(super) fn hwrt_header(&mut self, b: usize) {
        let Some(k) = self.walk_of(|w| w.header == b) else { return };
        let (w, query, phis) = (self.walks[k].w.clone(), self.walks[k].query, self.walks[k].phis);
        let opaque = self.walks[k].opaque;
        let geometry = self.walks[k].geometry;
        // (walks that show a committed hit to the title: the opaque path's and the geometry ones)
        let injects = opaque || geometry;
        let header = &self.x.p.blocks[b];
        let (node_v, base_v) = (header.phis[w.node].value, header.phis[w.base].value);
        let (Some(&Val::I32(node)), Some(&Val::I32(base))) = (self.vals.get(&node_v), self.vals.get(&base_v)) else {
            REFUSED.with(|r| r.borrow_mut().insert(w.header, "a walk's node or base without a host value"));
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
                    REFUSED.with(|r| r.borrow_mut().insert(w.header, "a walk's ray without a host value"));
                    return;
                }
            }
        }
        let i32t = self.s.t.i32;
        let k32 = |l: &mut Self, x: u32| l.s.m.i32(x);
        // 1. Entry.
        let top = self.cur;
        let init = k32(self, INIT);
        let first = self.s.m.cmp(top, pred::EQ, phis[MODE], init);
        let (start, started) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(top, Term::CondBr(first, start, started));
        self.cur = start;
        let (found, which, version) = self.hwrt_context(base);
        let finite = self.hwrt_finite(&ray);
        let go = self.s.m.bin(start, Bin::And, found, finite);
        // (`VICTORY_HWRT_COUNT=1`: entries, with no context, with a ray not finite)
        self.cur = start;
        if super::super::hwrt_count() {
            let t = self.s.m.bool(true);
            let (no_ctx, no_ray) = (self.s.m.bin(start, Bin::Xor, found, t), self.s.m.bin(start, Bin::Xor, finite, t));
            self.hwrt_count(0, t);
            self.hwrt_count(1, no_ctx);
            self.hwrt_count(2, no_ray);
            // The structures lanes found no context for: four slots of (low, high) from dword 32
            // of the region, a slot by address bits 8-9 (the last lane's in each).
            let h = self.s.root_uav_handle(super::super::shader::SLOT_HWRT_COUNT);
            let c = self.cur;
            let (note, noted) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(no_ctx, note, noted));
            let i32t = self.s.t.i32;
            let (eight, k24) = (self.s.m.i32(8), self.s.m.i32(24));
            let low = self.s.m.bin(note, Bin::Shl, base, eight);
            let high = self.s.m.bin(note, Bin::LShr, base, k24);
            let (three, k40) = (self.s.m.i32(3), self.s.m.i32(128));
            let slot = self.s.m.bin(note, Bin::And, base, three);
            let slot = self.s.m.bin(note, Bin::Shl, slot, three);
            let at_low = self.s.m.bin(note, Bin::Add, slot, k40);
            let four = self.s.m.i32(4);
            let at_high = self.s.m.bin(note, Bin::Add, at_low, four);
            let (exchange, undef) = (self.s.m.i32(8), self.s.m.undef(i32t));
            for (at, v) in [(at_low, low), (at_high, high)] {
                self.s.op(note, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, exchange, at, undef, undef, v]);
            }
            self.s.m.terminate(note, Term::Br(noted));
            self.cur = noted;
        }
        let start = self.cur;
        let (trace, traced) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(start, Term::CondBr(go, trace, traced));
        self.cur = trace;
        let elements_read = self.hwrt_elements(base);
        let kind = if opaque { Trace::Opaque } else if geometry { Trace::Geometry } else { Trace::Plain };
        let mode_traced = self.hwrt_trace_as(query, which, &ray, w.mask, kind);
        let trace_end = self.cur;
        self.s.m.terminate(trace_end, Term::Br(traced));
        self.cur = traced;
        // (`VICTORY_HWRT_NO_EMULATE=1`, a diagnostic that changes the picture: such lanes miss
        // in place of walking the title's structures in software, so the walks' time without
        // them shows what the software walks cost)
        let emulate = k32(self, if super::super::hwrt_no_emulate() { MISS } else { EMULATE });
        let mode_start = self.s.m.phi(traced, i32t);
        self.s.m.set_phi(mode_start, vec![(mode_traced, trace_end), (emulate, start)]);
        let none = k32(self, 0);
        let elements = self.s.m.phi(traced, i32t);
        self.s.m.set_phi(elements, vec![(elements_read, trace_end), (none, start)]);
        // (`VICTORY_HWRT_COUNT=1`: entries in MISS)
        if super::super::hwrt_count() {
            let miss_k = k32(self, MISS);
            let missed = self.s.m.cmp(traced, pred::EQ, mode_start, miss_k);
            self.hwrt_count(3, missed);
        }
        let traced = self.cur;
        self.s.m.terminate(traced, Term::Br(started));
        self.cur = started;
        let mut now = [phis[MODE]; STATE];
        for (n, (fresh, old)) in [
            (mode_start, phis[MODE]),
            (phis[STEP], phis[STEP]),
            (base, phis[TLAS]),
            (elements, phis[ELEMENTS]),
            (phis[INSTANCE_ID], phis[INSTANCE_ID]),
            (version, phis[VERSION]),
            (phis[FIRST], phis[FIRST]),
            (phis[FIRST_BASE], phis[FIRST_BASE]),
        ]
            .into_iter()
            .enumerate()
        {
            let phi = self.s.m.phi(started, i32t);
            self.s.m.set_phi(phi, vec![(fresh, traced), (old, top)]);
            now[n] = phi;
        }
        // 2. The candidate's node (an opaque walk's committed hit's in mode `OPAQUE`).
        let hw = k32(self, HW);
        let committed = injects.then(|| {
            let o = k32(self, OPAQUE);
            self.s.m.cmp(started, pred::EQ, now[MODE], o)
        });
        // The mode the node test sees: `OPAQUE` (and with VICTORY_HWRT_GEOMETRY `HW_ALL`) as `HW`.
        let seen_mode = match committed {
            Some(c) => {
                let as_hw = if super::super::hwrt_geometry() {
                    let all = k32(self, HW_ALL);
                    let again = self.s.m.cmp(started, pred::EQ, now[MODE], all);
                    self.s.m.bin(started, Bin::Or, c, again)
                } else {
                    c
                };
                self.s.m.select(started, as_hw, hw, now[MODE])
            }
            None => now[MODE],
        };
        let is_hw = self.s.m.cmp(started, pred::EQ, seen_mode, hw);
        let one = k32(self, 1);
        let instance = self.s.m.cmp(started, pred::EQ, now[STEP], one);
        let (pick, picked) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(started, Term::CondBr(is_hw, pick, picked));
        self.cur = pick;
        // Instance step: the slot's node in the TLAS.
        let id = self.hwrt_state(query, committed, &[("rayQuery_StateScalar.i32", i32t, 202, 208, None)])[0];
        let pick = self.cur;
        let two = k32(self, 2);
        let slot = self.s.m.bin(pick, Bin::Mul, id, two);
        let slot = self.s.m.bin(pick, Bin::Add, now[ELEMENTS], slot);
        let three = k32(self, 3);
        let slot = self.s.m.bin(pick, Bin::Shl, slot, three);
        let six = k32(self, 6);
        let at_instance = self.s.m.bin(pick, Bin::Or, slot, six);
        // Triangle step: host primitive p ([`hwrt_triangle`]; v3: the leaves' first node read once
        // per bottom level the title goes into, kept with its base).
        let prim = self.hwrt_state(query, committed, &[("rayQuery_StateScalar.i32", i32t, 204, 210, None)])[0];
        let (leaves, leaves_base) = self.hwrt_leaves(instance, now[VERSION], base, now[FIRST], now[FIRST_BASE]);
        let pj = self.cur;
        let at_triangle = self.hwrt_triangle(prim, now[VERSION], leaves);
        let node_hw = self.s.m.select(pj, instance, at_instance, at_triangle);
        let base_hw = self.s.m.select(pj, instance, now[TLAS], base);
        // The instance the title goes into on an instance step ([`hwrt_leave`]'s skip).
        let in_hw = self.s.m.select(pj, instance, id, now[INSTANCE_ID]);
        self.s.m.terminate(pj, Term::Br(picked));
        self.cur = picked;
        let joined = |l: &mut Self, hwv: V, old: V| {
            let phi = l.s.m.phi(picked, i32t);
            l.s.m.set_phi(phi, vec![(hwv, pj), (old, started)]);
            phi
        };
        let node_now = joined(self, node_hw, node);
        let base_now = joined(self, base_hw, base);
        now[INSTANCE_ID] = joined(self, in_hw, now[INSTANCE_ID]);
        now[FIRST] = joined(self, leaves, now[FIRST]);
        now[FIRST_BASE] = joined(self, leaves_base, now[FIRST_BASE]);
        // Every read of the two registers in the loop sees the candidate's (an unchanged
        // register along a path brings it to the back edge too).
        self.vals.insert(node_v, Val::I32(node_now));
        self.vals.insert(base_v, Val::I32(base_now));
        self.walks[k].now = Some(now);
        if injects {
            self.walks[k].committed = committed;
            self.walks[k].seen_mode = Some(seen_mode);
            self.walks[k].ray = Some(ray);
        }
    }

    /// Query state reads, each `(name, type, the candidate's opcode, the committed hit's, vector
    /// component)`: the candidate's, or where `committed` holds (an opaque walk in mode `OPAQUE`)
    /// the committed hit's. Without `committed` they are made in `self.cur`; with it in two
    /// blocks of their own, `self.cur` left at the join.
    pub(super) fn hwrt_state(&mut self, query: V, committed: Option<V>, reads: &[(&'static str, Ty, u32, u32, Option<u8>)]) -> Vec<V> {
        let read = |l: &mut Self, b: usize, of_committed: bool| -> Vec<V> {
            reads
                .iter()
                .map(|&(name, ty, candidate, committed, component)| {
                    let opcode = if of_committed { committed } else { candidate };
                    match component {
                        Some(n) => {
                            let n = l.s.m.i8(n);
                            l.s.op(b, name, Attr::ReadOnly, ty, opcode, &[query, n])
                        }
                        None => l.s.op(b, name, Attr::ReadOnly, ty, opcode, &[query]),
                    }
                })
                .collect()
        };
        let c = self.cur;
        let Some(committed) = committed else { return read(self, c, false) };
        let (of_candidate, of_committed, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(committed, of_committed, of_candidate));
        let a = read(self, of_candidate, false);
        self.s.m.terminate(of_candidate, Term::Br(join));
        let b = read(self, of_committed, true);
        self.s.m.terminate(of_committed, Term::Br(join));
        self.cur = join;
        a.into_iter()
            .zip(b)
            .zip(reads)
            .map(|((x, y), r)| {
                let phi = self.s.m.phi(join, r.1);
                self.s.m.set_phi(phi, vec![(x, of_candidate), (y, of_committed)]);
                phi
            })
            .collect()
    }

    /// TLAS header dword 13 (its elements' byte offset) / 64, read by address at `(base << 8) + 52`
    /// as the walk reads the root at `+48` (`native-rt.md` 5a: the host cannot know it).
    pub(super) fn hwrt_elements(&mut self, base: V) -> V {
        let c = self.cur;
        let (eight, k24, k52, k6) = (self.s.m.i32(8), self.s.m.i32(24), self.s.m.i32(52), self.s.m.i32(6));
        let low = self.s.m.bin(c, Bin::Shl, base, eight);
        let low = self.s.m.bin(c, Bin::Or, low, k52);
        let high = self.s.m.bin(c, Bin::LShr, base, k24);
        let (h, byte) = self.memory(low, high, None, false);
        let words = self.memory_words(h, byte, 1);
        self.s.m.bin(self.cur, Bin::LShr, words[0], k6)
    }

    /// v3 (`native-rt.md` 5a): the leaves' first node of the bottom level at `base` (header dword
    /// 13 >> 6, read by address), on a triangle step of a version-3 context where the bottom level
    /// is not the one `first` was read for (`first_base`); else `first` as kept. Returns the first
    /// node and the base it is of; leaves `self.cur` at the join.
    pub(super) fn hwrt_leaves(&mut self, instance: V, version: V, base: V, first: V, first_base: V) -> (V, V) {
        let c = self.cur;
        let (three, yes) = (self.s.m.i32(3), self.s.m.bool(true));
        let v3 = self.s.m.cmp(c, pred::EQ, version, three);
        let other = self.s.m.cmp(c, pred::NE, base, first_base);
        let triangle = self.s.m.bin(c, Bin::Xor, instance, yes);
        let need = self.s.m.bin(c, Bin::And, v3, other);
        let need = self.s.m.bin(c, Bin::And, need, triangle);
        let (read, joined) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(need, read, joined));
        self.cur = read;
        emitted(4);
        let f = self.hwrt_elements(base);
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(joined));
        self.cur = joined;
        let i32t = self.s.t.i32;
        let leaves = self.s.m.phi(joined, i32t);
        self.s.m.set_phi(leaves, vec![(f, end), (first, c)]);
        let at = self.s.m.phi(joined, i32t);
        self.s.m.set_phi(at, vec![(base, end), (first_base, c)]);
        (leaves, at)
    }

    /// The guest triangle pointer of host primitive `prim`: v2 `((p >> 1) << 3) | (p & 1)` (two
    /// primitives a node from the structure's start), v3 (table version 3) `((first + (p >> 1)) << 3)
    /// | (p & 1)` (two a node of the leaf run from its first node `leaves`).
    pub(super) fn hwrt_triangle(&mut self, prim: V, version: V, leaves: V) -> V {
        let c = self.cur;
        let (one, three) = (self.s.m.i32(1), self.s.m.i32(3));
        let half = self.s.m.bin(c, Bin::LShr, prim, one);
        let odd = self.s.m.bin(c, Bin::And, prim, one);
        let v2 = self.s.m.bin(c, Bin::Shl, half, three);
        let v2 = self.s.m.bin(c, Bin::Or, v2, odd);
        let node = self.s.m.bin(c, Bin::Add, leaves, half);
        let v3 = self.s.m.bin(c, Bin::Shl, node, three);
        let v3 = self.s.m.bin(c, Bin::Or, v3, odd);
        let is_v3 = self.s.m.cmp(c, pred::EQ, version, three);
        self.s.m.select(c, is_v3, v3, v2)
    }

    /// The first context of the HWRT table whose TLAS is at `base << 8` and valid: whether there
    /// is one, its index (0-3) and its table version (`32k + 28`).
    pub(super) fn hwrt_context(&mut self, base: V) -> (V, V, V) {
        let c = self.cur;
        let table = self.hwrt_table();
        let eight = self.s.m.i32(8);
        let low = self.s.m.bin(c, Bin::Shl, base, eight);
        let k24 = self.s.m.i32(24);
        let high = self.s.m.bin(c, Bin::LShr, base, k24);
        let (undef, align, mask) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4), self.s.m.i8(0xf));
        let (mut found, mut which, mut version) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.i32(0));
        // From the last to the first, so the first match wins.
        for n in (0..contexts()).rev() {
            let at = self.s.m.i32(n * CONTEXT_BYTES);
            let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[table, at, undef, mask, align]);
            let words: Vec<V> = (0..4)
                .map(|d| {
                    let f = self.s.m.extract(c, r, d);
                    self.as_int(f)
                })
                .collect();
            let one = self.s.m.i32(1);
            let a = self.s.m.cmp(c, pred::EQ, words[0], low);
            let b = self.s.m.cmp(c, pred::EQ, words[1], high);
            let v = self.s.m.cmp(c, pred::EQ, words[2], one);
            let m = self.s.m.bin(c, Bin::And, a, b);
            let m = self.s.m.bin(c, Bin::And, m, v);
            let nk = self.s.m.i32(n);
            which = self.s.m.select(c, m, nk, which);
            let at = self.s.m.i32(n * CONTEXT_BYTES + 28);
            let one_dword = self.s.m.i8(1);
            let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[table, at, undef, one_dword, align]);
            let f = self.s.m.extract(c, r, 0);
            let v = self.as_int(f);
            version = self.s.m.select(c, m, v, version);
            found = self.s.m.bin(c, Bin::Or, found, m);
        }
        (found, which, version)
    }

    /// `VICTORY_HWRT_COUNT=1` ([`super::super::hwrt_count`]): adds the lanes here where `cond`
    /// holds to counter `k` of the walker's region (`u<SLOT_HWRT_COUNT>`), one atomic a wave
    /// (the ballot's bits, by the first lane here). Leaves `self.cur` at the join.
    pub(super) fn hwrt_count(&mut self, k: u32, cond: V) {
        if !super::super::hwrt_count() || self.s.threads.is_none() {
            return;
        }
        let h = self.s.root_uav_handle(super::super::shader::SLOT_HWRT_COUNT);
        let c = self.cur;
        let (i32t, i1t) = (self.s.t.i32, self.s.t.i1);
        self.s.flags |= flags::WAVE_OPS;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[cond]);
        let mut n = self.s.m.i32(0);
        for q in 0..4 {
            let word = self.s.m.extract(c, ballot, q);
            let bits = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[word]);
            n = self.s.m.bin(c, Bin::Add, n, bits);
        }
        let first = self.s.op(c, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        let (add, added) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(first, add, added));
        let (op, at, undef) = (self.s.m.i32(0), self.s.m.i32(4 * k), self.s.m.undef(i32t));
        self.s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, op, at, undef, undef, n]);
        self.s.m.terminate(add, Term::Br(added));
        self.cur = added;
    }

    /// The HWRT table's handle (`t4, space900`), made once in the entry block.
    fn hwrt_table(&mut self) -> V {
        self.s.hwrt_handle(contexts())
    }

    /// Whether the ray (extent, origin, direction, as dwords) is one the host may trace: every
    /// component finite but the extent (which may be +inf), the extent not below 0, the direction
    /// not 0.
    pub(super) fn hwrt_finite(&mut self, ray: &[V; 7]) -> V {
        let c = self.cur;
        let (mag, inf) = (self.s.m.i32(0x7fff_ffff), self.s.m.i32(0x7f80_0000));
        let mut ok = self.s.m.bool(true);
        for (n, &x) in ray.iter().enumerate().skip(1) {
            let m = self.s.m.bin(c, Bin::And, x, mag);
            let finite = self.s.m.cmp(c, pred::IULT, m, inf);
            ok = self.s.m.bin(c, Bin::And, ok, finite);
            let _ = n;
        }
        let mut any = self.s.m.bool(false);
        let zero = self.s.m.i32(0);
        for &x in &ray[4..7] {
            let m = self.s.m.bin(c, Bin::And, x, mag);
            let some = self.s.m.cmp(c, pred::NE, m, zero);
            any = self.s.m.bin(c, Bin::Or, any, some);
        }
        ok = self.s.m.bin(c, Bin::And, ok, any);
        // The extent: 0 <= t (no NaN; +inf allowed).
        let t = self.as_float(ray[0]);
        let fzero = self.s.m.f32(0);
        let ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        self.s.m.bin(c, Bin::And, ok, ahead)
    }

    /// `TraceRayInline` against context `which`'s TLAS (one of four root SRVs: a branch each),
    /// then `Proceed()`: the mode it starts in (`HW` or `MISS`). Leaves `self.cur` at the end.
    pub(super) fn hwrt_trace(&mut self, query: V, which: V, ray: &[V; 7], mask: u8) -> V {
        self.hwrt_trace_as(query, which, ray, mask, Trace::Plain)
    }

    /// [`Self::hwrt_trace`] of kind `kind` ([`Trace`]): the mode it starts in.
    pub(super) fn hwrt_trace_as(&mut self, query: V, which: V, ray: &[V; 7], mask: u8, kind: Trace) -> V {
        // (VICTORY_HWRT_BOUND=3, a diagnostic: no trace, every lane misses)
        if super::super::hwrt_bound_level() == 3 {
            return self.s.m.i32(MISS);
        }
        let floats: Vec<V> = ray.iter().map(|&x| self.as_float(x)).collect();
        let cull = if super::super::hwrt_opaque_cull() { CULL_BACK_FACING } else { 0 };
        // (with VICTORY_HWRT_GEOMETRY every trace but the two that let the hardware commit opaque
        // geometry sees every triangle as a candidate, as without it)
        let all = if super::super::hwrt_geometry() { FORCE_NON_OPAQUE } else { 0 };
        let ray_flags = match kind {
            Trace::Opaque => FORCE_OPAQUE | cull,
            Trace::Geometry => 0,
            // (VICTORY_HWRT_BOUND, a diagnostic: no candidate anywhere)
            Trace::Plain | Trace::Again if super::super::hwrt_bound() => FORCE_OPAQUE | cull,
            Trace::Plain | Trace::Again => all,
        };
        let (rflags, imask, tmin) = (self.s.m.i32(ray_flags), self.s.m.i32(u32::from(mask)), self.s.m.f32(0));
        let join = self.s.m.new_block();
        for n in 0..contexts() {
            let h = self.s.hwrt_handle(n);
            let here = self.cur;
            let (this, other) = (self.s.m.new_block(), self.s.m.new_block());
            let nk = self.s.m.i32(n);
            let is = self.s.m.cmp(here, pred::EQ, which, nk);
            self.s.m.terminate(here, Term::CondBr(is, this, if n + 1 == contexts() { join } else { other }));
            let void = self.s.t.void;
            self.s.op(
                this,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void,
                179,
                &[query, h, rflags, imask, floats[1], floats[2], floats[3], tmin, floats[4], floats[5], floats[6], floats[0]],
            );
            emitted(0);
            self.s.m.terminate(this, Term::Br(join));
            self.cur = other;
            if n + 1 == contexts() {
                // (unreachable: `which` is below 4)
                self.s.m.terminate(other, Term::Br(join));
            }
        }
        self.cur = join;
        let i1 = self.s.t.i1;
        let more = self.s.op(join, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[query]);
        emitted(1);
        let miss = self.s.m.i32(MISS);
        // (VICTORY_HWRT_BOUND=2, a diagnostic: traced, then every lane misses)
        if super::super::hwrt_bound_level() == 2 {
            return miss;
        }
        // The committed hit (opaque traces, and opaque geometry the query committed on its own):
        // `OPAQUE` where it is a triangle.
        let committed = |l: &mut Self| {
            let i32t = l.s.t.i32;
            let status = l.s.op(join, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[query]);
            let triangle = l.s.m.i32(COMMITTED_TRIANGLE);
            let hit = l.s.m.cmp(join, pred::EQ, status, triangle);
            let op = l.s.m.i32(OPAQUE);
            l.s.m.select(join, hit, op, miss)
        };
        match kind {
            Trace::Opaque => committed(self),
            Trace::Geometry => {
                let after = committed(self);
                let hw = self.s.m.i32(HW);
                self.s.m.select(join, more, hw, after)
            }
            Trace::Plain => {
                let hw = self.s.m.i32(HW);
                self.s.m.select(join, more, hw, miss)
            }
            Trace::Again => {
                let hw = self.s.m.i32(if super::super::hwrt_geometry() { HW_ALL } else { HW });
                self.s.m.select(join, more, hw, miss)
            }
        }
    }

    /// Point 3: at the node test of a walk, its mode and step for this iteration.
    pub(super) fn hwrt_test_state(&self, b: usize, i: usize) -> Option<(V, V, V)> {
        let r = self.walks.iter().find(|r| r.w.test == (b, i))?;
        let now = r.now?;
        Some((r.seen_mode.unwrap_or(now[MODE]), now[STEP], r.query))
    }

    /// Point 3's answers in mode `HW`: all ones on an instance step, `(t*s, s, u*s, v*s)` on a
    /// triangle step. Made in a block of its own (the candidate's values only where `HW`);
    /// leaves `self.cur` at the join. Returns the four dwords (meaningful only where `HW`).
    pub(super) fn hwrt_answer(&mut self, mode: V, step: V, query: V, test: (usize, usize)) -> [V; 4] {
        let c = self.cur;
        let (hw, one) = (self.s.m.i32(HW), self.s.m.i32(1));
        let is_hw = self.s.m.cmp(c, pred::EQ, mode, hw);
        let instance = self.s.m.cmp(c, pred::EQ, step, one);
        let yes = self.s.m.bool(true);
        let triangle = self.s.m.bin(c, Bin::Xor, instance, yes);
        let ask = self.s.m.bin(c, Bin::And, is_hw, triangle);
        let (get, got) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(ask, get, got));
        let (f32t, i1, i32t) = (self.s.t.f32, self.s.t.i1, self.s.t.i32);
        // (an opaque walk's committed hit's in mode `OPAQUE`)
        // (by the node test: with VICTORY_HWRT_ONE_QUERY walks share their query)
        let committed = self.walks.iter().find(|r| r.w.test == test).and_then(|r| r.committed);
        self.cur = get;
        let read = self.hwrt_state(
            query,
            committed,
            &[
                ("rayQuery_StateScalar.f32", f32t, 199, 200, None),
                ("rayQuery_StateVector.f32", f32t, 193, 194, Some(0)),
                ("rayQuery_StateVector.f32", f32t, 193, 194, Some(1)),
                ("rayQuery_StateScalar.i1", i1, 191, 192, None),
                // The title's facing: the host's, swapped where the host set
                // FRONT_COUNTERCLOCKWISE for the title's cull mode (contribution bit 0,
                // `native-rt.md` 5a; 0 without VICTORY_HWRT_CULL).
                ("rayQuery_StateScalar.i32", i32t, 214, 215, None),
            ],
        );
        let get = self.cur;
        let (t, u, v, front, contribution) = (read[0], read[1], read[2], read[3], read[4]);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let swapped = self.s.m.bin(get, Bin::And, contribution, one);
        let swapped = self.s.m.cmp(get, pred::NE, swapped, zero);
        let front = self.s.m.bin(get, Bin::Xor, front, swapped);
        let (plus, minus) = (self.s.m.f32(1f32.to_bits()), self.s.m.f32((-1f32).to_bits()));
        let s = self.s.m.select(get, front, plus, minus);
        self.cur = get;
        let ts = self.s.m.bin(get, Bin::Mul, t, s);
        let us = self.s.m.bin(get, Bin::Mul, u, s);
        let vs = self.s.m.bin(get, Bin::Mul, v, s);
        let out = [ts, s, us, vs].map(|x| self.as_int(x));
        self.s.m.terminate(get, Term::Br(got));
        self.cur = got;
        let all = self.s.m.i32(u32::MAX);
        let i32t = self.s.t.i32;
        out.map(|x| {
            let phi = self.s.m.phi(got, i32t);
            self.s.m.set_phi(phi, vec![(x, get), (all, c)]);
            phi
        })
    }

    /// Point 4, at the way out `b` of a walk: `cond` takes the lane (or, for a branch the wave
    /// takes together, the wave) to `taken`. Returns the condition with the query's say; makes
    /// the state the back edge carries.
    ///
    /// A lane whose query has no candidate left leaves at once where it leaves on its own; where
    /// the wave decides together it goes on in `MISS`, so the title's walk ends by itself.
    pub(super) fn hwrt_leave(&mut self, b: usize, cond: V, taken: usize, not_taken: usize) -> Result<V, Why> {
        let Some(k) = self.walk_of(|w| w.exiting == b) else { return Ok(cond) };
        let Some(now) = self.walks[k].now else { return Ok(cond) };
        let (w, query) = (self.walks[k].w.clone(), self.walks[k].query);
        if taken != w.stay && not_taken != w.stay {
            return Err("a walk's way out");
        }
        let stays_taken = taken == w.stay;
        let per_lane = !self.x.st.wide.contains(&b);
        // The lane's own wish to stay (its bit of the branch's condition).
        let crate::structure::LaneExit::Branch { when, taken: lane_taken, .. } = self.x.st.exits[b] else {
            return Err("a walk's way out");
        };
        let lane = self.boolean(when, self.cur)?;
        let p = self.x.p;
        let header = &p.blocks[w.header];
        // The values the back edge brings to the header (made at or before the way out, as the
        // recognition checked).
        let back = w.back;
        let base_next = self.i32_of(header.phis[w.base].args[back])?;
        let extent = match w.ray[0] {
            RayAt::Phi(e) => Some((self.i32_of(header.phis[e].value)?, self.i32_of(header.phis[e].args[back])?)),
            RayAt::Before(_) => None,
        };
        let c = self.cur;
        let yes = self.s.m.bool(true);
        let stays = if lane_taken == w.stay { lane } else { self.s.m.bin(c, Bin::Xor, lane, yes) };
        let (hw, one, zero) = (self.s.m.i32(HW), self.s.m.i32(1), self.s.m.i32(0));
        let is_hw = self.s.m.cmp(c, pred::EQ, now[MODE], hw);
        // (`HW_ALL`, VICTORY_HWRT_GEOMETRY's candidate path after a start over, is `HW` here)
        let is_hw = if super::super::hwrt_geometry() && self.walks[k].committed.is_some() {
            let all = self.s.m.i32(HW_ALL);
            let again = self.s.m.cmp(c, pred::EQ, now[MODE], all);
            self.s.m.bin(c, Bin::Or, is_hw, again)
        } else {
            is_hw
        };
        let instance = self.s.m.cmp(c, pred::EQ, now[STEP], one);
        // The title went into the instance's bottom level.
        let went_in = self.s.m.cmp(c, pred::NE, base_next, now[TLAS]);
        let went_in = self.s.m.bin(c, Bin::And, instance, went_in);
        let not_in = self.s.m.bin(c, Bin::Xor, went_in, yes);
        let ask = self.s.m.bin(c, Bin::And, is_hw, stays);
        let ask = self.s.m.bin(c, Bin::And, ask, not_in);
        // (`VICTORY_HWRT_COUNT=1`: `Proceed`s asked at the way out)
        let c = if super::super::hwrt_count() {
            self.hwrt_count(8, ask);
            self.cur
        } else {
            c
        };
        let (call, called) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(ask, call, called));
        let mut at = call;
        if let Some((was, now_t)) = extent {
            // The title narrowed the extent on this triangle: it is the closest so far.
            let narrowed = self.s.m.cmp(call, pred::NE, was, now_t);
            let not_instance = self.s.m.bin(call, Bin::Xor, instance, yes);
            let commit = self.s.m.bin(call, Bin::And, narrowed, not_instance);
            let (keep, kept) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(call, Term::CondBr(commit, keep, kept));
            let void = self.s.t.void;
            self.s.op(keep, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[query]);
            emitted(2);
            self.s.m.terminate(keep, Term::Br(kept));
            at = kept;
        }
        let i1 = self.s.t.i1;
        let more = self.s.op(at, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[query]);
        emitted(1);
        let no = self.s.m.bool(false);
        // `VICTORY_HWRT_SKIP=1`: the next candidate in the instance the title is in after a
        // triangle (its base still the bottom level's at the back edge) is its next triangle step:
        // no instance step for it.
        let mut incoming_more = vec![(more, at), (no, c)];
        let mut incoming_same = vec![(no, at), (no, c)];
        if skip_on() {
            let (get, got) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(at, Term::CondBr(more, get, got));
            let i32t = self.s.t.i32;
            let id = self.s.op(get, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 202, &[query]);
            let same = self.s.m.cmp(get, pred::EQ, id, now[INSTANCE_ID]);
            emitted(3);
            self.s.m.terminate(get, Term::Br(got));
            self.s.m.terminate(got, Term::Br(called));
            let more_got = self.s.m.phi(got, i1);
            self.s.m.set_phi(more_got, vec![(yes, get), (no, at)]);
            let same_got = self.s.m.phi(got, i1);
            self.s.m.set_phi(same_got, vec![(same, get), (no, at)]);
            incoming_more = vec![(more_got, got), (no, c)];
            incoming_same = vec![(same_got, got), (no, c)];
        } else {
            self.s.m.terminate(at, Term::Br(called));
        }
        self.cur = called;
        let more = {
            let phi = self.s.m.phi(called, i1);
            self.s.m.set_phi(phi, incoming_more);
            phi
        };
        let same = {
            let phi = self.s.m.phi(called, i1);
            self.s.m.set_phi(phi, incoming_same);
            phi
        };
        // None left: the lane leaves.
        let not_more = self.s.m.bin(called, Bin::Xor, more, yes);
        let mut done = self.s.m.bin(called, Bin::And, ask, not_more);
        let mut mode_now = now[MODE];
        let mut moving = is_hw;
        let mut called = called;
        // VICTORY_HWRT_GEOMETRY: a geometry walk's lane in `HW` whose query has no candidate left
        // and committed a hit closer than the title's extent (opaque geometry the title has not
        // seen): the title is shown that hit (mode `OPAQUE`, an instance step next) in place of
        // leaving.
        if let (true, Some((_, now_t))) = (self.walks[k].geometry, extent) {
            let plain_hw = self.s.m.cmp(called, pred::EQ, now[MODE], hw);
            let need = self.s.m.bin(called, Bin::And, done, plain_hw);
            let (read, got) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(called, Term::CondBr(need, read, got));
            self.cur = read;
            let (i32t, f32t, i1) = (self.s.t.i32, self.s.t.f32, self.s.t.i1);
            let status = self.s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[query]);
            let triangle = self.s.m.i32(COMMITTED_TRIANGLE);
            let is_triangle = self.s.m.cmp(read, pred::EQ, status, triangle);
            let t = self.s.op(read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[query]);
            let title_t = self.as_float(now_t);
            let read_end = self.cur;
            let closer = self.s.m.cmp(read_end, pred::OLT, t, title_t);
            let unseen = self.s.m.bin(read_end, Bin::And, is_triangle, closer);
            self.s.m.terminate(read_end, Term::Br(got));
            self.cur = got;
            let inject = self.s.m.phi(got, i1);
            self.s.m.set_phi(inject, vec![(unseen, read_end), (no, called)]);
            let keep = self.s.m.bin(got, Bin::Xor, inject, yes);
            done = self.s.m.bin(got, Bin::And, done, keep);
            let shown = self.s.m.i32(OPAQUE);
            mode_now = self.s.m.select(got, inject, shown, mode_now);
            called = got;
        }
        // An opaque walk in mode `OPAQUE` where the title stays and did not go into the
        // instance: after the triangle it took (narrowed the extent on), the closest, it is done;
        // after an instance or a triangle it turned down, it starts over on the candidate path.
        if let (Some(committed), Some(ray), Some((was, now_t))) = (self.walks[k].committed, self.walks[k].ray, extent) {
            let ask_o = self.s.m.bin(called, Bin::And, committed, stays);
            let ask_o = self.s.m.bin(called, Bin::And, ask_o, not_in);
            let narrowed = self.s.m.cmp(called, pred::NE, was, now_t);
            let not_instance = self.s.m.bin(called, Bin::Xor, instance, yes);
            let took = self.s.m.bin(called, Bin::And, narrowed, not_instance);
            // (VICTORY_HWRT_BOUND: never a start-over)
            let not_took = if super::super::hwrt_bound() { self.s.m.bool(false) } else { self.s.m.bin(called, Bin::Xor, took, yes) };
            let again = self.s.m.bin(called, Bin::And, ask_o, not_took);
            // (`VICTORY_HWRT_COUNT=1`: start-overs)
            if super::super::hwrt_count() {
                self.cur = called;
                self.hwrt_count(7, again);
                // why: at the instance (the title did not go into it), or at a back-facing
                // triangle (as the title faces it)
                let at_instance = self.s.m.bin(self.cur, Bin::And, again, instance);
                self.hwrt_count(10, at_instance);
                let i1 = self.s.t.i1;
                let i32t = self.s.t.i32;
                let c = self.cur;
                let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[query]);
                let contribution = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 215, &[query]);
                let one_k = self.s.m.i32(1);
                let zero_k = self.s.m.i32(0);
                let swapped = self.s.m.bin(c, Bin::And, contribution, one_k);
                let swapped = self.s.m.cmp(c, pred::NE, swapped, zero_k);
                let front = self.s.m.bin(c, Bin::Xor, front, swapped);
                let back = self.s.m.bin(c, Bin::Xor, front, yes);
                let at_triangle = self.s.m.bin(c, Bin::Xor, instance, yes);
                let at_triangle = self.s.m.bin(c, Bin::And, again, at_triangle);
                let at_back = self.s.m.bin(c, Bin::And, at_triangle, back);
                self.hwrt_count(11, at_back);
                called = self.cur;
            }
            let (retrace, retraced) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(called, Term::CondBr(again, retrace, retraced));
            self.cur = retrace;
            let (_, which, _) = self.hwrt_context(now[TLAS]);
            let mode_traced = self.hwrt_trace_as(query, which, &ray, w.mask, Trace::Again);
            let traced = self.cur;
            self.s.m.terminate(traced, Term::Br(retraced));
            self.cur = retraced;
            let i32t = self.s.t.i32;
            let after = self.s.m.phi(retraced, i32t);
            self.s.m.set_phi(after, vec![(mode_traced, traced), (now[MODE], called)]);
            // Done: the title took the hit, or the new query has no candidate.
            let again_mode = self.s.m.i32(if super::super::hwrt_geometry() { HW_ALL } else { HW });
            let found = self.s.m.cmp(retraced, pred::EQ, after, again_mode);
            let lost = self.s.m.bin(retraced, Bin::Xor, found, yes);
            let gone = self.s.m.bin(retraced, Bin::Or, took, lost);
            let gone = self.s.m.bin(retraced, Bin::And, ask_o, gone);
            done = self.s.m.bin(retraced, Bin::Or, done, gone);
            mode_now = after;
            moving = self.s.m.bin(retraced, Bin::Or, is_hw, committed);
            called = retraced;
        }
        let (cond, mode) = if !per_lane {
            let miss = self.s.m.i32(MISS);
            (cond, self.s.m.select(called, done, miss, mode_now))
        } else if stays_taken {
            (self.s.m.select(called, done, no, cond), mode_now)
        } else {
            (self.s.m.select(called, done, yes, cond), mode_now)
        };
        // The next step: the triangle after an instance the title went into (or, with the skip,
        // the next triangle of the instance it is in), else an instance.
        let inside = self.s.m.cmp(called, pred::NE, base_next, now[TLAS]);
        let next_here = self.s.m.bin(called, Bin::And, inside, same);
        let triangle = self.s.m.bin(called, Bin::Or, went_in, next_here);
        let step = self.s.m.select(called, triangle, zero, one);
        let step = self.s.m.select(called, moving, step, now[STEP]);
        self.walks[k].next = Some([mode, step, now[TLAS], now[ELEMENTS], now[INSTANCE_ID], now[VERSION], now[FIRST], now[FIRST_BASE]]);
        Ok(cond)
    }

    /// The walks' state phis get what flows into them.
    pub(super) fn hwrt_fill(&mut self) {
        for r in std::mem::take(&mut self.walks) {
            for (phi, incoming) in r.phis.into_iter().zip(r.incoming) {
                self.s.m.set_phi(phi, incoming);
            }
        }
    }
}
