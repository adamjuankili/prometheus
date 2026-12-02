//! LDS addresses that hold the thread's own index in a bit field (EXP-0056).
//!
//! A console wave64 program run as two host waves of 32 has to order the halves' LDS accesses
//! wherever one half could read or overwrite what the other wrote. Where not every lane runs,
//! the two host waves cannot meet, so such a region is refused ([`super::lds::analyze`]) and the
//! branches around it are taken wave-wide, at two group barriers each and a barrier before every
//! LDS access inside. No order is needed when no two threads of the group ever touch the same
//! byte in the region: then nothing one thread does there is seen by another, whatever the
//! order. [`thread_fields`] proves that from the bits of the addresses alone. For every access,
//! bits `s..s+n` of its byte address are the thread's index in the group (`n` = log2 of the
//! group's size, the same `s` for all of them), the bits below `s` are a constant, and the access
//! stays inside that slot of `2^s` bytes. The addresses of two threads then differ in those bits,
//! whatever the other bits hold. The title's ray walks keep a stack per lane that way (the lane
//! times 4 plus the depth times 256, wrapped to the stack's size), and cooperative loads that
//! advance by the group's size (`tid + 64 * k`) write such slots too.
//!
//! The bits are followed through the program's own instructions, each by its exact meaning: a
//! constant bit, a bit of the thread's index (the thread id inputs, `v_mbcnt` of all lanes), or
//! not known. Additions carry exactly where the bits say they may, shifts and masks move bits,
//! a join keeps a bit only where every way into it agrees, a loop is followed until nothing
//! changes, and anything else is not known. Nothing is taken on trust of an instruction
//! sequence.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::io::{Input, Io};
use crate::ir::{PARKED, Program, Reg, Value};
use crate::resource::inline;
use crate::structure::Structured;

/// What is known of one bit of a 32-bit value in every thread that computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Bit {
    /// Not yet worked out (the start of the search: a loop's join before its back edge).
    Top,
    Zero,
    One,
    /// Bit `j` of the thread's index in its group (`x + nx * (y + ny * z)`).
    Thread(u8),
    Any,
}

use Bit::{Any, One, Thread, Top, Zero};

type Bits = [Bit; 32];

const TOP: Bits = [Top; 32];
const ANY: Bits = [Any; 32];

/// The values a proof may follow before it gives up (as not proven).
const MAX_SLICE: usize = 1 << 14;
/// Rounds over a slice before it gives up (each bit only ever loses what is known of it).
const MAX_ROUNDS: usize = 80;

fn konst(c: u32) -> Bits {
    std::array::from_fn(|i| if c >> i & 1 != 0 { One } else { Zero })
}

/// The constant `b` holds, if every bit is known.
fn value(b: &Bits) -> Option<u32> {
    let mut v = 0u32;
    for (i, &x) in b.iter().enumerate() {
        match x {
            Zero => {}
            One => v |= 1 << i,
            _ => return None,
        }
    }
    Some(v)
}

fn known(x: Bit) -> Option<bool> {
    match x {
        Zero => Some(false),
        One => Some(true),
        _ => None,
    }
}

fn meet(a: Bit, b: Bit) -> Bit {
    match (a, b) {
        (Top, x) | (x, Top) => x,
        (x, y) if x == y => x,
        _ => Any,
    }
}

fn meet_bits(a: &Bits, b: &Bits) -> Bits {
    std::array::from_fn(|i| meet(a[i], b[i]))
}

fn has_top(b: &Bits) -> bool {
    b.contains(&Top)
}

fn not(x: Bit) -> Bit {
    match x {
        Zero => One,
        One => Zero,
        Top => Top,
        _ => Any,
    }
}

/// The sum bit of `x + y + c`.
fn xor3(x: Bit, y: Bit, c: Bit) -> Bit {
    let all = [x, y, c];
    let ks: Vec<bool> = all.iter().filter_map(|&b| known(b)).collect();
    match ks.len() {
        3 => {
            if ks.iter().filter(|&&k| k).count() % 2 == 1 {
                One
            } else {
                Zero
            }
        }
        2 => {
            let odd = ks.iter().filter(|&&k| k).count() % 2 == 1;
            let other = all.into_iter().find(|&b| known(b).is_none()).unwrap_or(Any);
            if odd { not(other) } else { other }
        }
        _ => Any,
    }
}

/// The carry out of `x + y + c`.
fn maj(x: Bit, y: Bit, c: Bit) -> Bit {
    let all = [x, y, c];
    let zeros = all.iter().filter(|&&b| b == Zero).count();
    let ones = all.iter().filter(|&&b| b == One).count();
    if zeros >= 2 {
        Zero
    } else if ones >= 2 {
        One
    } else if zeros == 1 && ones == 1 {
        all.into_iter().find(|&b| known(b).is_none()).unwrap_or(Any)
    } else {
        Any
    }
}

fn add_c(a: &Bits, b: &Bits, carry: Bit) -> Bits {
    if has_top(a) || has_top(b) {
        return TOP;
    }
    let mut out = ANY;
    let mut c = carry;
    for i in 0..32 {
        out[i] = xor3(a[i], b[i], c);
        c = maj(a[i], b[i], c);
    }
    out
}

fn add(a: &Bits, b: &Bits) -> Bits {
    add_c(a, b, Zero)
}

fn sub(a: &Bits, b: &Bits) -> Bits {
    if has_top(b) {
        return TOP;
    }
    let nb: Bits = std::array::from_fn(|i| not(b[i]));
    add_c(a, &nb, One)
}

/// The shift amount `b` gives (its low five bits), if those are known.
fn amount(b: &Bits) -> Option<u32> {
    let mut v = 0;
    for (i, &x) in b.iter().take(5).enumerate() {
        v |= u32::from(known(x)?) << i;
    }
    Some(v)
}

fn shl(a: &Bits, k: &Bits) -> Bits {
    if has_top(a) || has_top(k) {
        return TOP;
    }
    let Some(k) = amount(k) else { return ANY };
    let k = k as usize;
    std::array::from_fn(|i| if i >= k { a[i - k] } else { Zero })
}

fn lshr(a: &Bits, k: &Bits) -> Bits {
    if has_top(a) || has_top(k) {
        return TOP;
    }
    let Some(k) = amount(k) else { return ANY };
    let k = k as usize;
    std::array::from_fn(|i| if i + k < 32 { a[i + k] } else { Zero })
}

fn ashr(a: &Bits, k: &Bits) -> Bits {
    if has_top(a) || has_top(k) {
        return TOP;
    }
    let Some(k) = amount(k) else { return ANY };
    let k = k as usize;
    std::array::from_fn(|i| if i + k < 32 { a[i + k] } else { a[31] })
}

fn and(a: &Bits, b: &Bits) -> Bits {
    if has_top(a) || has_top(b) {
        return TOP;
    }
    std::array::from_fn(|i| match (a[i], b[i]) {
        (Zero, _) | (_, Zero) => Zero,
        (One, y) => y,
        (x, One) => x,
        (x, y) if x == y => x,
        _ => Any,
    })
}

fn or(a: &Bits, b: &Bits) -> Bits {
    if has_top(a) || has_top(b) {
        return TOP;
    }
    std::array::from_fn(|i| match (a[i], b[i]) {
        (One, _) | (_, One) => One,
        (Zero, y) => y,
        (x, Zero) => x,
        (x, y) if x == y => x,
        _ => Any,
    })
}

fn xor(a: &Bits, b: &Bits) -> Bits {
    if has_top(a) || has_top(b) {
        return TOP;
    }
    std::array::from_fn(|i| match (a[i], b[i]) {
        (Zero, y) => y,
        (x, Zero) => x,
        (One, One) => Zero,
        (One, y) | (y, One) => not(y),
        _ => Any,
    })
}

/// Low 32 bits of `a * b`: exact for constants, a shift for a power of two, else only the
/// known low zeros.
fn mul(a: &Bits, b: &Bits) -> Bits {
    if has_top(a) || has_top(b) {
        return TOP;
    }
    match (value(a), value(b)) {
        (Some(x), Some(y)) => return konst(x.wrapping_mul(y)),
        (Some(0), _) | (_, Some(0)) => return konst(0),
        (Some(x), None) if x.is_power_of_two() => return shl(b, &konst(x.trailing_zeros())),
        (None, Some(y)) if y.is_power_of_two() => return shl(a, &konst(y.trailing_zeros())),
        _ => {}
    }
    let tz = |b: &Bits| b.iter().take_while(|&&x| x == Zero).count();
    let zeros = tz(a) + tz(b);
    std::array::from_fn(|i| if i < zeros { Zero } else { Any })
}

fn low24(a: &Bits) -> Bits {
    std::array::from_fn(|i| if i < 24 { a[i] } else { Zero })
}

/// What the proof needs of a program.
struct Eval<'a> {
    p: &'a Program,
    st: &'a Structured,
    def_inst: HashMap<Value, (usize, usize)>,
    def_phi: HashMap<Value, (usize, usize)>,
    inputs: HashMap<Value, Input>,
    threads: [u32; 3],
    bits: HashMap<Value, Bits>,
    /// Guarded definitions that every lane running the accesses they reach ran: their new
    /// value is all those lanes have ([`thread_fields`]).
    trusted: HashSet<Value>,
}

/// An operand of a definition, as [`Eval::deps`] and [`Eval::transfer`] see it.
enum Src {
    Bits(Bits),
    Val(Value),
}

impl<'a> Eval<'a> {
    fn new(p: &'a Program, st: &'a Structured, io: &Io, threads: [u32; 3]) -> Self {
        let mut def_inst = HashMap::new();
        let mut def_phi = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, k));
            }
            for (k, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    def_inst.insert(v, (b, k));
                }
            }
        }
        let inputs = io.inputs.iter().copied().collect();
        Self { p, st, def_inst, def_phi, inputs, threads, bits: HashMap::new(), trusted: HashSet::new() }
    }

    /// Whether the lanes that run `(b, k)` keep an old value of what it writes (a guard),
    /// that matters for the accesses here.
    fn keeps_old(&self, v: Value, b: usize, k: usize) -> bool {
        self.st.guards[b][k].is_some() && !self.trusted.contains(&v)
    }

    /// The thread's index bits of input `c` of the thread id.
    fn thread_id(&self, c: usize) -> Bits {
        let count = self.threads[c].max(1);
        let below: Option<u32> = self.threads[..c]
            .iter()
            .try_fold(0u32, |acc, &n| n.max(1).is_power_of_two().then(|| acc + n.max(1).trailing_zeros()));
        let width = u32::BITS - (count - 1).leading_zeros();
        std::array::from_fn(|i| {
            let i = i as u32;
            if i >= width {
                Zero
            } else if let Some(base) = below.filter(|_| count.is_power_of_two()) {
                Thread((base + i) as u8)
            } else {
                Any
            }
        })
    }

    /// The console lane (`v_mbcnt` of all lanes): the thread's index modulo 64.
    fn lane(&self) -> Bits {
        let group: u32 = self.threads.iter().map(|&n| n.max(1)).product();
        std::array::from_fn(|i| if i < 6 && (1u32 << i) < group { Thread(i as u8) } else { Zero })
    }

    fn src(&self, inst: &crate::ir::Inst, op: &Operand) -> Src {
        match *op {
            Operand::Const(c) => inline(c).map_or(Src::Bits(ANY), |v| Src::Bits(konst(v))),
            Operand::Literal(x) => Src::Bits(konst(x)),
            Operand::Scalar { code, .. } if code == NULL => Src::Bits(konst(0)),
            Operand::Scalar { code, dwords: 1 } if code < 106 || (124..126).contains(&code) || code >= PARKED => {
                inst.read(Reg::S(code)).map_or(Src::Bits(ANY), Src::Val)
            }
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).map_or(Src::Bits(ANY), Src::Val),
            _ => Src::Bits(ANY),
        }
    }

    /// Whether `v` is `v_mbcnt_lo_u32_b32(-1, 0)` (`lo`) or `v_mbcnt_hi_u32_b32(-1, 0)`.
    fn mbcnt_zero(&self, v: Value, lo: bool) -> bool {
        let Some(&(b, k)) = self.def_inst.get(&v) else { return false };
        let inst = &self.p.blocks[b].insts[k];
        let want = if lo { "v_mbcnt_lo_u32_b32" } else { "v_mbcnt_hi_u32_b32" };
        let Fields::Valu(f) = &inst.fields else { return false };
        inst.name() == want
            && !self.keeps_old(v, b, k)
            && matches!(f.src.as_slice(), [a, z] if self.is_const(inst, a, u32::MAX) && self.is_const(inst, z, 0))
    }

    fn is_const(&self, inst: &crate::ir::Inst, op: &Operand, c: u32) -> bool {
        matches!(self.src(inst, op), Src::Bits(b) if value(&b) == Some(c))
    }

    /// The definition of `v`: its operands (values or constants) and how they combine.
    fn sources(&self, v: Value) -> Option<(usize, usize, Vec<Src>)> {
        let &(b, k) = self.def_inst.get(&v)?;
        let inst = &self.p.blocks[b].insts[k];
        let srcs: Vec<Src> = match &inst.fields {
            Fields::Valu(f) => {
                if f.neg != 0
                    || f.abs != 0
                    || f.neg_hi != 0
                    || f.opsel != 0
                    || f.opsel_hi != 0
                    || f.clamp
                    || f.omod != 0
                    || f.sdwa.is_some()
                    || f.dpp.is_some()
                    || !matches!(f.dst, Some(Operand::Vector { reg, dwords: 1 }) if inst.write(Reg::V(reg)) == Some(v))
                {
                    return None;
                }
                f.src.iter().map(|op| self.src(inst, op)).collect()
            }
            Fields::Sop { dst, src, imm } => {
                if !matches!(dst, Some(Operand::Scalar { code, dwords: 1 }) if inst.write(Reg::S(*code)) == Some(v)) {
                    return None;
                }
                let mut s: Vec<Src> = src.iter().map(|op| self.src(inst, op)).collect();
                if let Some(imm) = imm {
                    s.push(Src::Bits(konst(i32::from(*imm as i16) as u32)));
                }
                s
            }
            _ => return None,
        };
        Some((b, k, srcs))
    }

    /// The values `v`'s bits are worked out from.
    fn deps(&self, v: Value) -> Vec<Value> {
        if let Some(&(b, k)) = self.def_phi.get(&v) {
            return self.p.blocks[b].phis[k].args.clone();
        }
        let Some((b, k, srcs)) = self.sources(v) else { return Vec::new() };
        let mut out: Vec<Value> = srcs.iter().filter_map(|s| if let Src::Val(x) = s { Some(*x) } else { None }).collect();
        let inst = &self.p.blocks[b].insts[k];
        if self.st.guards[b][k].is_some()
            && let Some(Operand::Vector { reg, .. }) = (match &inst.fields {
                Fields::Valu(f) => f.dst,
                _ => None,
            })
            && let Some(old) = inst.read(Reg::V(reg))
        {
            out.push(old);
        }
        out
    }

    fn get(&self, s: &Src) -> Bits {
        match s {
            Src::Bits(b) => *b,
            Src::Val(v) => self.bits.get(v).copied().unwrap_or(TOP),
        }
    }

    /// `v`'s bits from what is known of its operands now.
    fn transfer(&self, v: Value) -> Bits {
        if let Some(input) = self.inputs.get(&v) {
            return match *input {
                Input::ThreadIdInGroup(c) if c < 3 => self.thread_id(usize::from(c)),
                _ => ANY,
            };
        }
        if let Some(&(b, k)) = self.def_phi.get(&v) {
            let phi = &self.p.blocks[b].phis[k];
            return phi.args.iter().fold(TOP, |acc, a| meet_bits(&acc, &self.bits.get(a).copied().unwrap_or(TOP)));
        }
        let Some((b, k, srcs)) = self.sources(v) else { return ANY };
        let inst = &self.p.blocks[b].insts[k];
        let s = |i: usize| srcs.get(i).map_or(ANY, |x| self.get(x));
        let name = inst.name();
        let out = match name {
            "v_mov_b32" | "s_mov_b32" | "s_movk_i32" => s(0),
            "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32" | "s_addk_i32" => add(&s(0), &s(1)),
            "v_add3_u32" => add(&add(&s(0), &s(1)), &s(2)),
            "v_sub_nc_u32" | "v_sub_u32" | "s_sub_u32" | "s_sub_i32" => sub(&s(0), &s(1)),
            "v_subrev_nc_u32" | "v_subrev_u32" => sub(&s(1), &s(0)),
            "v_lshlrev_b32" => shl(&s(1), &s(0)),
            "v_lshrrev_b32" => lshr(&s(1), &s(0)),
            "v_ashrrev_i32" => ashr(&s(1), &s(0)),
            "s_lshl_b32" => shl(&s(0), &s(1)),
            "s_lshr_b32" => lshr(&s(0), &s(1)),
            "s_lshl1_add_u32" => add(&shl(&s(0), &konst(1)), &s(1)),
            "s_lshl2_add_u32" => add(&shl(&s(0), &konst(2)), &s(1)),
            "s_lshl3_add_u32" => add(&shl(&s(0), &konst(3)), &s(1)),
            "s_lshl4_add_u32" => add(&shl(&s(0), &konst(4)), &s(1)),
            "v_lshl_add_u32" => add(&shl(&s(0), &s(1)), &s(2)),
            "v_add_lshl_u32" => shl(&add(&s(0), &s(1)), &s(2)),
            "v_lshl_or_b32" => or(&shl(&s(0), &s(1)), &s(2)),
            "v_and_or_b32" => or(&and(&s(0), &s(1)), &s(2)),
            "v_or3_b32" => or(&or(&s(0), &s(1)), &s(2)),
            "v_and_b32" | "s_and_b32" => and(&s(0), &s(1)),
            "v_or_b32" | "s_or_b32" => or(&s(0), &s(1)),
            "v_xor_b32" | "s_xor_b32" => xor(&s(0), &s(1)),
            "v_mul_lo_u32" | "s_mul_i32" | "s_mulk_i32" => mul(&s(0), &s(1)),
            "v_mul_u32_u24" => mul(&low24(&s(0)), &low24(&s(1))),
            "v_mad_u32_u24" => add(&mul(&low24(&s(0)), &low24(&s(1))), &s(2)),
            "v_bfe_u32" => {
                let (x, o, w) = (s(0), s(1), s(2));
                if has_top(&x) || has_top(&o) || has_top(&w) {
                    TOP
                } else {
                    match (value(&o), value(&w)) {
                        (Some(o), Some(w)) => {
                            let w = (w & 31) as usize;
                            let shifted = lshr(&x, &konst(o & 31));
                            std::array::from_fn(|i| if i < w { shifted[i] } else { Zero })
                        }
                        _ => ANY,
                    }
                }
            }
            "v_cndmask_b32" => meet_bits(&s(0), &s(1)),
            "v_mbcnt_hi_u32_b32" | "v_mbcnt_lo_u32_b32" => {
                // the lane: the pair of counts over every lane, either way round
                let lo = name == "v_mbcnt_hi_u32_b32";
                let other = match srcs.get(1) {
                    Some(Src::Val(x)) => self.mbcnt_zero(*x, lo),
                    _ => false,
                };
                if other && matches!(srcs.first(), Some(Src::Bits(b)) if value(b) == Some(u32::MAX)) {
                    self.lane()
                } else {
                    ANY
                }
            }
            _ => ANY,
        };
        if self.keeps_old(v, b, k) {
            // lanes the guard leaves out keep the register's old value
            let old = match &inst.fields {
                Fields::Valu(f) => match f.dst {
                    Some(Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).map(|o| self.bits.get(&o).copied().unwrap_or(TOP)),
                    _ => None,
                },
                _ => None,
            };
            return match old {
                Some(o) if has_top(&o) || has_top(&out) => TOP,
                Some(o) => meet_bits(&out, &o),
                None => ANY,
            };
        }
        out
    }

    /// `VICTORY_WAVE_WHY=1`: the values `v` is made of, nearest first, with their bits.
    fn explain(&self, v: Value) {
        if std::env::var_os("VICTORY_WAVE_WHY").is_none() {
            return;
        }
        let mut seen = HashSet::new();
        let mut queue = std::collections::VecDeque::from([v]);
        let mut shown = 0;
        while let Some(v) = queue.pop_front() {
            if !seen.insert(v) || shown >= 24 {
                continue;
            }
            shown += 1;
            let what = if let Some(&(b, k)) = self.def_inst.get(&v) {
                let i = &self.p.blocks[b].insts[k];
                format!("{:#x} {}{}", i.machine.offset, i.name(), if self.keeps_old(v, b, k) { " (guarded)" } else { "" })
            } else if let Some(&(b, _)) = self.def_phi.get(&v) {
                format!("join at {:#x}", self.p.blocks[b].offset)
            } else {
                "input".to_owned()
            };
            let bits: String = self.bits.get(&v).map_or("-".to_owned(), |b| {
                b.iter()
                    .rev()
                    .map(|x| match x {
                        Zero => "0".to_owned(),
                        One => "1".to_owned(),
                        Thread(j) => format!("t{j}"),
                        Top => "?".to_owned(),
                        Any => "x".to_owned(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            });
            eprintln!("THREAD-BITS   v{} = {what}: [{bits}]", v.0);
            queue.extend(self.deps(v));
        }
    }

    /// Works out the bits of `roots` and what they come from; `None` if the slice is too large
    /// or does not settle.
    fn solve(&mut self, roots: &[Value]) -> Option<()> {
        let mut order: Vec<Value> = Vec::new();
        let mut seen: HashSet<Value> = HashSet::new();
        // (post-order: operands before the values made of them, where there is no loop)
        let mut stack: Vec<(Value, bool)> = roots.iter().map(|&v| (v, false)).collect();
        while let Some((v, done)) = stack.pop() {
            if done {
                order.push(v);
                continue;
            }
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > MAX_SLICE {
                return None;
            }
            stack.push((v, true));
            for d in self.deps(v) {
                if !seen.contains(&d) {
                    stack.push((d, false));
                }
            }
        }
        for &v in &order {
            self.bits.insert(v, TOP);
        }
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for &v in &order {
                let new = self.transfer(v);
                if self.bits.get(&v) != Some(&new) {
                    self.bits.insert(v, new);
                    changed = true;
                }
            }
            if !changed {
                // what stays not worked out (a loop no way into gives) is not known
                for b in self.bits.values_mut() {
                    for x in b.iter_mut() {
                        if *x == Top {
                            *x = Any;
                        }
                    }
                }
                return Some(());
            }
        }
        None
    }
}

/// One LDS access of a region: its instruction (block, index), its byte offset past the
/// address operand, and its width in bytes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Site {
    pub block: usize,
    pub inst: usize,
    pub off: u64,
    pub width: u64,
}

/// Whether no two threads of a group of `threads` touch the same LDS byte in `sites`
/// (module docs).
pub(super) fn thread_fields(p: &Program, st: &Structured, io: &Io, threads: [u32; 3], sites: &[Site]) -> bool {
    let group: u32 = threads.iter().map(|&n| n.max(1)).product();
    if sites.is_empty() || group < 2 || !group.is_power_of_two() {
        return false;
    }
    let n = group.trailing_zeros() as usize;
    let mut eval = Eval::new(p, st, io, threads);
    let mut roots = Vec::new();
    let mut addrs = Vec::with_capacity(sites.len());
    for s in sites {
        let Some(inst) = p.blocks.get(s.block).and_then(|b| b.insts.get(s.inst)) else { return false };
        let Fields::Ds { addr: Some(op), .. } = &inst.fields else { return false };
        let src = eval.src(inst, op);
        if let Src::Val(v) = src {
            roots.push(v);
        }
        let Ok(off) = u32::try_from(s.off) else { return false };
        addrs.push((src, off, s.width));
    }
    // A guarded definition (lanes outside its guard keep the old value) is taken as its new
    // value where every lane running each access it reaches ran it: the access's lanes (its
    // block's reach and its own guard) all have the definition's guard. Only where it reaches
    // the access through no join (a loop carries a value through one, from a round whose lane
    // conditions are not this round's).
    let closure = |from: Vec<Value>| -> Option<HashSet<Value>> {
        let mut seen: HashSet<Value> = HashSet::new();
        let mut stack = from;
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > MAX_SLICE {
                return None;
            }
            stack.extend(eval.deps(v));
        }
        Some(seen)
    };
    let mut reached_by: HashMap<Value, Vec<usize>> = HashMap::new();
    let mut past_join: Vec<HashSet<Value>> = Vec::with_capacity(sites.len());
    for (i, src) in addrs.iter().map(|a| &a.0).enumerate() {
        let Src::Val(root) = src else {
            past_join.push(HashSet::new());
            continue;
        };
        let Some(all) = closure(vec![*root]) else { return false };
        let joined: Vec<Value> = all.iter().filter(|v| eval.def_phi.contains_key(v)).flat_map(|&v| eval.deps(v)).collect();
        let Some(beyond) = closure(joined) else { return false };
        for &v in &all {
            reached_by.entry(v).or_default().push(i);
        }
        past_join.push(beyond);
    }
    for (v, users) in &reached_by {
        let Some(&(b, k)) = eval.def_inst.get(v) else { continue };
        let Some(guard) = st.guards[b][k] else { continue };
        let all_ran = users.iter().all(|&i| {
            let s = &sites[i];
            let mut lanes = vec![(st.reach[s.block], true), (guard, false)];
            if let Some(g) = st.guards[s.block][s.inst] {
                lanes.push((g, true));
            }
            !past_join[i].contains(v) && !st.bools.meet(&lanes)
        });
        if all_ran {
            eval.trusted.insert(*v);
        }
    }
    if eval.solve(&roots).is_none() {
        why_not(p, sites.first(), "the bits did not settle", None);
        return false;
    }
    let mut slot: Option<usize> = None;
    for (site, (src, off, width)) in sites.iter().zip(&addrs) {
        let bits = add(&eval.get(src), &konst(*off));
        // the field: bits s..s+n are the thread's index bits 0..n, in order
        let Some(s) = bits.iter().position(|&b| b == Thread(0)) else {
            why_not(p, Some(site), "no bit of the thread's index", Some(&bits));
            if let Src::Val(v) = src {
                eval.explain(*v);
            }
            return false;
        };
        if s + n > 32 || (0..n).any(|j| bits[s + j] != Thread(j as u8)) {
            why_not(p, Some(site), "not the whole index in order", Some(&bits));
            return false;
        }
        if slot.is_some_and(|t| t != s) {
            why_not(p, Some(site), "a field at another place", Some(&bits));
            return false;
        }
        slot = Some(s);
        // below the field: a constant, and the access inside its slot
        let mut low = [Zero; 32];
        low[..s].copy_from_slice(&bits[..s]);
        let Some(c) = value(&low) else {
            why_not(p, Some(site), "the bits below the field vary", Some(&bits));
            return false;
        };
        if u64::from(c) + width > 1u64 << s {
            why_not(p, Some(site), "an access past its slot", Some(&bits));
            return false;
        }
    }
    true
}

/// `VICTORY_WAVE_WHY=1`: why a region's addresses are not proven the threads' own.
fn why_not(p: &Program, site: Option<&Site>, what: &str, bits: Option<&Bits>) {
    if std::env::var_os("VICTORY_WAVE_WHY").is_none() {
        return;
    }
    let at = site
        .and_then(|s| p.blocks.get(s.block).and_then(|b| b.insts.get(s.inst)))
        .map_or(0, |i| i.machine.offset);
    let shown: String = bits.map_or(String::new(), |b| {
        b.iter()
            .rev()
            .map(|x| match x {
                Zero => "0".to_owned(),
                One => "1".to_owned(),
                Thread(j) => format!("t{j}"),
                Top => "?".to_owned(),
                Any => "x".to_owned(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    });
    eprintln!("THREAD-BITS not proven at {at:#x}: {what} [{shown}]");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(j: u8) -> Bit {
        Thread(j)
    }

    #[test]
    fn adding_a_multiple_of_the_field_keeps_the_field() {
        // lane * 4 + depth * 256, wrapped to 4096 bytes: bits 2..8 stay the lane's
        let mut lane = konst(0);
        for j in 0..6 {
            lane[j] = t(j as u8);
        }
        let slot = shl(&lane, &konst(2));
        let mut depth = ANY;
        for b in depth.iter_mut().take(8) {
            *b = Zero;
        }
        let a = and(&add(&slot, &depth), &konst(0xffc));
        for j in 0..6 {
            assert_eq!(a[2 + j], t(j as u8));
        }
        assert_eq!(&a[..2], &[Zero, Zero]);
        assert!(a[12..].iter().all(|&b| b == Zero));
    }

    #[test]
    fn a_carry_into_the_field_loses_it() {
        let mut lane = konst(0);
        for j in 0..6 {
            lane[j] = t(j as u8);
        }
        // lane + 1: bit 0 is not the lane's any more, nor are the bits a carry may reach
        let a = add(&lane, &konst(1));
        assert_eq!(a[0], Any);
        assert!(a[1..6].iter().all(|&b| b == Any));
        // lane - 64 keeps the low six bits (no borrow reaches them)
        let b = sub(&lane, &konst(64));
        for j in 0..6 {
            assert_eq!(b[j], t(j as u8));
        }
    }

    #[test]
    fn constants_add_exactly() {
        assert_eq!(value(&add(&konst(0xffff_fffe), &konst(3))), Some(1));
        assert_eq!(value(&sub(&konst(5), &konst(7))), Some(5u32.wrapping_sub(7)));
        assert_eq!(value(&mul(&konst(6), &konst(7))), Some(42));
        assert_eq!(value(&lshr(&konst(0x80), &konst(3))), Some(0x10));
        assert_eq!(value(&ashr(&konst(0x8000_0000), &konst(4))), Some(0xf800_0000));
    }

    #[test]
    fn a_join_keeps_only_what_both_ways_agree_on() {
        let a = konst(0b1010);
        let b = konst(0b1000);
        let m = meet_bits(&a, &b);
        assert_eq!(m[3], One);
        assert_eq!(m[1], Any);
        assert_eq!(m[0], Zero);
    }
}
