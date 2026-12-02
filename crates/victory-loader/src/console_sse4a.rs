//! SSE4a's EXTRQ and INSERTQ: the console's Zen 2 has them, an Intel CPU raises
//! STATUS_ILLEGAL_INSTRUCTION at every one, and [`super::emulate`] does its work in the exception
//! handler, a trip into Windows and back each time.
//!
//! - `VICTORY_SSE4A_STATS=1` (EXP-0070): the emulations a second, by form and by place (offset in
//!   the title's image), a line every `VICTORY_SSE4A_STATS_SECS` seconds (10), and once at the start
//!   the forms found in the image's code. Cost: two atomic adds per emulation.
//! - `VICTORY_SSE4A_PATCH=1` (EXP-0071): a place of an immediate form (`extrq xmm, imm8, imm8`,
//!   `insertq xmm, xmm, imm8, imm8`, 6 or 7 bytes) becomes, at its first fault, a `jmp rel32` to a
//!   thunk of ours that does the same with SSE2 and jumps back after it. The register forms (4 or
//!   5 bytes, the field from a register) stay emulated. Places replaced are kept in a list per image
//!   (`<cache>/sse4a/<hash>.txt`, offset and bytes) and replaced at the next start before the title
//!   runs.
//!
//! The thunks change no flag and no register but the instruction's destination, which gets what
//! the emulation gives it: the field in the low quadword, the high quadword zeroed. INSERTQ's needs
//! a scratch XMM register, kept 16 bytes below the stack pointer (`lea`, which changes no flag,
//! moves it first: the exception the emulation takes uses far more of the same stack). The jump
//! takes only the instruction's own bytes: nothing around it moves, and the instruction has no
//! memory operand to rebase.
//!
//! Replacing while the title runs: the 5 bytes of the jump go in with one 16-byte compare-exchange
//! when they lie in one aligned 16. When they cross into the next 16 (the instruction at offset 12
//! to 14 of its 16), they go in in three steps, each followed by `FlushProcessWriteBuffers` (an
//! interrupt to every processor that runs the process, which serializes them): `ud2` over the
//! first two bytes, the rest of the jump, the jump's first two bytes over the `ud2`. A thread that
//! meets the place meanwhile faults, and the emulation runs the bytes kept here, not those in
//! memory ([`kept`]). At offset 15 the place stays emulated until the next start.

use super::decode::{self, ConsoleOnly};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, fence};

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_SSE4A_STATS=1`.
pub(crate) fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_SSE4A_STATS"))
}

/// `VICTORY_SSE4A_PATCH=1`.
pub(crate) fn patch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_SSE4A_PATCH"))
}

/// Seconds between two stats lines.
fn stats_seconds() -> u64 {
    std::env::var("VICTORY_SSE4A_STATS_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(10)
        .max(1)
}

const FORMS: [&str; 4] = ["extrq imm", "extrq reg", "insertq imm", "insertq reg"];

/// The index of `what` in [`FORMS`].
fn form(what: ConsoleOnly) -> Option<usize> {
    match what {
        ConsoleOnly::Extrq { src: None, .. } => Some(0),
        ConsoleOnly::Extrq { .. } => Some(1),
        ConsoleOnly::Insertq { reg: false, .. } => Some(2),
        ConsoleOnly::Insertq { .. } => Some(3),
        _ => None,
    }
}

/// A place's state. From `PATCHING` on, the bytes at the place may be ours: a fault there runs
/// the bytes kept.
const NEW: u8 = 0;
const CLAIMED: u8 = 1;
const PATCHING: u8 = 2;
const PATCHED: u8 = 3;
/// A register form: no thunk, emulated.
const REGISTER_FORM: u8 = 4;
/// Not replaced (no room within reach, the page not writable): emulated, the bytes as they were.
const NOT_PATCHED: u8 = 5;
/// At offset 15 of its 16 bytes: emulated in this run, replaced at the next start.
const NEXT_START: u8 = 6;

/// A place in code where EXTRQ or INSERTQ faulted (or was replaced at the start).
struct Site {
    at: AtomicUsize,
    form: AtomicU8,
    state: AtomicU8,
    /// Replaced at the start, from the list.
    listed: AtomicBool,
    /// The instruction's bytes, as they were (from `CLAIMED` on).
    len: AtomicU8,
    bytes: [AtomicU64; 2],
    /// Emulations since the last stats line, and since the start.
    recent: AtomicU64,
    total: AtomicU64,
}

impl Site {
    const fn new() -> Self {
        Self {
            at: AtomicUsize::new(0),
            form: AtomicU8::new(0),
            state: AtomicU8::new(NEW),
            listed: AtomicBool::new(false),
            len: AtomicU8::new(0),
            bytes: [AtomicU64::new(0), AtomicU64::new(0)],
            recent: AtomicU64::new(0),
            total: AtomicU64::new(0),
        }
    }

    fn keep(&self, code: &[u8]) {
        let mut b = [0u8; 16];
        let n = code.len().min(16);
        b[..n].copy_from_slice(&code[..n]);
        self.bytes[0].store(
            u64::from_le_bytes(b[..8].try_into().unwrap_or_default()),
            Relaxed,
        );
        self.bytes[1].store(
            u64::from_le_bytes(b[8..].try_into().unwrap_or_default()),
            Relaxed,
        );
        self.len.store(n as u8, Relaxed);
    }

    fn kept(&self) -> ([u8; 16], usize) {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.bytes[0].load(Relaxed).to_le_bytes());
        b[8..].copy_from_slice(&self.bytes[1].load(Relaxed).to_le_bytes());
        (b, usize::from(self.len.load(Relaxed)).min(16))
    }
}

const SITES_LEN: usize = 4096;
static SITES: [Site; SITES_LEN] = [const { Site::new() }; SITES_LEN];
/// Whether any place is (being) replaced: until then [`kept`] looks at nothing.
static ANY: AtomicBool = AtomicBool::new(false);
/// A place replaced (or to be replaced at the next start) since the list was written.
static CHANGED: AtomicBool = AtomicBool::new(false);
/// Emulations since the last stats line, by form, and since the start.
static RECENT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static ALL: AtomicU64 = AtomicU64::new(0);
/// The title's image: base and size (places are listed by their offset in it).
static IMAGE: (AtomicUsize, AtomicUsize) = (AtomicUsize::new(0), AtomicUsize::new(0));
/// Where the list of places is written.
static LIST: OnceLock<PathBuf> = OnceLock::new();

/// The entry of `at`, made if `make` and there is room.
fn site(at: usize, make: bool) -> Option<&'static Site> {
    let first = (at as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52;
    for k in 0..64 {
        let s = &SITES[(first as usize + k) % SITES_LEN];
        let there = s.at.load(Acquire);
        if there == at {
            return Some(s);
        }
        if there == 0 {
            if !make {
                return None;
            }
            match s.at.compare_exchange(0, at, AcqRel, Acquire) {
                Ok(_) => return Some(s),
                Err(x) if x == at => return Some(s),
                Err(_) => {}
            }
        }
    }
    None
}

/// For the emulation, after it read `out` at `rip` and before it decodes them: the bytes kept for a
/// place replaced (or being replaced) here, put in `out`, and their length. (The caller's read
/// comes first: if it saw a byte of ours, this sees the state that says so.)
pub(super) fn kept(rip: usize, out: &mut [u8; 16]) -> Option<usize> {
    if !ANY.load(Acquire) {
        return None;
    }
    let s = site(rip, false)?;
    if !matches!(s.state.load(Acquire), PATCHING | PATCHED) {
        return None;
    }
    let (bytes, len) = s.kept();
    *out = bytes;
    Some(len)
}

/// An EXTRQ or INSERTQ the emulation is about to run at `at` (`code`: its `len` bytes and more):
/// counted, and replaced if asked.
///
/// # Safety
/// `at` is in code that stays mapped, where the instruction just faulted.
pub(super) unsafe fn fault(at: usize, code: &[u8], what: ConsoleOnly, len: usize) {
    let (stats, patch) = (stats_on(), patch_on());
    if !stats && !patch {
        return;
    }
    let Some(form) = form(what) else { return };
    if stats {
        RECENT[form].fetch_add(1, Relaxed);
        ALL.fetch_add(1, Relaxed);
    }
    let Some(s) = site(at, true) else { return };
    if stats {
        s.recent.fetch_add(1, Relaxed);
        s.total.fetch_add(1, Relaxed);
    }
    if s.state.load(Relaxed) == NEW {
        s.form.store(form as u8, Relaxed);
    }
    if patch
        && len <= code.len()
        && s.state.load(Relaxed) == NEW
        && s.state
            .compare_exchange(NEW, CLAIMED, AcqRel, Relaxed)
            .is_ok()
    {
        // SAFETY: by the caller.
        let state = unsafe { patch_live(at, &code[..len], what, s) };
        s.state.store(state, Release);
        if matches!(state, PATCHING | PATCHED | NEXT_START) {
            CHANGED.store(true, Relaxed);
        }
    }
}

/// A field length of SSE4a's six bits: 0 is 64.
fn field_len(len: u8) -> u32 {
    match len & 63 {
        0 => 64,
        n => u32::from(n),
    }
}

/// `prefix [rex] 0f op modrm` with two registers (`reg` may be a `/digit`).
fn rr(out: &mut Vec<u8>, prefix: u8, op: u8, reg: u8, rm: u8) {
    out.push(prefix);
    let rex = 0x40 | (reg >> 3 & 1) << 2 | (rm >> 3 & 1);
    if rex != 0x40 {
        out.push(rex);
    }
    out.extend([0x0f, op, 0xc0 | (reg & 7) << 3 | (rm & 7)]);
}

/// `movq a, b` (F3 0F 7E): the low quadword, the high one zeroed.
fn movq(out: &mut Vec<u8>, a: u8, b: u8) {
    rr(out, 0xf3, 0x7e, a, b);
}

const PSLLQ: u8 = 6;
const PSRLQ: u8 = 2;

/// `psllq` / `psrlq r, count` (66 0F 73 /6 or /2 ib), each quadword.
fn shift(out: &mut Vec<u8>, digit: u8, r: u8, count: u32) {
    if count > 0 {
        rr(out, 0x66, 0x73, digit, r);
        out.push(count as u8);
    }
}

/// `movdqu [rsp], r` (`op` 7F) or `movdqu r, [rsp]` (6F).
fn stack(out: &mut Vec<u8>, op: u8, r: u8) {
    out.push(0xf3);
    if r >= 8 {
        out.push(0x44);
    }
    out.extend([0x0f, op, 0x04 | (r & 7) << 3, 0x24]);
}

/// The thunk for the immediate form `what`, as code at `stub` that jumps to `back` at its end:
/// where it is entered (an offset in it) and its bytes. INSERTQ's starts with its 16-byte mask
/// (`stub` is 16-aligned). `None` for another instruction, or `back` out of reach.
pub(crate) fn thunk(what: ConsoleOnly, stub: usize, back: usize) -> Option<(usize, Vec<u8>)> {
    let mut out = Vec::with_capacity(80);
    let entry = match what {
        // dst = (dst >> idx) & ones(len), the high quadword zeroed
        ConsoleOnly::Extrq {
            dst,
            src: None,
            len,
            idx,
        } => {
            let (d, n, i) = (dst & 15, field_len(len), u32::from(idx & 63));
            movq(&mut out, d, d);
            if n + i >= 64 {
                shift(&mut out, PSRLQ, d, i);
            } else {
                shift(&mut out, PSLLQ, d, 64 - n - i);
                shift(&mut out, PSRLQ, d, 64 - n);
            }
            0
        }
        // dst = dst & !(ones(len) << idx) | (src & ones(len)) << idx, the high quadword zeroed
        ConsoleOnly::Insertq {
            dst,
            src,
            reg: false,
            len,
            idx,
        } => {
            let (d, s, n, i) = (dst & 15, src & 15, field_len(len), u32::from(idx & 63));
            let t = (0..3u8).find(|t| *t != d && *t != s)?;
            let ones = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
            out.extend((!(ones << i)).to_le_bytes());
            out.extend([0u8; 8]);
            out.extend([0x48, 0x8d, 0x64, 0x24, 0xf0]); // lea rsp, [rsp-16]
            stack(&mut out, 0x7f, t); // movdqu [rsp], t
            movq(&mut out, t, s); // t = src's low quadword
            if n + i >= 64 {
                shift(&mut out, PSLLQ, t, i);
            } else {
                shift(&mut out, PSLLQ, t, 64 - n);
                shift(&mut out, PSRLQ, t, 64 - n - i);
            }
            // pand d, [rip -> the mask]
            out.push(0x66);
            if d >= 8 {
                out.push(0x44);
            }
            out.extend([0x0f, 0xdb, 0x05 | (d & 7) << 3]);
            let end = stub as i64 + out.len() as i64 + 4;
            out.extend(i32::try_from(stub as i64 - end).ok()?.to_le_bytes());
            rr(&mut out, 0x66, 0xeb, d, t); // por d, t
            stack(&mut out, 0x6f, t); // movdqu t, [rsp]
            out.extend([0x48, 0x8d, 0x64, 0x24, 0x10]); // lea rsp, [rsp+16]
            16
        }
        _ => return None,
    };
    let from = stub + out.len();
    out.extend(super::jump(from, back)?);
    Some((entry, out))
}

/// A thunk `build` makes for the address it is given, put in the stub regions within reach of `at`
/// (made if needed): where it is entered.
fn place(at: usize, build: impl Fn(usize) -> Option<(usize, Vec<u8>)>) -> Option<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut stubs = super::STUBS.lock().unwrap_or_else(|e| e.into_inner());
    let put = |place: usize, used: &mut usize| -> Option<usize> {
        let stub = place + *used;
        let (entry, body) = build(stub)?;
        if *used + body.len() > super::STUBS_LEN || super::jump(at, stub + entry).is_none() {
            return None;
        }
        // SAFETY: inside the region made for code, past what is used of it: nothing runs it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
            FlushInstructionCache(GetCurrentProcess(), stub as *const _, body.len());
        }
        *used += body.len().next_multiple_of(16);
        Some(stub + entry)
    };
    for (place, used) in stubs.iter_mut() {
        if let Some(entry) = put(*place, used) {
            return Some(entry);
        }
    }
    let region = super::near(at)?;
    stubs.push((region, 0));
    let (region, used) = stubs.last_mut()?;
    put(*region, used)
}

/// `was` at `at` replaced by `new` in one 16-byte store that other threads see whole (they lie in
/// one aligned 16): whether they are there now. Nothing is written otherwise.
///
/// # Safety
/// `at` is in code that stays mapped.
unsafe fn store16(at: usize, was: &[u8], new: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let n = new.len();
    if was.len() != n
        || n == 0
        || (at & 15) + n > 16
        || !std::is_x86_feature_detected!("cmpxchg16b")
    {
        return false;
    }
    let _one = super::PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + n;
    let mut old = 0u32;
    // SAFETY: the aligned 16 bytes lie in one page of mapped code, made writable for the store and
    // put back; the processor has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let mut bytes = now.to_le_bytes();
            if bytes[here.clone()] == *new {
                break true;
            }
            if bytes[here.clone()] != *was {
                break false;
            }
            bytes[here.clone()].copy_from_slice(new);
            let there = std::arch::x86_64::cmpxchg16b(
                word,
                now,
                u128::from_le_bytes(bytes),
                SeqCst,
                SeqCst,
            );
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        done
    }
}

/// The jump over `was` at `at`, where its 5 bytes cross into the next aligned 16 (offset 12 to 14):
/// `ud2`, the rest, the jump's head (see the module notes). Whether the jump is there; if not, the
/// place may hold `ud2` (its state stays `PATCHING`, the bytes kept run).
///
/// # Safety
/// `at` is in code that stays mapped, and the place is `PATCHING` with its bytes kept.
unsafe fn store_across(at: usize, was: &[u8; 5], jump: &[u8; 5]) -> bool {
    use windows_sys::Win32::System::Threading::FlushProcessWriteBuffers;
    let k = 16 - (at & 15);
    if !(2..5).contains(&k) {
        return false;
    }
    // SAFETY: by the caller; every store lies in one aligned 16.
    unsafe {
        if !store16(at, &was[..2], &[0x0f, 0x0b]) {
            return false;
        }
        FlushProcessWriteBuffers();
        if k > 2 && !store16(at + 2, &was[2..k], &jump[2..k]) {
            return false;
        }
        if !store16(at + k, &was[k..], &jump[k..]) {
            return false;
        }
        FlushProcessWriteBuffers();
        let done = store16(at, &[0x0f, 0x0b], &jump[..2]);
        FlushProcessWriteBuffers();
        done
    }
}

/// Replaces the instruction `code` (all of it) at `at` while the title runs: the state the place
/// is left in.
///
/// # Safety
/// `at` is in code that stays mapped, where `code` was just read; `s` is the place's, `CLAIMED`.
unsafe fn patch_live(at: usize, code: &[u8], what: ConsoleOnly, s: &Site) -> u8 {
    let len = code.len();
    if !matches!(form(what), Some(0 | 2)) {
        return REGISTER_FORM;
    }
    if !(5..=16).contains(&len) {
        return NOT_PATCHED;
    }
    s.keep(code);
    if (at & 15) == 15 {
        // (the jump's first two bytes would cross: no `ud2` between)
        return NEXT_START;
    }
    let Some(entry) = place(at, |stub| thunk(what, stub, at + len)) else {
        return NOT_PATCHED;
    };
    let Some(jump) = super::jump(at, entry) else {
        return NOT_PATCHED;
    };
    let was: [u8; 5] = code[..5].try_into().unwrap_or_default();
    // From here a fault at the place runs the bytes kept.
    s.state.store(PATCHING, Release);
    ANY.store(true, Release);
    fence(SeqCst);
    if (at & 15) + 5 <= 16 {
        // SAFETY: by the caller.
        if unsafe { store16(at, &was, &jump) } {
            PATCHED
        } else {
            NOT_PATCHED
        }
    } else {
        // SAFETY: by the caller; the place is PATCHING with its bytes kept.
        if unsafe { store_across(at, &was, &jump) } {
            PATCHED
        } else {
            PATCHING
        }
    }
}

/// `jump` written over the start of the instruction at `at`, before any thread runs the code.
///
/// # Safety
/// `at` is in code that stays mapped, and nothing runs it yet.
unsafe fn store_quiet(at: usize, jump: &[u8; 5]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0u32;
    // SAFETY: by the caller; the page is made writable for the store and put back.
    unsafe {
        if VirtualProtect(at as *const _, 5, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(jump.as_ptr(), at as *mut u8, 5);
        VirtualProtect(at as *const _, 5, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, 5);
    }
    true
}

/// One line of the list: the place's offset in the image and its bytes.
fn list_line(rva: usize, bytes: &[u8]) -> String {
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("{rva:#x} {hex}")
}

/// A line of the list read back.
fn parse_line(line: &str) -> Option<(usize, Vec<u8>)> {
    let line = line.trim();
    if line.starts_with('#') {
        return None;
    }
    let (rva, hex) = line.split_once(' ')?;
    let rva = usize::from_str_radix(rva.trim_start_matches("0x"), 16).ok()?;
    let hex = hex.trim();
    if hex.len() % 2 != 0 || hex.len() > 32 {
        return None;
    }
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok())
        .collect::<Option<Vec<u8>>>()?;
    Some((rva, bytes))
}

/// Replaces the places of `list` in the image at `base` (`code`: its executable ranges, offset and
/// size) before the title runs: (replaced, listed, not as listed).
///
/// # Safety
/// The image stays mapped, and nothing runs its code yet.
unsafe fn patch_listed(base: usize, code: &[(usize, usize)], list: &str) -> (usize, usize, usize) {
    let (mut done, mut listed, mut other) = (0, 0, 0);
    for (rva, bytes) in list.lines().filter_map(parse_line) {
        listed += 1;
        let len = bytes.len();
        if !code
            .iter()
            .any(|&(from, size)| rva >= from && rva + len <= from + size)
        {
            other += 1;
            continue;
        }
        let at = base + rva;
        // SAFETY: inside an executable range of the image, which is mapped.
        let now = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        let decoded = decode::decode(&bytes)
            .filter(|&(what, n)| n == len && matches!(form(what), Some(0 | 2)));
        let Some((what, _)) = decoded else {
            other += 1;
            continue;
        };
        if now != bytes.as_slice() {
            other += 1;
            continue;
        }
        let Some(s) = site(at, true) else { continue };
        if s.state
            .compare_exchange(NEW, CLAIMED, AcqRel, Relaxed)
            .is_err()
        {
            continue;
        }
        s.form.store(form(what).unwrap_or(0) as u8, Relaxed);
        s.keep(&bytes);
        let jump =
            place(at, |stub| thunk(what, stub, at + len)).and_then(|entry| super::jump(at, entry));
        // SAFETY: by the caller.
        let state = match jump {
            Some(jump) if unsafe { store_quiet(at, &jump) } => {
                s.listed.store(true, Relaxed);
                ANY.store(true, Release);
                done += 1;
                PATCHED
            }
            _ => NOT_PATCHED,
        };
        s.state.store(state, Release);
    }
    (done, listed, other)
}

/// The list of places in the image (replaced, being replaced, or for the next start).
fn list_now() -> String {
    let (base, size) = (IMAGE.0.load(Relaxed), IMAGE.1.load(Relaxed));
    let mut places: Vec<(usize, Vec<u8>)> = SITES
        .iter()
        .filter(|s| matches!(s.state.load(Acquire), PATCHING | PATCHED | NEXT_START))
        .filter_map(|s| {
            let at = s.at.load(Relaxed);
            let (bytes, len) = s.kept();
            (at >= base && at < base + size && len > 0).then(|| (at - base, bytes[..len].to_vec()))
        })
        .collect();
    places.sort();
    let mut out = String::from(
        "# SSE4a places of this image replaced by thunks (VICTORY_SSE4A_PATCH): offset, bytes\n",
    );
    for (rva, bytes) in places {
        out.push_str(&list_line(rva, &bytes));
        out.push('\n');
    }
    out
}

fn save_list() {
    let Some(path) = LIST.get() else { return };
    let text = list_now();
    let new = path.with_extension("txt.new");
    if std::fs::write(&new, text).is_ok() && std::fs::rename(&new, path).is_err() {
        let _ = std::fs::remove_file(&new);
    }
}

/// EXTRQ / INSERTQ found in `code` (bytes as at `base`), by form: (counts, immediate forms at offset
/// 12 to 15 of their 16). A count of byte patterns, not of instructions a disassembly confirms.
fn scan(code: &[u8]) -> ([usize; 4], usize) {
    let mut found = [0usize; 4];
    let mut crossing = 0;
    let mut p = 1;
    while p + 1 < code.len() {
        if code[p] == 0x0f && matches!(code[p + 1], 0x78 | 0x79) {
            // the prefix (66 or F2) and a REX before the opcode: the longest that decodes
            let hit = (1..=2usize)
                .rev()
                .filter(|&back| back <= p)
                .find_map(|back| {
                    let start = p - back;
                    let end = (start + 16).min(code.len());
                    decode::decode(&code[start..end])
                        .and_then(|(what, len)| form(what).map(|f| (start, f, len)))
                });
            if let Some((start, f, len)) = hit {
                found[f] += 1;
                if matches!(f, 0 | 2) && (start & 15) + 5 > 16 {
                    crossing += 1;
                }
                p = start + len;
                continue;
            }
        }
        p += 1;
    }
    (found, crossing)
}

/// `+offset` in the title's image, or the address.
fn where_(at: usize) -> String {
    let (base, size) = (IMAGE.0.load(Relaxed), IMAGE.1.load(Relaxed));
    if at >= base && at < base + size {
        format!("+{:#x}", at - base)
    } else {
        format!("{at:#x}")
    }
}

fn state_name(state: u8) -> &'static str {
    match state {
        PATCHED => "replaced",
        PATCHING => "half replaced",
        REGISTER_FORM => "register form",
        NEXT_START => "next start",
        NOT_PATCHED => "not replaced",
        _ => "emulated",
    }
}

/// The stats line for the last `seconds`.
fn stats_line(seconds: f64) {
    let forms: Vec<u64> = RECENT.iter().map(|c| c.swap(0, Relaxed)).collect();
    let sum: u64 = forms.iter().sum();
    let mut places: Vec<(u64, usize, u8, u8, u64)> = Vec::new();
    let mut states = [0usize; 7];
    let mut listed = 0;
    for s in &SITES {
        let at = s.at.load(Relaxed);
        if at == 0 {
            continue;
        }
        let state = s.state.load(Relaxed);
        states[usize::from(state).min(6)] += 1;
        listed += usize::from(s.listed.load(Relaxed));
        places.push((
            s.recent.swap(0, Relaxed),
            at,
            s.form.load(Relaxed),
            state,
            s.total.load(Relaxed),
        ));
    }
    places.sort_unstable_by_key(|p| std::cmp::Reverse((p.0, p.4)));
    let by_form: Vec<String> = FORMS
        .iter()
        .zip(&forms)
        .map(|(name, n)| format!("{name} {:.0}", *n as f64 / seconds))
        .collect();
    let busiest: Vec<String> = places
        .iter()
        .take(16)
        .map(|&(recent, at, f, state, total)| {
            format!(
                "{} {} {:.0}/s ({total} in all, {})",
                where_(at),
                FORMS[usize::from(f) & 3],
                recent as f64 / seconds,
                state_name(state)
            )
        })
        .collect();
    tracing::info!(
        "SSE4A-STATS {seconds:.1} s: {:.0} emulated a second ({}); {} since the start; {} places known ({} replaced, {listed} of them at the start from the list; {} half replaced; {} for the next start; {} register forms; {} not replaced; {} emulated, not asked to replace); busiest: {}",
        sum as f64 / seconds,
        by_form.join(", "),
        ALL.load(Relaxed),
        places.len(),
        states[usize::from(PATCHED)],
        states[usize::from(PATCHING)],
        states[usize::from(NEXT_START)],
        states[usize::from(REGISTER_FORM)],
        states[usize::from(NOT_PATCHED)],
        states[usize::from(NEW)] + states[usize::from(CLAIMED)],
        if busiest.is_empty() {
            "none".to_string()
        } else {
            busiest.join("; ")
        }
    );
}

/// Once the title's image (`hash`: of its file) is mapped at `base` (`size` bytes, `code`: its
/// executable sections as offset and size) and bound, before any of its code runs: with
/// `VICTORY_SSE4A_PATCH=1` the places of the list in `cache()` are replaced, and with either switch
/// a thread writes the stats lines and the list. Nothing without the switches.
///
/// # Safety
/// The image stays mapped, and no thread runs its code yet.
pub unsafe fn setup(
    hash: &str,
    base: usize,
    size: usize,
    code: &[(u32, u32)],
    cache: impl FnOnce() -> Option<PathBuf>,
) {
    let (stats, patch) = (stats_on(), patch_on());
    if !stats && !patch {
        return;
    }
    IMAGE.0.store(base, Relaxed);
    IMAGE.1.store(size, Relaxed);
    let code: Vec<(usize, usize)> = code
        .iter()
        .map(|&(rva, len)| (rva as usize, len as usize))
        .filter(|&(rva, len)| rva + len <= size)
        .collect();
    if stats {
        // (before any place is replaced)
        let mut found = [0usize; 4];
        let mut crossing = 0;
        for &(rva, len) in &code {
            // SAFETY: an executable section of the mapped image, which stays mapped.
            let bytes = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) };
            let (f, c) = scan(bytes);
            found.iter_mut().zip(f).for_each(|(a, b)| *a += b);
            crossing += c;
        }
        let forms: Vec<String> = FORMS
            .iter()
            .zip(found)
            .map(|(name, n)| format!("{name} {n}"))
            .collect();
        tracing::info!(
            "SSE4A-STATS the image's code holds {} EXTRQ / INSERTQ byte patterns ({}); {crossing} immediate ones at offset 12-15 of their 16 bytes",
            found.iter().sum::<usize>(),
            forms.join(", ")
        );
    }
    if patch && let Some(dir) = cache() {
        let path = dir.join(format!("{}.txt", &hash[..hash.len().min(16)]));
        let list = std::fs::read_to_string(&path).unwrap_or_default();
        // SAFETY: by the caller.
        let (done, listed, other) = unsafe { patch_listed(base, &code, &list) };
        tracing::info!(
            list = %path.display(),
            "SSE4a places replaced by thunks at the start (VICTORY_SSE4A_PATCH): {done} of {listed} listed ({other} not as listed); the rest as they fault"
        );
        let _ = LIST.set(path);
    }
    let _ = std::thread::Builder::new()
        .name("victory-sse4a".into())
        .spawn(move || {
            let every = std::time::Duration::from_secs(stats_seconds());
            let mut last = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if patch && CHANGED.swap(false, Relaxed) {
                    save_list();
                }
                if stats && last.elapsed() >= every {
                    let seconds = last.elapsed().as_secs_f64();
                    last = std::time::Instant::now();
                    stats_line(seconds);
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };

    /// `extrq xmm(d), len, idx`.
    fn extrq_bytes(d: u8, len: u8, idx: u8) -> Vec<u8> {
        let mut b = vec![0x66];
        if d >= 8 {
            b.push(0x41);
        }
        b.extend([0x0f, 0x78, 0xc0 | (d & 7), len, idx]);
        b
    }

    /// `insertq xmm(d), xmm(s), len, idx`.
    fn insertq_bytes(d: u8, s: u8, len: u8, idx: u8) -> Vec<u8> {
        let mut b = vec![0xf2];
        let rex = 0x40 | (d >> 3) << 2 | (s >> 3);
        if rex != 0x40 {
            b.push(rex);
        }
        b.extend([0x0f, 0x78, 0xc0 | (d & 7) << 3 | (s & 7), len, idx]);
        b
    }

    /// What the harness reads and writes: the 16 XMM registers, the flags set before the place and
    /// found after it, the stack pointer before and after.
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Regs {
        xmm: [[u64; 2]; 16],
        flags_in: u64,
        flags_out: u64,
        rsp_before: u64,
        rsp_after: u64,
    }

    /// A function of `*mut Regs` that loads every XMM register and the flags, runs `site`, and
    /// stores them back: its bytes and where `site` starts in them.
    fn harness(site: &[u8]) -> (Vec<u8>, usize) {
        let mut c = vec![0x53, 0x48, 0x81, 0xec, 0xa0, 0, 0, 0]; // push rbx ; sub rsp, 0xa0
        let mem = |c: &mut Vec<u8>, op: u8, r: u8, modrm: u8, sib: Option<u8>, disp: u32| {
            c.push(0xf3);
            if r >= 8 {
                c.push(0x44);
            }
            c.extend([0x0f, op, modrm | (r & 7) << 3]);
            c.extend(sib);
            c.extend(disp.to_le_bytes());
        };
        for k in 0..10u8 {
            mem(&mut c, 0x7f, 6 + k, 0x84, Some(0x24), 16 * u32::from(k)); // movdqu [rsp+16k], xmm(6+k)
        }
        c.extend([0x48, 0x89, 0xcb]); // mov rbx, rcx
        for i in 0..16u8 {
            mem(&mut c, 0x6f, i, 0x83, None, 16 * u32::from(i)); // movdqu xmm(i), [rbx+16i]
        }
        c.extend([0x48, 0x8b, 0x83, 0, 1, 0, 0, 0x50, 0x9d]); // mov rax, [rbx+256] ; push rax ; popfq
        c.extend([0x48, 0x89, 0xa3, 0x10, 1, 0, 0]); // mov [rbx+272], rsp
        let at = c.len();
        c.extend(site);
        c.extend([0x48, 0x89, 0xa3, 0x18, 1, 0, 0]); // mov [rbx+280], rsp
        c.extend([0x9c, 0x58, 0x48, 0x89, 0x83, 0x08, 1, 0, 0]); // pushfq ; pop rax ; mov [rbx+264], rax
        for i in 0..16u8 {
            mem(&mut c, 0x7f, i, 0x83, None, 16 * u32::from(i)); // movdqu [rbx+16i], xmm(i)
        }
        for k in 0..10u8 {
            mem(&mut c, 0x6f, 6 + k, 0x84, Some(0x24), 16 * u32::from(k));
        }
        c.extend([0x48, 0x81, 0xc4, 0xa0, 0, 0, 0, 0x5b, 0xc3]); // add rsp, 0xa0 ; pop rbx ; ret
        (c, at)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn page(len: usize) -> usize {
        // SAFETY: fresh memory of our own.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        p
    }

    /// What the exception handler's emulation makes of `regs` for the instruction `insn` (put at
    /// `at`, readable memory of ours).
    fn emulated(insn: &[u8], at: usize, regs: &Regs) -> Regs {
        // SAFETY: memory of ours, 64 bytes at `at`.
        unsafe { std::ptr::copy_nonoverlapping(insn.as_ptr(), at as *mut u8, insn.len()) };
        // SAFETY: plain data.
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = at as u64;
        // SAFETY: the union's floating-point save area, plain data.
        let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
        for (r, v) in x.iter_mut().zip(regs.xmm) {
            r.Low = v[0];
            r.High = v[1] as i64;
        }
        // SAFETY: a context of ours whose instruction is readable.
        assert_eq!(
            unsafe { super::super::emulate(&mut ctx) },
            super::super::CONTINUE_EXECUTION,
            "{insn:02x?}"
        );
        assert_eq!(ctx.Rip, (at + insn.len()) as u64);
        let mut out = *regs;
        // SAFETY: as above.
        let x = unsafe { &ctx.Anonymous.FltSave.XmmRegisters };
        for (v, r) in out.xmm.iter_mut().zip(x) {
            *v = [r.Low, r.High as u64];
        }
        out
    }

    /// Runs the harness with `regs`, the place at `site` in it: what comes out.
    fn run(code_at: usize, regs: &Regs) -> Regs {
        let mut r = *regs;
        // SAFETY: the harness was written at `code_at` and keeps to its calling convention.
        let f: unsafe extern "system" fn(*mut Regs) = unsafe { std::mem::transmute(code_at) };
        unsafe { f(&mut r) };
        r
    }

    fn random_regs(rng: &mut Rng) -> Regs {
        Regs {
            xmm: std::array::from_fn(|_| [rng.next(), rng.next()]),
            flags_in: rng.next() & 0x8d5 | 0x202,
            flags_out: 0,
            rsp_before: 0,
            rsp_after: 0,
        }
    }

    /// Every length and index of both immediate forms, and random registers: a thunk does what the
    /// emulation does to every XMM register, changes no flag and leaves the stack pointer.
    #[test]
    fn thunks_do_what_the_emulation_does() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let code = page(0x10000);
        let insn_at = page(0x1000);
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for len in 0..64u8 {
            for idx in 0..64u8 {
                let (d, s) = ((rng.next() % 16) as u8, (rng.next() % 16) as u8);
                cases.push(extrq_bytes(d, len, idx));
                cases.push(insertq_bytes(d, s, len, idx));
            }
        }
        // the upper bits of the immediates (not part of the field), the same register twice
        for _ in 0..500 {
            let (d, s, len, idx) = (
                (rng.next() % 16) as u8,
                (rng.next() % 16) as u8,
                rng.next() as u8,
                rng.next() as u8,
            );
            cases.push(extrq_bytes(d, len, idx));
            cases.push(insertq_bytes(d, s, len, idx));
            cases.push(insertq_bytes(d, d, len, idx));
        }
        for insn in &cases {
            let (what, len) = decode::decode(insn).unwrap();
            assert_eq!(len, insn.len());
            let (mut body, at) = harness(insn);
            let site = code + at;
            let entry = place(site, |stub| thunk(what, stub, site + len)).unwrap();
            body[at..at + 5].copy_from_slice(&super::super::jump(site, entry).unwrap());
            // SAFETY: memory of ours; the harness is not running.
            unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), code as *mut u8, body.len()) };
            for _ in 0..3 {
                let regs = random_regs(&mut rng);
                let want = emulated(insn, insn_at, &regs);
                let got = run(code, &regs);
                assert_eq!(got.xmm, want.xmm, "{insn:02x?} {what:?}");
                assert_eq!(
                    got.flags_out & 0x8d5,
                    regs.flags_in & 0x8d5,
                    "flags {insn:02x?}"
                );
                assert_eq!(got.rsp_before, got.rsp_after, "stack pointer {insn:02x?}");
            }
        }
    }

    /// A place replaced while it runs, at every offset of its 16 bytes: 0 to 11 in one store, 12 to
    /// 14 in three, 15 left for the next start. A fault there afterwards (a thread that read the old
    /// bytes) runs the bytes kept; the jump runs the thunk.
    #[test]
    fn places_are_replaced_at_every_offset() {
        let mut rng = Rng(0x0bad_cafe_f00d_0001);
        let insn_at = page(0x1000);
        for (n, insn) in [
            insertq_bytes(9, 3, 16, 8),
            extrq_bytes(12, 8, 40),
            insertq_bytes(0, 0, 0, 0),
        ]
        .iter()
        .enumerate()
        {
            for offset in 0..16usize {
                let (what, len) = decode::decode(insn).unwrap();
                let (body, at) = harness(insn);
                let code = page(0x10000);
                // the place at `offset` of its 16; for the second, in the last 16 of a page (the
                // jump's tail at 12 to 14 then lies in the next page)
                let start = if n == 1 { 0xff0 } else { 0x400 } + offset - at;
                let base = code + start;
                // SAFETY: memory of ours.
                unsafe {
                    std::ptr::copy_nonoverlapping(body.as_ptr(), base as *mut u8, body.len())
                };
                let site_at = base + at;
                assert_eq!(site_at & 15, offset);
                let s = site(site_at, true).unwrap();
                s.state.store(CLAIMED, Relaxed);
                // SAFETY: our code, which nothing runs now.
                let state = unsafe { patch_live(site_at, insn, what, s) };
                s.state.store(state, Release);
                // SAFETY: as above.
                let now = unsafe { std::slice::from_raw_parts(site_at as *const u8, len) };
                if offset == 15 {
                    assert_eq!(state, NEXT_START);
                    assert_eq!(now, insn.as_slice(), "left as it was");
                    continue;
                }
                assert_eq!(state, PATCHED, "offset {offset}");
                assert_eq!(now[0], 0xe9);
                assert_eq!(now[5..], insn[5..], "only the jump's bytes change");
                let regs = random_regs(&mut rng);
                let want = emulated(insn, insn_at, &regs);
                assert_eq!(run(base, &regs).xmm, want.xmm, "offset {offset}");
                // A thread that faulted on the old bytes meanwhile: the bytes kept run.
                let mut out = [0u8; 16];
                assert_eq!(kept(site_at, &mut out), Some(len));
                assert_eq!(&out[..len], insn.as_slice());
                let got = emulated_here(site_at, &regs);
                assert_eq!(got.xmm, want.xmm);
            }
        }
    }

    /// The emulation at a replaced place `at` (its memory is ours now), as a fault there runs it.
    fn emulated_here(at: usize, regs: &Regs) -> Regs {
        // SAFETY: plain data.
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = at as u64;
        // SAFETY: the union's floating-point save area, plain data.
        let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
        for (r, v) in x.iter_mut().zip(regs.xmm) {
            r.Low = v[0];
            r.High = v[1] as i64;
        }
        // SAFETY: a context of ours whose instruction is readable.
        assert_eq!(
            unsafe { super::super::emulate(&mut ctx) },
            super::super::CONTINUE_EXECUTION
        );
        let mut out = *regs;
        // SAFETY: as above.
        let x = unsafe { &ctx.Anonymous.FltSave.XmmRegisters };
        for (v, r) in out.xmm.iter_mut().zip(x) {
            *v = [r.Low, r.High as u64];
        }
        out
    }

    /// The list: written and read back; at the start, a place as listed is replaced, one whose
    /// bytes differ (another build) or outside the code is not.
    #[test]
    fn listed_places_are_replaced_at_the_start() {
        let insn = insertq_bytes(1, 2, 8, 24);
        let other = extrq_bytes(3, 4, 4);
        let line = list_line(0x123, &insn);
        assert_eq!(line, "0x123 f20f78ca0818");
        assert_eq!(parse_line(&line), Some((0x123, insn.clone())));
        assert_eq!(parse_line("# a comment"), None);
        assert_eq!(parse_line("0x10 f20"), None);
        let (body, at) = harness(&insn);
        let base = page(0x10000);
        // SAFETY: memory of ours.
        unsafe {
            std::ptr::copy_nonoverlapping(body.as_ptr(), (base + 0x800) as *mut u8, body.len());
            std::ptr::copy_nonoverlapping(other.as_ptr(), (base + 0xc00) as *mut u8, other.len());
        }
        let rva = 0x800 + at;
        let list = format!(
            "# places\n{}\n{}\n{}\n{}\n",
            list_line(rva, &insn),
            list_line(0xc00, &insn),          // other bytes there
            list_line(0x9000, &other),        // outside the code
            list_line(0xc00 + 1, &[0x90; 6])  // not SSE4a
        );
        // SAFETY: our code, which nothing runs.
        let (done, listed, not) = unsafe { patch_listed(base, &[(0, 0x2000)], &list) };
        assert_eq!((done, listed, not), (1, 4, 3));
        // SAFETY: as above.
        assert_eq!(unsafe { *((base + rva) as *const u8) }, 0xe9);
        let mut rng = Rng(77);
        let regs = random_regs(&mut rng);
        let insn_at = page(0x1000);
        assert_eq!(
            run(base + 0x800, &regs).xmm,
            emulated(&insn, insn_at, &regs).xmm
        );
        // SAFETY: as above.
        assert_eq!(
            unsafe { std::slice::from_raw_parts((base + 0xc00) as *const u8, other.len()) },
            other.as_slice()
        );
    }

    /// With the title's executable named by `VICTORY_SSE4A_TEST_IMAGE` (not part of the
    /// repository): its code's EXTRQ / INSERTQ counted, and each one's thunk run against the
    /// emulation. Without it, nothing is checked.
    #[test]
    fn the_title_image_thunks_do_what_the_emulation_does() {
        let Some(path) = std::env::var_os("VICTORY_SSE4A_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let info = victory_pe::ImageInfo::parse(&bytes).unwrap();
        let mut rng = Rng(0x5eed);
        let insn_at = page(0x1000);
        let code = page(0x10000);
        let mut all = [0usize; 4];
        for s in info
            .sections
            .iter()
            .filter(|s| s.characteristics & 0x2000_0000 != 0)
        {
            let text = &bytes[s.file_offset as usize..][..s.file_size.min(s.virtual_size) as usize];
            let (found, _) = scan(text);
            all.iter_mut().zip(found).for_each(|(a, b)| *a += b);
            for p in 0..text.len().saturating_sub(16) {
                if !matches!(text[p], 0x66 | 0xf2) {
                    continue;
                }
                let Some((what, len)) = decode::decode(&text[p..p + 16])
                    .filter(|&(what, _)| matches!(form(what), Some(0 | 2)))
                else {
                    continue;
                };
                let insn = &text[p..p + len];
                let (mut body, at) = harness(insn);
                let site = code + at;
                let entry = place(site, |stub| thunk(what, stub, site + len)).unwrap();
                body[at..at + 5].copy_from_slice(&super::super::jump(site, entry).unwrap());
                // SAFETY: memory of ours; the harness is not running.
                unsafe {
                    std::ptr::copy_nonoverlapping(body.as_ptr(), code as *mut u8, body.len())
                };
                for _ in 0..16 {
                    let regs = random_regs(&mut rng);
                    assert_eq!(
                        run(code, &regs).xmm,
                        emulated(insn, insn_at, &regs).xmm,
                        "{:#x} {insn:02x?}",
                        s.rva as usize + p
                    );
                }
            }
        }
        eprintln!("EXTRQ / INSERTQ in the image: {all:?}");
        assert!(all.iter().sum::<usize>() > 0);
    }

    #[test]
    fn the_scan_counts_each_form() {
        let mut code = vec![0x90u8; 64];
        code.extend(extrq_bytes(1, 8, 8));
        code.extend(insertq_bytes(9, 10, 8, 8));
        code.extend([0x66, 0x0f, 0x79, 0xca]); // extrq xmm1, xmm2
        code.extend([0xf2, 0x45, 0x0f, 0x79, 0xc1]); // insertq xmm8, xmm9
        code.extend([0x0f, 0x78, 0xc1, 0, 0]); // vmread: no prefix
        code.extend([0xf3, 0x0f, 0x78, 0xc1, 0, 0]); // #UD
        // an immediate one at offset 13 of its 16
        while code.len() % 16 != 13 {
            code.push(0x90);
        }
        code.extend(extrq_bytes(2, 1, 1));
        assert_eq!(scan(&code), ([2, 1, 1, 1], 1));
    }
}
