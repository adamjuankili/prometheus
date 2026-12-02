//! Title memory by the class the title asked for it as (EXP-0005, step 1):
//! the console protection (which says how each processor reaches the
//! memory: bit 0x400 write-combined, 0x200 uncached, the bits from 0x800 on
//! the GPU's), the page size and the XMem flags of each reservation
//! `xmem`'s `XMemVirtualAlloc` makes. Nothing here changes where memory is:
//! the census says, per class, what is reserved and committed, what host
//! copies of it the layer holds (windows, title buffers, card sides, memory
//! in place) and how many host textures were made from it, so that a
//! placement by class can be decided on numbers (`VICTORY_MEM_LINE`: with
//! every sixth memory line).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

/// What the title asked a reservation to be.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Class {
    protect: u32,
    page: usize,
    flags: u64,
    placeholder: bool,
}

struct Region {
    end: usize,
    class: usize,
}

#[derive(Default)]
struct Classes {
    classes: Vec<Class>,
    /// Per class: reservations made and their bytes, since the start.
    made: Vec<(u64, u64)>,
    regions: BTreeMap<usize, Region>,
}

static CLASSES: RwLock<Classes> = RwLock::new(Classes { classes: Vec::new(), made: Vec::new(), regions: BTreeMap::new() });

/// Per class (by index, up to [`MOST`]): host textures made from its memory
/// since the start, and their bytes.
const MOST: usize = 64;
static TEXTURES: [[AtomicU64; 2]; MOST + 1] = [const { [const { AtomicU64::new(0) }; 2] }; MOST + 1];

/// `xmem` reserved `[at, at + size)` as the title asked: console `protect`,
/// pages of `page` bytes, XMem `flags`; `placeholder` if it takes physical
/// pages later (views of sections).
pub fn title_memory_class(at: usize, size: usize, protect: u32, page: usize, flags: u64, placeholder: bool) {
    if at == 0 || size == 0 {
        return;
    }
    let class = Class { protect, page, flags, placeholder };
    let mut c = CLASSES.write().unwrap_or_else(|e| e.into_inner());
    let index = match c.classes.iter().position(|&k| k == class) {
        Some(i) => i,
        None if c.classes.len() < MOST => {
            c.classes.push(class);
            c.made.push((0, 0));
            c.classes.len() - 1
        }
        // (More classes than a title has: counted with the last.)
        None => MOST - 1,
    };
    if let Some(made) = c.made.get_mut(index) {
        made.0 += 1;
        made.1 += size as u64;
    }
    // A reservation at the place of one the title let go of replaces it.
    let end = at.saturating_add(size);
    let stale: Vec<usize> = c.regions.range(..end).rev().take_while(|(_, r)| r.end > at).map(|(&s, _)| s).collect();
    for s in stale {
        c.regions.remove(&s);
    }
    c.regions.insert(at, Region { end, class: index });
}

/// The class of title address `address`: its index, or the number of
/// classes known if it lies in no reservation `xmem` noted.
fn class_in(c: &Classes, address: usize) -> usize {
    match c.regions.range(..=address).next_back() {
        Some((_, r)) if r.end > address => r.class,
        _ => c.classes.len(),
    }
}

/// Whether `[at, at + len)` lies in one reservation the title asked for as
/// memory its CPU cannot reach: a console protection of no access with GPU
/// bits (EXP-0125, `crate::native`).
pub(crate) fn gpu_only(at: usize, len: usize) -> bool {
    let c = CLASSES.read().unwrap_or_else(|e| e.into_inner());
    match c.regions.range(..=at).next_back() {
        Some((_, r)) if r.end >= at.saturating_add(len) => c
            .classes
            .get(r.class)
            .is_some_and(|k| k.protect & 0xff == 0x01 && k.protect & !0x7ff != 0),
        _ => false,
    }
}

/// The reservation `[start, end)` that holds `at`, if the title asked for it
/// as GPU-only memory ([`gpu_only`]).
pub(crate) fn gpu_only_region(at: usize) -> Option<(usize, usize)> {
    let c = CLASSES.read().unwrap_or_else(|e| e.into_inner());
    let (&start, r) = c.regions.range(..=at).next_back()?;
    (r.end > at && c.classes.get(r.class).is_some_and(|k| k.protect & 0xff == 0x01 && k.protect & !0x7ff != 0))
        .then_some((start, r.end))
}

/// A host texture of `bytes` was made from title memory at `address`.
pub(crate) fn texture_made(address: u64, bytes: u64) {
    let index = {
        let c = CLASSES.read().unwrap_or_else(|e| e.into_inner());
        class_in(&c, address as usize).min(MOST)
    };
    TEXTURES[index][0].fetch_add(1, Ordering::Relaxed);
    TEXTURES[index][1].fetch_add(bytes, Ordering::Relaxed);
}

/// What the bits of a console protection say, in words.
fn described(protect: u32) -> String {
    let mut words = Vec::new();
    if protect & 0x400 != 0 {
        words.push("write-combined".to_string());
    }
    if protect & 0x200 != 0 {
        words.push("uncached".to_string());
    }
    let gpu = protect & !0x7ff;
    if gpu != 0 {
        words.push(format!("GPU bits {gpu:#x}"));
    } else {
        words.push("CPU only".to_string());
    }
    if protect & 0xff == 0x01 {
        words.push("no CPU access".to_string());
    }
    words.join(", ")
}

fn page_name(page: usize) -> String {
    match page {
        p if p >= 1 << 20 => format!("{} MiB pages", p >> 20),
        p => format!("{} KiB pages", p >> 10),
    }
}

/// Bytes committed now in `[at, end)` (at most `calls` queries; with
/// `true` if it stopped short).
fn committed_in(at: usize, end: usize, calls: usize) -> (u64, bool) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let (mut bytes, mut here) = (0u64, at);
    for _ in 0..calls {
        if here >= end {
            return (bytes, false);
        }
        // SAFETY: plain data the call fills in.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const std::ffi::c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return (bytes, false);
        }
        let run_end = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if info.State == MEM_COMMIT {
            bytes += (run_end - here) as u64;
        }
        if run_end <= here {
            return (bytes, false);
        }
        here = run_end;
    }
    (bytes, here < end)
}

/// The census, one warn line (`crate::memline`).
pub(crate) fn log_census() {
    // (The regions copied out: the walk asks the system, without the lock.)
    let (classes, made, regions): (Vec<Class>, Vec<(u64, u64)>, Vec<(usize, usize, usize)>) = {
        let c = CLASSES.read().unwrap_or_else(|e| e.into_inner());
        (c.classes.clone(), c.made.clone(), c.regions.iter().map(|(&s, r)| (s, r.end, r.class)).collect())
    };
    if classes.is_empty() {
        return;
    }
    let n = classes.len();
    let mut alive = vec![(0u64, 0u64, 0u64, false); n];
    for &(start, end, class) in &regions {
        let a = &mut alive[class.min(n - 1)];
        a.0 += 1;
        a.1 += (end - start) as u64;
        let (bytes, short) = committed_in(start, end, 4096);
        a.2 += bytes;
        a.3 |= short;
    }
    // (By the copy of the regions: no lock of ours held while the copies'
    // tables are read.)
    let class_of = |address: u64| {
        let address = address as usize;
        let at = regions.partition_point(|r| r.0 <= address);
        match at.checked_sub(1).map(|i| regions[i]) {
            Some((_, end, class)) if end > address => class,
            _ => n,
        }
    };
    let copies = crate::shadow::copies_by(class_of, n + 1);
    // The title's shader-visible descriptor heaps, by class: memory the layer
    // reads with the CPU (a class in card memory the CPU maps would read slowly).
    let mut heaps = vec![(0u64, 0u64); n + 1];
    for (start, end) in crate::descriptor::shader_heap_ranges() {
        let h = &mut heaps[class_of(start)];
        h.0 += 1;
        h.1 += end.saturating_sub(start);
    }
    let mb = |b: u64| b >> 20;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(alive[i].1));
    let mut parts: Vec<String> = order
        .into_iter()
        .filter(|&i| alive[i].1 >= 1 << 20 || copies[i].iter().any(|&b| b > 0))
        .map(|i| {
            let k = classes[i];
            let (regions, reserved, committed, short) = alive[i];
            let t = [TEXTURES[i.min(MOST)][0].load(Ordering::Relaxed), TEXTURES[i.min(MOST)][1].load(Ordering::Relaxed)];
            format!(
                "[protect {:#x} ({}), {}, flags {:#x}{}: {} regions alive of {} made ({} MB), reserved {} MB, committed {}{} MB; \
                 host copies: windows {} MB, buffers {} MB, card sides {} MB, in place {} MB; textures made {} ({} MB); \
                 descriptor heaps {} ({} KiB)]",
                k.protect,
                described(k.protect),
                page_name(k.page),
                k.flags,
                if k.placeholder { ", physical pages later" } else { "" },
                regions,
                made[i].0,
                mb(made[i].1),
                mb(reserved),
                if short { ">=" } else { "" },
                mb(committed),
                mb(copies[i][0]),
                mb(copies[i][1]),
                mb(copies[i][2]),
                mb(copies[i][3]),
                t[0],
                mb(t[1]),
                heaps[i].0,
                heaps[i].1 >> 10,
            )
        })
        .collect();
    let other = copies[n];
    let t = [TEXTURES[n.min(MOST)][0].load(Ordering::Relaxed), TEXTURES[n.min(MOST)][1].load(Ordering::Relaxed)];
    parts.push(format!(
        "[in no reservation of xmem's: host copies: windows {} MB, buffers {} MB, card sides {} MB, in place {} MB; textures made {} ({} MB); \
         descriptor heaps {} ({} KiB)]",
        mb(other[0]),
        mb(other[1]),
        mb(other[2]),
        mb(other[3]),
        t[0],
        mb(t[1]),
        heaps[n].0,
        heaps[n].1 >> 10,
    ));
    tracing::warn!("memory census of title memory by class (VICTORY_MEM_LINE): {}", parts.join(" "));
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protections_are_said_in_words() {
        assert_eq!(described(0x2404), "write-combined, GPU bits 0x2000");
        assert_eq!(described(0x4), "CPU only");
        assert_eq!(described(0x801), "GPU bits 0x800, no CPU access");
        assert_eq!(described(0x22004), "GPU bits 0x22000");
        assert_eq!(page_name(2 << 20), "2 MiB pages");
        assert_eq!(page_name(64 << 10), "64 KiB pages");
    }

    #[test]
    fn addresses_find_their_reservation_and_a_new_one_replaces_the_old() {
        let mut c = Classes::default();
        c.classes.push(Class { protect: 4, page: 4096, flags: 0, placeholder: false });
        c.classes.push(Class { protect: 0x2404, page: 2 << 20, flags: 0x283, placeholder: false });
        c.regions.insert(0x1000_0000, Region { end: 0x2000_0000, class: 0 });
        c.regions.insert(0x3000_0000, Region { end: 0x4000_0000, class: 1 });
        assert_eq!(class_in(&c, 0x1000_0000), 0);
        assert_eq!(class_in(&c, 0x1fff_ffff), 0);
        assert_eq!(class_in(&c, 0x2000_0000), 2);
        assert_eq!(class_in(&c, 0x3800_0000), 1);
        assert_eq!(class_in(&c, 0x10), 2);
    }

    #[test]
    fn committed_bytes_are_counted_from_the_system() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const K64: usize = 64 << 10;
        // SAFETY: a reservation of our own, two of its pages committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 8 * K64, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            VirtualAlloc((at + K64) as *const _, K64, MEM_COMMIT, PAGE_READWRITE);
            VirtualAlloc((at + 4 * K64) as *const _, K64, MEM_COMMIT, PAGE_READWRITE);
            assert_eq!(committed_in(at, at + 8 * K64, 64), (2 * K64 as u64, false));
            assert_eq!(committed_in(at, at + 8 * K64, 1).1, true);
            VirtualFree(at as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn gpu_only_is_memory_the_title_s_cpu_cannot_reach() {
        // Reservations at addresses no other test uses.
        title_memory_class(0x7100_0000_0000, 1 << 30, 0x801, 64 << 10, 3, true);
        title_memory_class(0x7200_0000_0000, 1 << 30, 0x2404, 64 << 10, 0x23, false);
        assert!(gpu_only(0x7100_0000_0000, 4 << 20));
        assert!(gpu_only(0x7100_0000_0000 + (1 << 30) - (64 << 10), 64 << 10));
        // Past the end of the reservation, or in a CPU-visible one.
        assert!(!gpu_only(0x7100_0000_0000 + (1 << 30) - (64 << 10), 128 << 10));
        assert!(!gpu_only(0x7200_0000_0000, 64 << 10));
        assert!(!gpu_only(0x7300_0000_0000, 64 << 10));
    }
}
