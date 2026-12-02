//! A memory line for builds without the `diagnostics` feature, every few
//! seconds (`VICTORY_MEM_LINE=<seconds>`, 5 at least; off unless set). At
//! warn level, so that a bench run's log (`VICTORY_LOG=warn`) has it.
//!
//! What it says: the process's commit and working set; the host copies of
//! title memory; of the windows outside buffers what they hold against what
//! was asked for and copied, and how much of it lies in more than one window
//! (`overlap`); the shared backing (`VICTORY_SHARED_WINDOWS`, `crate::backing`):
//! what its windows span and what it commits for them; the snapshots
//! (`VICTORY_SPARSE_SNAPSHOTS`, `crate::snap`): their room and their commit;
//! and what only the keeping of freed memory keeps (`VICTORY_KEEP_FREED`,
//! `VICTORY_KEEP_FREED_S`, `VICTORY_SPARE_KEPT_MB`): windows and staging
//! idle past the time they get without it, and the spare scratch chunks.

use std::sync::atomic::{AtomicU64, Ordering};

/// Milliseconds between lines: 0 for none.
fn every_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| every_of(std::env::var("VICTORY_MEM_LINE").ok().and_then(|v| v.trim().parse().ok())))
}

fn every_of(seconds: Option<u64>) -> u64 {
    match seconds {
        None | Some(0) => 0,
        Some(s) => s.max(5) * 1000,
    }
}

/// Called once a second (`crate::host`'s sweep).
pub(crate) fn tick() {
    let every = every_ms();
    if every == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + every || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    log();
    // EXP-0125: copies of GPU-only memory without a CPU side, if on; the
    // refresh copies by kind since the line before.
    crate::nativewin::line();
    crate::shadow::refresh_line(now.saturating_sub(last) as f64 / 1e3);
    crate::tiles::status();
    // The census of title memory by class (EXP-0005) with the first line and
    // every sixth: it walks the title's reservations.
    static LINES: AtomicU64 = AtomicU64::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) % 6 == 0 {
        crate::classes::log_census();
    }
}

/// The process's working set and commit (private bytes), in bytes.
fn process() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the call fills in.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

fn log() {
    let (working, private) = process();
    let free = crate::host::available_physical_ram().unwrap_or(0);
    // [copies, bytes, windows, bytes, pooled snapshots, their room]
    let copies = crate::shadow::memory();
    // [let go, bytes, asked between lowest and highest]
    let went = crate::shadow::windows();
    // [ever copied, ..., grid]
    let used = crate::shadow::window_use();
    let cover = crate::shadow::window_cover();
    let shared = crate::backing::stats();
    let (room, committed) = crate::snap::totals();
    let kept = crate::shadow::kept_idle();
    let staging_kept = crate::texture::kept_idle();
    let staging = crate::texture::memory();
    let (spares, spare_bytes) = crate::host::spare_chunks();
    let card = crate::host::host().and_then(|h| h.video_memory()).unwrap_or_default();
    let keep_s = crate::host::ram_idle_ms(crate::host::available_physical_ram()) / 1000;
    let (direct, direct_bytes) = crate::shadow::direct_copies();
    tracing::warn!(
        "memory line: private {} MB, working set {} MB, PC free {} MB; card {} of {} MB, PC memory shared with it {} MB; \
         host copies {} {} MB (card copies without a CPU side {} {} MB); windows {} hold {} MB (grid {} KiB), asked {} MB, ever copied {} MB, over {} MB of title memory, \
         overlap {} MB, let go {} {} MB; shared backing: {} windows span {} MB, committed {} MB (saved {} MB), own buffers {}, \
         refused {}, waiting decommit {} MB, written by shaders {}, held when gone {}; snapshots: room {} MB, committed {} MB, \
         pooled {} room {} MB; kept freed (keep {} s): windows {} {} MB ({} MB on the backing), staging {} {} MB, spare scratch {} {} MB; \
         staging alive {} {} MB",
        mb(private),
        mb(working),
        mb(free),
        mb(card[1]),
        mb(card[0]),
        mb(card[3]),
        copies[0],
        mb(copies[1]),
        direct,
        mb(direct_bytes),
        copies[2],
        mb(copies[3]),
        used[7] >> 10,
        mb(went[2]),
        mb(used[0]),
        mb(cover),
        mb(copies[3].saturating_sub(cover)),
        went[0],
        mb(went[1]),
        shared[0],
        mb(shared[1]),
        mb(shared[2]),
        mb(shared[1].saturating_sub(shared[2])),
        shared[3],
        shared[4],
        mb(shared[5]),
        shared[6],
        shared[7],
        mb(room),
        mb(committed),
        copies[4],
        mb(copies[5]),
        keep_s,
        kept[0],
        mb(kept[1]),
        mb(kept[2]),
        staging_kept[0],
        mb(staging_kept[1]),
        spares,
        mb(spare_bytes),
        staging[0],
        mb(staging[1]),
    );
    // What goes back into title memory (EXP-0007): since the last line, and
    // since the start. (Builds with diagnostics take some of these counters
    // each frame for their frame line: there the numbers are not whole.)
    let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let now_counts = [
        load(&crate::shadow::PUT[0]),
        load(&crate::shadow::PUT[2]),
        load(&crate::shadow::CARD_STATS[3]),
        load(&crate::shadow::CARD_STATS[4]),
        load(&crate::shadow::WC_LEFT),
        load(&crate::texback::LANDED[0]),
        load(&crate::texback::LANDED[1]),
        load(&crate::host::READ_BACKS[0]),
        load(&crate::host::READ_BACKS[1]),
    ];
    static LAST: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    let since: Vec<u64> = now_counts.iter().zip(&LAST).map(|(&n, l)| n.saturating_sub(l.swap(n, Ordering::Relaxed))).collect();
    let now_ms = crate::host::now_ms();
    let seconds = (now_ms.saturating_sub(LAST[9].swap(now_ms, Ordering::Relaxed)) as f64 / 1000.0).max(0.001);
    let lazy = crate::lazyback::stats();
    tracing::warn!(
        "memory line, copies back in the last {:.0} s (since the start): shader writes put into title memory {} pieces {} MB ({} pieces \
         {} MB); pieces of card copies fetched {} {} MB ({} {} MB); shader writes left on the card (write-combined) {} MB ({} MB); \
         textures copied back {} {} MB ({} {} MB); small read-backs {} {} KB ({} {} KB); lazy (VICTORY_LAZY_BACK) since the start: \
         {} made ({} MB, {} of them card pieces), in on the title's touch {}, on ours {}, dropped for a newer {} ({} MB), forgotten {}, \
         refused {}, card pieces landed at once as the title touched them before {}, as the bytes kept were at their most {}, put in \
         without a lock {}; the card's now {} ({} MB), {} MB of fetched bytes kept",
        seconds,
        since[0],
        mb(since[1]),
        now_counts[0],
        mb(now_counts[1]),
        since[2],
        mb(since[3]),
        now_counts[2],
        mb(now_counts[3]),
        mb(since[4]),
        mb(now_counts[4]),
        since[5],
        mb(since[6]),
        now_counts[5],
        mb(now_counts[6]),
        since[7],
        since[8] >> 10,
        now_counts[7],
        now_counts[8] >> 10,
        lazy[0],
        mb(lazy[1]),
        lazy[8],
        lazy[2],
        lazy[3],
        lazy[4],
        mb(lazy[5]),
        lazy[6],
        lazy[7],
        lazy[9],
        lazy[11],
        lazy[10],
        lazy[12],
        mb(lazy[13]),
        mb(lazy[14]),
    );
}
#[cfg(test)]
mod tests {
    #[test]
    fn lines_come_every_few_seconds_when_asked_for() {
        assert_eq!(super::every_of(None), 0);
        assert_eq!(super::every_of(Some(0)), 0);
        assert_eq!(super::every_of(Some(1)), 5_000);
        assert_eq!(super::every_of(Some(30)), 30_000);
    }
}
