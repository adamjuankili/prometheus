//! The process's busiest threads, every five seconds with the frame-rate
//! lines (`VICTORY_THREAD_LINE=1`, or `=<n>` for the top `n`; off by
//! default; at warn level, so a bench's log has it).
//!
//! The submitting thread's split (`crate::host`'s `submit_split_line`) says
//! where that one thread's time goes, but not which thread is the busiest:
//! a bench's samples saw one thread at 80-84 % of a core and nothing named
//! it. Here every thread's CPU time since the last line is read
//! (`GetThreadTimes`, one snapshot of the process's threads), and the top
//! ones are said with their name (`GetThreadDescription`: ours are named,
//! `victory-submit` is the submitting thread) or where they began
//! (module + offset), their share of a core and their user and kernel
//! milliseconds a frame. Next to it, the submitting thread's split by stage
//! over the same five seconds. Cost: one snapshot and a few hundred
//! `OpenThread`/`GetThreadTimes` calls per line, on the presenting thread.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// How many threads the line names; `None` if off.
pub(crate) fn on() -> Option<usize> {
    static TOP: OnceLock<Option<usize>> = OnceLock::new();
    *TOP.get_or_init(|| top_of(std::env::var("VICTORY_THREAD_LINE").ok().as_deref()))
}

/// [`on`]'s value read: `1` (or any other word but `0`) the top 8.
fn top_of(value: Option<&str>) -> Option<usize> {
    let value = value?.trim();
    if value.is_empty() || value == "0" {
        return None;
    }
    Some(match value.parse::<usize>() {
        Ok(n) if n > 1 => n.min(64),
        _ => 8,
    })
}

/// A thread as one look found it.
#[derive(Clone, Debug, PartialEq)]
struct Sample {
    id: u32,
    /// 100 ns units since the thread began.
    user: u64,
    kernel: u64,
}

/// What the last line saw: when, at which frame, each thread's times.
struct Before {
    at: std::time::Instant,
    frame: u64,
    times: HashMap<u32, (u64, u64)>,
}

static BEFORE: Mutex<Option<Before>> = Mutex::new(None);

/// The submitting thread's split (`crate::host`'s `SPLIT`, nanoseconds) since
/// the last line: the frame-rate line takes it every second, this adds what it
/// took.
static SPLIT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// The frame-rate line took `ns` of the submitting thread's split.
pub(crate) fn split(ns: &[u64; 16]) {
    if on().is_none() {
        return;
    }
    for (sum, &n) in SPLIT.iter().zip(ns) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Of `now`, the threads that ran since `before`, busiest first: index into
/// `now`, user and kernel 100 ns units since. A thread `before` does not
/// know began since: all of its time counts. Threads that ended are gone.
fn busiest(before: &HashMap<u32, (u64, u64)>, now: &[Sample]) -> Vec<(usize, u64, u64)> {
    let mut ran: Vec<(usize, u64, u64)> = now
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let (user, kernel) = before.get(&s.id).copied().unwrap_or((0, 0));
            (i, s.user.saturating_sub(user), s.kernel.saturating_sub(kernel))
        })
        .filter(|&(_, u, k)| u + k > 0)
        .collect();
    ran.sort_by(|a, b| (b.1 + b.2).cmp(&(a.1 + a.2)).then(a.0.cmp(&b.0)));
    ran
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    fn NtQueryInformationThread(
        thread: windows_sys::Win32::Foundation::HANDLE,
        class: u32,
        out: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
}

/// The process's threads, their times, and for each a way to name it later.
fn look() -> Vec<(Sample, Thread)> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetThreadTimes, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (process, snapshot) = unsafe { (GetCurrentProcessId(), CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Vec::new();
    }
    let mut found = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            // SAFETY: a thread of this process, opened for queries only.
            let handle = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, entry.th32ThreadID) };
            if !handle.is_null() {
                let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
                // SAFETY: an open handle and four out values.
                let read = unsafe { GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) } != 0;
                let of = |t: &FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
                if read {
                    found.push((Sample { id: entry.th32ThreadID, user: of(&user), kernel: of(&kernel) }, Thread(handle)));
                } else {
                    // SAFETY: opened above.
                    unsafe { CloseHandle(handle) };
                }
            }
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    found
}

/// The process's threads now (`crate::framesplit`): id, user + kernel time
/// in 100 ns units since each began, and name ([`Thread::name`]).
pub(crate) fn times() -> Vec<(u32, u64, String)> {
    look().into_iter().map(|(s, t)| (s.id, s.user + s.kernel, t.name())).collect()
}

/// An open thread handle (for queries), closed when dropped.
struct Thread(windows_sys::Win32::Foundation::HANDLE);

impl Drop for Thread {
    fn drop(&mut self) {
        // SAFETY: opened by `look`, closed once.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

impl Thread {
    /// Its description, else where it began (module and offset).
    fn name(&self) -> String {
        use windows_sys::Win32::System::Threading::GetThreadDescription;
        let mut text = std::ptr::null_mut();
        // SAFETY: the system allocates the string; it is freed with LocalFree.
        unsafe {
            if GetThreadDescription(self.0, &mut text) >= 0 && !text.is_null() {
                let len = (0..).take_while(|&i| *text.add(i) != 0).count();
                let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
                windows_sys::Win32::Foundation::LocalFree(text.cast());
                if !name.trim().is_empty() {
                    return name;
                }
            }
        }
        const START_ADDRESS: u32 = 9; // ThreadQuerySetWin32StartAddress
        let mut start = 0usize;
        // SAFETY: writes one pointer-sized start address.
        let status = unsafe {
            NtQueryInformationThread(self.0, START_ADDRESS, (&raw mut start).cast(), size_of::<usize>() as u32, std::ptr::null_mut())
        };
        if status < 0 || start == 0 {
            return "?".into();
        }
        where_is(start)
    }
}

/// `address` as module + offset: the module's file name if the loader knows
/// it, else the base of the allocation it lies in (the title's image is
/// mapped by our own loader).
fn where_is(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut module = std::ptr::null_mut();
    // SAFETY: a lookup by address that takes no reference.
    let known = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    } != 0;
    if known && !module.is_null() {
        let mut path = [0u16; 260];
        // SAFETY: room for `path.len()` characters.
        let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        let path = String::from_utf16_lossy(&path[..n.min(path.len())]);
        let file = path.rsplit(['\\', '/']).next().unwrap_or("?");
        return format!("{file}+{:#x}", address - module as usize);
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) } != 0 && !info.AllocationBase.is_null() {
        let base = info.AllocationBase as usize;
        return format!("{base:#x}+{:#x}", address - base);
    }
    format!("{address:#x}")
}

/// The line, if it is on: called with the frame-rate lines every five
/// seconds. The first call only takes the times to count from.
pub(crate) fn line() {
    let Some(top) = on() else {
        return;
    };
    let now = std::time::Instant::now();
    let frame = crate::frame::current();
    let threads = look();
    let samples: Vec<Sample> = threads.iter().map(|(s, _)| s.clone()).collect();
    let before = {
        let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        before.replace(Before { at: now, frame, times: samples.iter().map(|s| (s.id, (s.user, s.kernel))).collect() })
    };
    let split: [u64; 16] = std::array::from_fn(|i| SPLIT[i].swap(0, Ordering::Relaxed));
    let Some(before) = before else {
        return;
    };
    let wall_ms = (now - before.at).as_secs_f64() * 1000.0;
    if wall_ms <= 0.0 {
        return;
    }
    let frames = frame.saturating_sub(before.frame).max(1) as f64;
    let ran = busiest(&before.times, &samples);
    // 100 ns units to ms.
    let ms = |units: u64| units as f64 / 1e4;
    let all: u64 = ran.iter().map(|r| r.1 + r.2).sum();
    let mut submit_ms = None;
    let named: Vec<String> = ran
        .iter()
        .take(top)
        .enumerate()
        .map(|(rank, &(i, user, kernel))| {
            let name = threads[i].1.name();
            if name == "victory-submit" {
                submit_ms = Some(ms(user + kernel));
            }
            format!(
                "{}) {name} #{}: {:.0} % of a core, {:.1} ms a frame ({:.1} user + {:.1} kernel)",
                rank + 1,
                samples[i].id,
                ms(user + kernel) * 100.0 / wall_ms,
                ms(user + kernel) / frames,
                ms(user) / frames,
                ms(kernel) / frames,
            )
        })
        .collect();
    tracing::warn!(
        "threads by CPU over the last {:.1} s ({:.1} fps; VICTORY_THREAD_LINE): the process {:.1} cores busy in {} threads that ran; {}",
        wall_ms / 1000.0,
        frames * 1000.0 / wall_ms,
        ms(all) / wall_ms,
        ran.len(),
        named.join("; ")
    );
    let part = |i: usize| split[i] as f64 / 1e6 / frames;
    let sum: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| part(i)).sum();
    if sum > 0.0 {
        let cpu = submit_ms.map_or_else(|| "not among the top".to_string(), |ms| format!("{:.1} ms of CPU", ms / frames));
        tracing::warn!(
            "the submitting thread by stage, per frame over the same time (VICTORY_THREAD_LINE; {cpu}): {sum:.1} ms in its \
             submissions: write-watch asks {:.1}, title bytes under flights' writes {:.1}, the lists' steps {:.1} (refreshes \
             {:.1}, copies and fills {:.1}), snapshots {:.1}, copies in the card's memory {:.1}, sending the lists {:.1}, \
             submission lock {:.1}, planning card steps {:.1}, waiting for flights {:.1}, heaps' records and sweep {:.1}, \
             waiting for the heaps' records {:.1}",
            part(0),
            part(1),
            part(2),
            part(6),
            part(7),
            part(3),
            part(4),
            part(5),
            part(11),
            part(12),
            part(13),
            part(14),
            part(15),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_reads_on_as_the_top_eight_or_a_count() {
        assert_eq!(top_of(None), None);
        assert_eq!(top_of(Some("0")), None);
        assert_eq!(top_of(Some("")), None);
        assert_eq!(top_of(Some("1")), Some(8));
        assert_eq!(top_of(Some("on")), Some(8));
        assert_eq!(top_of(Some("12")), Some(12));
        assert_eq!(top_of(Some("1000")), Some(64));
    }

    #[test]
    fn busiest_counts_since_the_last_look_and_new_threads_whole() {
        let before: HashMap<u32, (u64, u64)> = [(1, (100, 10)), (2, (50, 50)), (3, (7, 7))].into_iter().collect();
        let now = [
            Sample { id: 1, user: 150, kernel: 10 }, // ran 50
            Sample { id: 2, user: 250, kernel: 60 }, // ran 210
            Sample { id: 3, user: 7, kernel: 7 },    // idle: left out
            Sample { id: 4, user: 30, kernel: 0 },   // new: all of it
        ];
        assert_eq!(busiest(&before, &now), vec![(1, 200, 10), (0, 50, 0), (3, 30, 0)]);
    }

    #[test]
    fn a_look_finds_this_thread_and_its_name() {
        let spin = std::thread::Builder::new()
            .name("victory-threadline-test".into())
            .spawn(|| {
                let began = std::time::Instant::now();
                let mut x = 0u64;
                while began.elapsed() < std::time::Duration::from_millis(30) {
                    x = std::hint::black_box(x.wrapping_add(1));
                }
                // SAFETY: plain query.
                let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                let found = look();
                let (sample, thread) = found.iter().find(|(s, _)| s.id == me).expect("this thread");
                assert!(sample.user + sample.kernel > 0);
                assert_eq!(thread.name(), "victory-threadline-test");
            })
            .unwrap();
        spin.join().unwrap();
        // A start address names its module.
        assert!(where_is(where_is as *const () as usize).contains('+'));
    }
}
