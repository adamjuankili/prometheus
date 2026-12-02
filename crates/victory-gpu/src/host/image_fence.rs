//! The image fence (EXP-0109; candidate for ISS-010 and ISS-008): a host
//! texture made while a submission ran cannot have been filled by it (its
//! uploads are recorded after it was made, into a later one); if a slot of a
//! shared descriptor heap (one the title's tables index, which a running
//! submission reads) is made to show it before that submission finished,
//! that submission can sample a texture nothing has written: black, or old
//! memory, for a frame.
//!
//! - [`born`]: a new host copy is noted with the fence value of the newest
//!   submission sent ([`sending`]), if that one has not finished.
//! - [`before`] (`VICTORY_IMAGE_FENCE=1`; off by default): before such a
//!   slot is made from a texture noted so, the thread waits for that fence
//!   value (`VICTORY_IMAGE_FENCE_MS` at most, 250 by default; a wait that
//!   ends there is counted and the slot is made anyway).
//! - [`published`] (`VICTORY_IMAGE_FENCE_AUDIT=1`): every texture a shared
//!   slot is made to show is counted, and those whose noted submission was
//!   still running ("exposed"); [`status`] says the counts at warn level
//!   every 30 s, so a run with the audit alone says whether the case
//!   happens, and how often, before the wait is turned on.
//!
//! After lobomfz/VIctory-xmem 9f573f8 (`host/image_fence.rs`,
//! GPL-3.0-or-later): births are noted where this tree makes host copies of
//! title textures (`crate::resource`, its textures are placed in pooled
//! heaps, not made resident one by one), the wait has a time limit, and the
//! fence's removal value is not taken as a failure here.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

fn guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_IMAGE_FENCE").is_some_and(|v| v == "1"))
}

fn audit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_IMAGE_FENCE_AUDIT").is_some_and(|v| v == "1"))
}

/// The longest wait, in milliseconds.
fn wait_ms() -> u32 {
    static MS: OnceLock<u32> = OnceLock::new();
    *MS.get_or_init(|| wait_ms_of(std::env::var("VICTORY_IMAGE_FENCE_MS").ok().as_deref()))
}

fn wait_ms_of(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(250).clamp(1, 10_000)
}

/// The fence value of the newest submission sent, of the newest seen
/// finished, and the newest a birth was noted with.
static SENT: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static LATEST: AtomicU64 = AtomicU64::new(0);

/// Births noted, waits, their microseconds, the longest, textures shown by
/// shared slots (audit), of them exposed (audit), waits that ended at the
/// time limit.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const BIRTHS: usize = 0;
const WAITS: usize = 1;
const WAIT_US: usize = 2;
const MAX_US: usize = 3;
const OBSERVED: usize = 4;
const EXPOSED: usize = 5;
const TIMEOUTS: usize = 6;

/// Host textures (by interface pointer) made while the submission of the
/// fence value beside them ran. Entries of finished submissions go as new
/// ones come in.
#[derive(Default)]
struct Births(HashMap<usize, u64>);

impl Births {
    /// `texture` made while submission `cut` ran (`completed`: the newest
    /// value finished now).
    fn note(&mut self, texture: usize, cut: u64, completed: u64) {
        self.0.retain(|_, &mut at| at > completed);
        self.0.insert(texture, cut);
    }

    /// The submission `texture` waits for, if it has not finished by `done`.
    fn pending(&self, texture: usize, done: u64) -> Option<u64> {
        self.0.get(&texture).copied().filter(|&cut| cut > done)
    }
}

const SHARDS: usize = 32;
static BIRTH: [Mutex<Option<Births>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];

fn shard(raw: usize) -> &'static Mutex<Option<Births>> {
    &BIRTH[((raw >> 4) ^ (raw >> 12)) % SHARDS]
}

/// The newest fence value finished (noted in [`DONE`]).
fn completed(host: &super::Host) -> u64 {
    // SAFETY: a plain query of our fence.
    let value = unsafe { host.fence.GetCompletedValue() };
    // (All ones: the device is removed; the host says so elsewhere, and
    // nothing waits on it here.)
    DONE.fetch_max(value, AcqRel);
    value
}

/// The submission of fence value `value` is about to be sent.
pub(super) fn sending(value: u64) {
    if guard() || audit() {
        SENT.fetch_max(value, Release);
    }
}

/// Host texture `texture` was just made.
pub(crate) fn born(texture: &ID3D12Resource) {
    if !guard() && !audit() {
        return;
    }
    let cut = SENT.load(Acquire);
    if cut <= DONE.load(Acquire) {
        return;
    }
    let Some(host) = super::host() else { return };
    let finished = completed(host);
    if cut <= finished {
        return;
    }
    let raw = texture.as_raw() as usize;
    shard(raw).lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Births::default).note(raw, cut, finished);
    LATEST.fetch_max(cut, Release);
    STATS[BIRTHS].fetch_add(1, Relaxed);
}

/// The fence value `texture` waits for, if its submission still runs.
fn pending(texture: &ID3D12Resource) -> Option<(&'static super::Host, u64)> {
    let done = DONE.load(Acquire);
    if LATEST.load(Acquire) <= done {
        return None;
    }
    let raw = texture.as_raw() as usize;
    let cut = shard(raw).lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.pending(raw, done)?;
    let host = super::host()?;
    (cut > completed(host)).then_some((host, cut))
}

/// A thread's event for [`before`]'s waits.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: our own event.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

thread_local! {
    static EVENT: Option<Event> = {
        // SAFETY: a plain auto-reset event.
        unsafe { CreateEventW(None, false, false, None) }.ok().map(Event)
    };
}

/// Waits until `cut` has finished, `ms` at most: whether it has.
fn wait_for(host: &super::Host, cut: u64, ms: u32) -> bool {
    let started = std::time::Instant::now();
    EVENT.with(|event| {
        let Some(event) = event else { return false };
        loop {
            if completed(host) >= cut {
                return true;
            }
            let spent = started.elapsed().as_millis() as u32;
            if spent >= ms {
                return false;
            }
            // SAFETY: our fence and this thread's event. (A wake for an
            // earlier, timed-out value comes back here and looks again.)
            unsafe {
                if host.fence.SetEventOnCompletion(cut, event.0).is_err() {
                    return completed(host) >= cut;
                }
                if WaitForSingleObject(event.0, ms - spent) != WAIT_OBJECT_0 {
                    return completed(host) >= cut;
                }
            }
        }
    })
}

/// Before a shared descriptor slot is made to show `texture`: with
/// `VICTORY_IMAGE_FENCE=1`, the submission that ran when it was made
/// finishes first.
pub(crate) fn before(texture: &ID3D12Resource) {
    if !guard() {
        return;
    }
    let Some((host, cut)) = pending(texture) else { return };
    let started = std::time::Instant::now();
    let done = wait_for(host, cut, wait_ms());
    let us = started.elapsed().as_micros() as u64;
    STATS[WAITS].fetch_add(1, Relaxed);
    STATS[WAIT_US].fetch_add(us, Relaxed);
    STATS[MAX_US].fetch_max(us, Relaxed);
    if !done {
        STATS[TIMEOUTS].fetch_add(1, Relaxed);
    }
}

/// A shared descriptor slot now shows `texture` (the audit).
pub(crate) fn published(texture: Option<&ID3D12Resource>) {
    if !audit() {
        return;
    }
    if let Some(texture) = texture {
        STATS[OBSERVED].fetch_add(1, Relaxed);
        if pending(texture).is_some() {
            STATS[EXPOSED].fetch_add(1, Relaxed);
        }
    }
}

/// Every 30 s with the audit or the wait on, at warn level: the counts
/// since the start.
pub(super) fn status() {
    if !guard() && !audit() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = super::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 30_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let [births, waits, wait_us, max_us, observed, exposed, timeouts] = STATS.each_ref().map(|s| s.load(Relaxed));
    tracing::warn!(
        "image fence (VICTORY_IMAGE_FENCE={}, audit {}): since the start {births} host textures made while a submission ran; \
         {waits} waits for one before a shared slot showed it, {:.1} ms in all, the longest {:.1} ms, {timeouts} at the \
         time limit; {observed} textures shown by shared slots, {exposed} of them while the submission of their making ran",
        u8::from(guard()),
        if audit() { "on" } else { "off" },
        wait_us as f64 / 1000.0,
        max_us as f64 / 1000.0,
    );
}

#[cfg(test)]
mod tests {
    use super::{Births, wait_ms_of};

    /// A texture waits for the submission it was made in, and only until it
    /// has finished; finished ones leave the table as new ones come.
    #[test]
    fn a_texture_waits_for_the_submission_it_was_made_in() {
        let mut births = Births::default();
        births.note(0x100, 7, 5);
        assert_eq!(births.pending(0x100, 5), Some(7));
        assert_eq!(births.pending(0x100, 6), Some(7));
        assert_eq!(births.pending(0x100, 7), None);
        assert_eq!(births.pending(0x200, 0), None, "not made while one ran");
        births.note(0x200, 9, 7);
        assert!(!births.0.contains_key(&0x100), "7 has finished");
        assert_eq!(births.pending(0x200, 8), Some(9));
        // Made again (the same pointer for another texture): the newer cut.
        births.note(0x200, 12, 8);
        assert_eq!(births.pending(0x200, 10), Some(12));
    }

    #[test]
    fn the_wait_has_a_limit() {
        assert_eq!(wait_ms_of(None), 250);
        assert_eq!(wait_ms_of(Some("40")), 40);
        assert_eq!(wait_ms_of(Some("0")), 1);
        assert_eq!(wait_ms_of(Some("100000")), 10_000);
        assert_eq!(wait_ms_of(Some("x")), 250);
    }
}
