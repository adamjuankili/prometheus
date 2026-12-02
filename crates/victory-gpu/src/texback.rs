//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_KINDS: std::cell::Cell<Option<&'static [(u64, u32, u32)]>> =
        const { std::cell::Cell::new(None) };
}

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    #[cfg(test)]
    if let Some(kinds) = TEST_KINDS.get() {
        return kinds;
    }
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }

    /// Whether the ticket is still valid: the texture's memory has not been
    /// reused or remapped since it was registered. A stale target is
    /// re-registered so the read-back tracks the memory the texture is in
    /// now, not where it was when it was last written.
    pub(crate) fn fresh(&self) -> bool { self.ticket.valid.load(Ordering::Acquire) }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    /// The buffer's bytes, its key in [`RECYCLED`]; 0 once the read-back is
    /// shared ([`Back::share`]): a shared buffer is released, never recycled,
    /// so no other copy can take it while a later landing still reads it.
    size: AtomicU64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// With `VICTORY_RECYCLE_READBACK=1` the buffer goes to [`RECYCLED`] when the
/// list that holds it is reset (or dropped), instead of being released.
impl Drop for Back {
    fn drop(&mut self) {
        let size = self.size.load(Ordering::Relaxed);
        if recycling(size) {
            recycle(size, self.buffer.clone());
        }
    }
}

/// Read-back buffers of texture copies, kept by their exact size for the
/// next copy of that size (`VICTORY_RECYCLE_READBACK=1`, EXP-0107; off by
/// default): the water's copies back are the same few kinds every frame, and
/// each was a committed buffer made and released per list. Buffers of 1 MiB
/// and less, 32 MiB of them at most. A buffer given back is handed out again
/// only once every submission begun before it was given back has finished
/// (the rule of `crate::host::retire`). After lobomfz/VIctory-xmem 9f573f8
/// (`texback.rs` `Pool`, GPL-3.0-or-later).
static RECYCLED: Mutex<Pool<ID3D12Resource>> = Mutex::new(Pool::new());

/// The largest buffer kept, and the most bytes kept (each counted in whole
/// 64 KiB, as the card places it).
const RECYCLE_LARGEST: u64 = 1 << 20;
const RECYCLE_MOST: u64 = 32 << 20;

/// Times a buffer was taken from [`RECYCLED`], given to it, and turned away
/// (full).
static RECYCLE_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn recycling(size: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    (1..=RECYCLE_LARGEST).contains(&size) && *ON.get_or_init(|| crate::switch::on("VICTORY_RECYCLE_READBACK"))
}

/// Things kept by exact size, each with the submission after which it may
/// be used again, within a limit of bytes.
struct Pool<T> {
    by_size: std::collections::BTreeMap<u64, Vec<(u64, T)>>,
    bytes: u64,
}

impl<T> Pool<T> {
    const fn new() -> Self {
        Pool { by_size: std::collections::BTreeMap::new(), bytes: 0 }
    }

    fn charge(size: u64) -> u64 {
        size.next_multiple_of(65536)
    }

    /// One of `size` bytes whose submission has finished (`finished`: the
    /// newest of which all before it have).
    fn take(&mut self, size: u64, finished: u64) -> Option<T> {
        let group = self.by_size.get_mut(&size)?;
        let i = group.iter().position(|&(after, _)| after <= finished)?;
        let (_, thing) = group.swap_remove(i);
        if group.is_empty() {
            self.by_size.remove(&size);
        }
        self.bytes -= Self::charge(size);
        Some(thing)
    }

    /// Keeps `thing` of `size` bytes, usable once submission `after` has
    /// finished; handed back if that would pass `most` bytes.
    fn give(&mut self, size: u64, after: u64, thing: T, most: u64) -> Result<(), T> {
        let charge = Self::charge(size);
        if self.bytes + charge > most {
            return Err(thing);
        }
        self.bytes += charge;
        self.by_size.entry(size).or_default().push((after, thing));
        Ok(())
    }
}

/// A recycled buffer of `size` bytes, if one is free.
fn ready_buffer(size: u64) -> Option<ID3D12Resource> {
    if !recycling(size) {
        return None;
    }
    let finished = crate::host::submissions().1;
    let found = RECYCLED.lock().unwrap_or_else(|e| e.into_inner()).take(size, finished);
    if found.is_some() {
        RECYCLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    }
    found
}

fn recycle(size: u64, buffer: ID3D12Resource) {
    // (Those the title made and the host has not begun get the next numbers.)
    let after = crate::host::submissions().0 + crate::queue::queued();
    let kept = RECYCLED.lock().unwrap_or_else(|e| e.into_inner()).give(size, after, buffer, RECYCLE_MOST);
    RECYCLE_COUNTS[if kept.is_ok() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
}

/// Once a minute while the switch is on, at warn level (a bench run's log
/// has it): what [`RECYCLED`] holds and how it was used.
pub(crate) fn recycled_line() {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("VICTORY_RECYCLE_READBACK")) {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 60_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let bytes = RECYCLED.lock().unwrap_or_else(|e| e.into_inner()).bytes;
    let [taken, given, full] = RECYCLE_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
    tracing::warn!(
        "texture read-back buffers recycled (VICTORY_RECYCLE_READBACK=1): {:.1} MB kept; since the start {taken} reused, \
         {given} kept, {full} released (pool full)",
        bytes as f64 / (1 << 20) as f64
    );
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let buffer = ready_buffer(total).or_else(|| host.read_back_buffer(total))?;
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back { buffer, size: AtomicU64::new(total), footprints, rows, mips, layout: target.layout, ticket: target.ticket })
}

impl Back {
    /// Another handle on the same read-back (the buffer, the layout, the
    /// ticket), for a copy done later ([`land`] with `VICTORY_LAZY_BACK`).
    fn share(&self) -> Back {
        // (`VICTORY_RECYCLE_READBACK`, EXP-0107, with `VICTORY_LAZY_BACK`, EXP-0007: neither
        // handle recycles the buffer once it is shared.)
        self.size.store(0, Ordering::Relaxed);
        Back {
            buffer: self.buffer.clone(),
            size: AtomicU64::new(0),
            footprints: self.footprints.clone(),
            rows: self.rows.clone(),
            mips: self.mips,
            layout: self.layout.clone(),
            ticket: self.ticket.clone(),
        }
    }
}

// SAFETY: a D3D12 resource (free-threaded) and plain data.
unsafe impl Send for Back {}

/// Once the list has run: its texels go into the texture's title memory.
/// With `VICTORY_LAZY_BACK=1` (`crate::lazyback`) that memory becomes the
/// card's instead, and the texels go in when the title's CPU (or ours) first
/// touches it; a later list's read-back of the same texture replaces this one
/// before that, which is then never tiled. Memory that cannot be the card's
/// is copied into at once, as before.
pub(crate) fn land(back: &Back) {
    if crate::lazyback::on() && back.ticket.valid.load(Ordering::Acquire) {
        let (at, end) = back.range();
        let later = back.share();
        if crate::lazyback::own(at, end - at, Box::new(move || land_now(&later))) {
            return;
        }
    }
    land_now(back);
}

/// Textures copied back into title memory since the start, and their bytes
/// (for the memory line).
pub(crate) static LANDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`land`], now.
fn land_now(back: &Back) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    // Put in on a touch (`crate::lazyback`), maybe on a thread that holds
    // either lock itself: each waited for a moment only, then gone without
    // (the reads and writes below are the safe ones, which a mapping change
    // cannot fault; the ticket is an atomic).
    let lazy = crate::lazyback::filling();
    let _mapping = if lazy { crate::lazyback::mapping_for() } else { Some(crate::watch::title_memory_reading()) };
    let _ticket_guard =
        if lazy { crate::lazyback::lock_for(&TICKETS, "texback's tickets") } else { Some(TICKETS.lock().unwrap_or_else(|e| e.into_inner())) };
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let mut tiled = vec![0u8; size];
    // Keep title bytes the subresources do not cover.
    if !crate::host::read_into(at as *const u8, &mut tiled) {
        return;
    }
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if back.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return;
        }
    }
    for (i, (footprint, &rows)) in back.footprints.iter().zip(&back.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: the subresource's part of the mapped buffer.
        let linear = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(footprint.Offset as usize), len) };
        if let Err(e) = back.layout.tile(&mut tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            // SAFETY: mapped above.
            unsafe { back.buffer.Unmap(0, None) };
            return;
        }
    }
    // SAFETY: mapped above.
    unsafe { back.buffer.Unmap(0, None) };
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    LANDED[0].fetch_add(1, Ordering::Relaxed);
    LANDED[1].fetch_add(size as u64, Ordering::Relaxed);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let _serial = crate::test_serial();
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    /// Recycled buffers come back by exact size, only after the submission
    /// they were given back behind has finished, within the byte limit
    /// (each counted in whole 64 KiB).
    #[test]
    fn recycled_buffers_wait_for_their_submission_and_fit_the_limit() {
        let mut pool: Pool<&str> = Pool::new();
        assert_eq!(pool.give(1000, 5, "a", 3 * 65536), Ok(()));
        assert_eq!(pool.give(1000, 7, "b", 3 * 65536), Ok(()));
        assert_eq!(pool.give(70_000, 5, "c", 3 * 65536), Err("c"), "two 64 KiB pieces more pass the limit");
        assert_eq!(pool.give(2000, 5, "d", 3 * 65536), Ok(()));
        assert_eq!(pool.bytes, 3 * 65536);
        assert_eq!(pool.take(1000, 4), None, "nothing finished yet");
        assert_eq!(pool.take(1500, 9), None, "no other size");
        assert_eq!(pool.take(1000, 6), Some("a"));
        assert_eq!(pool.take(1000, 6), None, "b waits for 7");
        assert_eq!(pool.take(1000, 7), Some("b"));
        assert_eq!(pool.take(1000, 99), None);
        assert_eq!(pool.bytes, 65536);
        assert_eq!(pool.take(2000, 5), Some("d"));
        assert_eq!(pool.bytes, 0);
        assert!(pool.by_size.is_empty());
    }

    #[test]
    fn only_small_buffers_are_recycled() {
        // Off unless the switch is set, and never for nothing or above 1 MiB.
        assert!(!recycling(0));
        assert!(!recycling(RECYCLE_LARGEST + 1));
    }
}
