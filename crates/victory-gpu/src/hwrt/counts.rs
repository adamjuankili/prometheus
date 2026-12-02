//! `VICTORY_HWRT_COUNT=1` (EXP-0115, a measurement): the rewritten walks'
//! own counts on the card, by walking program. Each walker gets a region of
//! [`REGION`] bytes in one buffer the PC can read; its walk loops add to it a
//! wave at a time (`victory_shader::emit::HWRT_COUNTERS` dwords: entries,
//! those with no context, with a ray not finite, entries in `MISS`, node
//! tests in `EMULATE` (software steps), in `HW` (candidate steps), in `MISS`,
//! the opaque path's start-overs, and `Proceed`s). With the builder-time
//! line, one line "hwrt walk counts": per frame and per program, the counts
//! since the last line (read without waiting for the card: a frame's worth
//! may sit on either side).

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::object::This;

/// Bytes of one program's region (a root view's address is aligned so).
const REGION: u64 = 256;
/// Programs with a region of their own; the others share region 0.
const PROGRAMS: usize = 64;
/// Counters a region holds (and the line shows).
const COUNTERS: usize = victory_shader::emit::HWRT_COUNTERS as usize;
const NAMES: [&str; COUNTERS] = [
    "entries",
    "no context",
    "ray not finite",
    "in MISS",
    "software node tests",
    "candidate steps",
    "MISS node tests",
    "start-overs",
    "Proceeds",
    "all software node tests",
    "start-overs at an instance",
    "start-overs at a back face",
];

struct Counts {
    buffer: ID3D12Resource,
    gpu: u64,
    data: usize,
    /// Region by program hash (0: the others).
    regions: HashMap<String, usize>,
    /// What the last line read, by region.
    last: Vec<[u32; COUNTERS]>,
}

// SAFETY: a free-threaded object and a mapping read under the mutex.
unsafe impl Send for Counts {}

static COUNTS: Mutex<Option<Option<Counts>>> = Mutex::new(None);

fn make() -> Option<Counts> {
    let host = crate::host::host()?;
    let bytes = REGION * PROGRAMS as u64;
    // In the card's memory where the CPU can map it (atomics there cost the walks little;
    // in system memory they took B-0233 from ~8 to ~1 fps), else system memory.
    let (buffer, data) = host.mapped_card_buffer(bytes, true).or_else(|| host.shared_buffer_own(bytes))?;
    // SAFETY: a fresh mapping of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::warn!("VICTORY_HWRT_COUNT=1: the rewritten walks count on the card (line \"hwrt walk counts\")");
    Some(Counts { buffer, gpu, data: data as usize, regions: HashMap::new(), last: vec![[0; COUNTERS]; PROGRAMS] })
}

fn with<R>(f: impl FnOnce(&mut Counts) -> R) -> Option<R> {
    let mut guard = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(make).as_mut().map(f)
}

/// The counter region of the walking program of pipeline `pipeline` (region
/// 0 for one without a hash or past [`PROGRAMS`]).
pub(crate) fn gpu(pipeline: This) -> Option<u64> {
    let hash = crate::pipeline::shader_hash(pipeline).unwrap_or("?").to_string();
    with(|c| {
        let next = c.regions.len() + 1;
        let region = *c.regions.entry(hash).or_insert(if next < PROGRAMS { next } else { 0 });
        let _ = &c.buffer;
        c.gpu + REGION * region as u64
    })
}

/// The line for the window of `frames` frames (the builder-time line's).
pub(crate) fn line(frames: f64) {
    if !victory_shader::emit::hwrt_count() {
        return;
    }
    let Some(text) = with(|c| {
        let mut rows: Vec<(f64, String)> = Vec::new();
        let mut regions: Vec<(&String, &usize)> = c.regions.iter().collect();
        regions.sort_by_key(|r| *r.1);
        let mut others_read = false;
        for (hash, &region) in regions {
            if region == 0 {
                if others_read {
                    continue;
                }
                others_read = true;
            }
            let mut now = [0u32; COUNTERS];
            // SAFETY: the mapping holds PROGRAMS regions of REGION bytes; the
            // card adds to them while we read (a count may be a frame off).
            unsafe {
                let p = (c.data as *const u32).add(region * (REGION as usize / 4));
                for (k, n) in now.iter_mut().enumerate() {
                    *n = p.add(k).read_volatile();
                }
            }
            let d: Vec<f64> = (0..COUNTERS).map(|k| f64::from(now[k].wrapping_sub(c.last[region][k])) / frames).collect();
            c.last[region] = now;
            if d.iter().all(|&x| x == 0.0) {
                continue;
            }
            let mut fields: Vec<String> = (0..COUNTERS).map(|k| format!("{} {:.0}", NAMES[k], d[k])).collect();
            if d[1] > 0.0 {
                // The structures lanes found no context for (four slots of two dwords from
                // dword 32, the last lane's in each).
                let mut seen = Vec::new();
                for s in 0..4 {
                    // SAFETY: as above.
                    let missed = unsafe {
                        let p = (c.data as *const u32).add(region * (REGION as usize / 4) + 32 + 2 * s);
                        u64::from(p.read_volatile()) | u64::from(p.add(1).read_volatile()) << 32
                    };
                    if missed != 0 && !seen.contains(&missed) {
                        seen.push(missed);
                        fields.push(format!("no context for {missed:#x} ({})", super::host::what_is(missed)));
                    }
                }
            }
            rows.push((d[4] + d[5] + d[9], format!("{} [{}]", if region == 0 { "others" } else { hash.as_str() }, fields.join(", "))));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        rows.into_iter().map(|r| r.1).collect::<Vec<_>>().join("; ")
    }) else {
        return;
    };
    tracing::warn!(target: "hwrt", "hwrt walk counts: per frame, by program (lanes): {}", if text.is_empty() { "none" } else { &text });
}
