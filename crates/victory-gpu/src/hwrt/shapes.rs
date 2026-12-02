//! `VICTORY_HWRT_SHAPES=1` (EXP-0115): a census of the leaf triangles the
//! decode pass takes from the title's bottom levels, to see whether the
//! builder made them broken (Whiplash's #66: leaves at zero or on one point,
//! garbage headers, huge triangles).
//!
//! The decode pass counts into eight dwords of a buffer the PC reads
//! ([`super::decode`]): decodes, headers that do not read or name no leaves
//! or no finite bounds, leaf triangles, and of those the degenerate (no
//! area), those with a vertex at (0, 0, 0), those outside their header's
//! bounds (by more than 1 % of the bounds and 1 cm), those with an edge
//! over 100 m and those not finite; with `VICTORY_HWRT_CLEAN_TRIS=1` also
//! those it collapsed. One line "hwrt shapes" a window, beside the
//! builder-time line.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// `VICTORY_HWRT_SHAPES=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_SHAPES"))
}

const COUNTERS: usize = 9;
const NAMES: [&str; COUNTERS] = [
    "decodes",
    "headers that do not read",
    "leaf triangles",
    "degenerate",
    "with a vertex at 0,0,0",
    "outside their header's bounds",
    "with an edge over 100 m",
    "not finite",
    "cleaned (VICTORY_HWRT_CLEAN_TRIS)",
];

struct Census {
    _buffer: ID3D12Resource,
    gpu: u64,
    data: usize,
    last: [u32; COUNTERS],
}

// SAFETY: a free-threaded object and a mapping read under the mutex.
unsafe impl Send for Census {}

static CENSUS: Mutex<Option<Option<Census>>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Census) -> R) -> Option<R> {
    let mut guard = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(|| {
            let host = crate::host::host()?;
            let bytes = (4 * COUNTERS) as u64;
            let (buffer, data) = host.mapped_card_buffer(bytes, true).or_else(|| host.shared_buffer_own(bytes))?;
            // SAFETY: a fresh mapping of that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            tracing::warn!("VICTORY_HWRT_SHAPES=1: the decode pass counts the title's leaf triangles by shape (line \"hwrt shapes\")");
            Some(Census { _buffer: buffer, gpu, data: data as usize, last: [0; COUNTERS] })
        })
        .as_mut()
        .map(f)
}

/// The census's GPU address for the decode pass, when on.
pub(crate) fn gpu() -> Option<u64> {
    if !on() {
        return None;
    }
    with(|c| c.gpu)
}

/// The line for a window of `frames` frames (the builder-time line's).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(text) = with(|c| {
        let mut now = [0u32; COUNTERS];
        // SAFETY: the mapping holds COUNTERS dwords; the card adds to them
        // while we read (a count may be a decode off).
        unsafe {
            for (k, n) in now.iter_mut().enumerate() {
                *n = (c.data as *const u32).add(k).read_volatile();
            }
        }
        let d: Vec<u64> = now.iter().zip(&c.last).map(|(n, l)| u64::from(n.wrapping_sub(*l))).collect();
        c.last = now;
        text(&d, frames)
    }) else {
        return;
    };
    tracing::warn!(target: "hwrt", "{text}");
}

/// The line's text from the window's counts. Pure, for testing.
fn text(d: &[u64], frames: f64) -> String {
    let triangles = d[2].max(1) as f64;
    let parts: Vec<String> = (3..COUNTERS).map(|k| format!("{} {} ({:.3} %)", NAMES[k], d[k], 100.0 * d[k] as f64 / triangles)).collect();
    format!(
        "hwrt shapes: {:.1} decodes a frame ({} {} of {}), {:.0} leaf triangles a frame; of the window's {}: {}",
        d[0] as f64 / frames.max(1.0),
        NAMES[1],
        d[1],
        d[0],
        d[2] as f64 / frames.max(1.0),
        d[2],
        parts.join(", ")
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_line_names_each_count() {
        let t = super::text(&[10, 1, 1000, 5, 2, 3, 4, 0, 9], 5.0);
        assert!(t.contains("2.0 decodes a frame (headers that do not read 1 of 10)"), "{t}");
        assert!(t.contains("degenerate 5 (0.500 %)"), "{t}");
        assert!(t.contains("with an edge over 100 m 4 (0.400 %)"), "{t}");
        assert!(t.contains("cleaned (VICTORY_HWRT_CLEAN_TRIS) 9 (0.900 %)"), "{t}");
    }
}
