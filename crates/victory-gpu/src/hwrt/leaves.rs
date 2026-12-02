//! EXP-0115 (full RT-4, route 1): the title builder's lone triangle leaves
//! held against the inputs of their builds, for `VICTORY_HWRT_NATIVE_BUILD`
//! to write the same (EXP-0116: dwords 0-11 vertices, 12 = the builder's
//! k[11], 13 = the triangle's index in its geometry, 14 = -1, 15 = 9 for a
//! lone triangle). What a check sample cannot say from the disassembly: in
//! which slot each input vertex lies, and what k[11] is.
//!
//! For every sampled bottom level whose build is known and whose geometry
//! the CPU can read (R32G32B32_FLOAT vertices, no index buffer or 16/32-bit
//! indices, no transform), each input triangle is keyed by its three
//! positions; each lone leaf of the copy (dword 15 = 9, no pair bit) is
//! found by its slots' positions. The probe counts the slot orders found, how
//! often dword 13 is the index and dword 14 is -1, how often dword 12 is the
//! geometry's index, and keeps a few (dword 12, geometry, flags, index).

use std::collections::{BTreeMap, HashMap};

use super::mirror::{self, Memory};
use crate::dxr::Geometry;

/// Input triangles read from one bottom level's geometry, at most.
const MOST: u64 = 1 << 15;
const R32G32B32_FLOAT: u32 = 6;
const R32_UINT: u32 = 42;
const R16_UINT: u32 = 57;
/// The typeless forms some titles pass (B-0192: 53 for 16-bit indices).
const R16_TYPELESS: u32 = 53;
const R32_TYPELESS: u32 = 39;

fn read_u32(at: u64) -> Option<u32> {
    let b = crate::dxr::title_bytes(at, 4)?;
    Some(u32::from_le_bytes(b[..4].try_into().ok()?))
}

/// A vertex position of DXGI `format` from its bytes (the formats D3D12
/// builds take), and the bytes it reads; none for another format.
pub(crate) fn decode_position(format: u32, b: &[u8]) -> Option<[f32; 3]> {
    let u16_ = |k: usize| u16::from_le_bytes([b[2 * k], b[2 * k + 1]]);
    let f32_ = |k: usize| f32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    let half = |k: usize| half_to_f32(u16_(k));
    let sn16 = |k: usize| (f32::from(u16_(k) as i16) / 32767.0).max(-1.0);
    let un16 = |k: usize| f32::from(u16_(k)) / 65535.0;
    let sn8 = |k: usize| (f32::from(b[k] as i8) / 127.0).max(-1.0);
    let un8 = |k: usize| f32::from(b[k]) / 255.0;
    Some(match format {
        2 | 6 => [f32_(0), f32_(1), f32_(2)],
        16 => [f32_(0), f32_(1), 0.0],
        10 => [half(0), half(1), half(2)],
        34 => [half(0), half(1), 0.0],
        13 => [sn16(0), sn16(1), sn16(2)],
        37 => [sn16(0), sn16(1), 0.0],
        11 => [un16(0), un16(1), un16(2)],
        35 => [un16(0), un16(1), 0.0],
        28 => [un8(0), un8(1), un8(2)],
        49 => [un8(0), un8(1), 0.0],
        31 => [sn8(0), sn8(1), sn8(2)],
        51 => [sn8(0), sn8(1), 0.0],
        24 => {
            let w = u32::from_le_bytes(b[..4].try_into().unwrap());
            [(w & 0x3ff) as f32 / 1023.0, ((w >> 10) & 0x3ff) as f32 / 1023.0, ((w >> 20) & 0x3ff) as f32 / 1023.0]
        }
        _ => return None,
    })
}

/// The bytes a position of `format` takes.
pub(crate) fn position_bytes(format: u32) -> usize {
    match format {
        2 => 16,
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        _ => 4,
    }
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = (u32::from(h >> 15), u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, m) => {
            let lz = m.leading_zeros() - 21;
            (s << 31) | ((127 - 15 - lz) << 23) | (((m << (lz + 1)) & 0x3ff) << 13)
        }
        (31, m) => (s << 31) | 0x7f80_0000 | (m << 13),
        (e, m) => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Geometries of the sampled bottom levels by (vertex format, index format,
/// transform or not).
fn formats(sampled: &[(u64, Vec<Geometry>)]) -> String {
    let mut seen: BTreeMap<(u32, u32, bool), u64> = BTreeMap::new();
    for g in sampled.iter().flat_map(|s| s.1.iter()) {
        if let Geometry::Triangles { vertex_format, index_format, transform, .. } = *g {
            *seen.entry((vertex_format, index_format, transform != 0)).or_default() += 1;
        }
    }
    seen.iter().map(|((v, i, t), n)| format!("{v}/{i}/{}:{n}", if *t { "T" } else { "-" })).collect::<Vec<_>>().join(" ")
}

/// The three positions (bits) of each input triangle, by its sorted key:
/// geometry index, triangle index, the positions in input order (decoded by
/// format, times the geometry's transform when it has one).
fn inputs(geometries: &[Geometry], skipped: &mut u64) -> HashMap<[[u32; 3]; 3], (u32, u32, [[u32; 3]; 3])> {
    let mut out = HashMap::new();
    for (gi, g) in geometries.iter().enumerate() {
        let Geometry::Triangles { transform, index_format, vertex_format, indices, vertices, index_buffer, vertex_buffer, vertex_stride, .. } = *g else {
            continue;
        };
        let m: Option<[f32; 12]> = if transform == 0 {
            None
        } else {
            match crate::dxr::title_bytes(transform, 48) {
                Some(b) => Some(std::array::from_fn(|k| f32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))),
                None => {
                    *skipped += 1;
                    continue;
                }
            }
        };
        if decode_position(vertex_format, &[0u8; 16]).is_none() || ![0, R32_UINT, R16_UINT, R32_TYPELESS, R16_TYPELESS].contains(&index_format) {
            *skipped += 1;
            continue;
        }
        let triangles = u64::from(if index_format == 0 { vertices } else { indices } / 3).min(MOST);
        let index = |k: u64| -> Option<u64> {
            match index_format {
                0 => Some(k),
                R32_UINT | R32_TYPELESS => read_u32(index_buffer + 4 * k).map(u64::from),
                _ => read_u32(index_buffer + 2 * k & !3).map(|w| u64::from(if (2 * k) % 4 == 0 { w & 0xffff } else { w >> 16 })),
            }
        };
        let size = position_bytes(vertex_format);
        for t in 0..triangles {
            let mut p = [[0u32; 3]; 3];
            let mut ok = true;
            for (c, slot) in p.iter_mut().enumerate() {
                match index(3 * t + c as u64)
                    .and_then(|i| crate::dxr::title_bytes(vertex_buffer + i * vertex_stride, size))
                    .and_then(|b| decode_position(vertex_format, &b))
                {
                    Some(v) => {
                        let v = match m {
                            Some(m) => std::array::from_fn(|r| m[4 * r] * v[0] + m[4 * r + 1] * v[1] + m[4 * r + 2] * v[2] + m[4 * r + 3]),
                            None => v,
                        };
                        *slot = v.map(f32::to_bits);
                    }
                    None => ok = false,
                }
            }
            if !ok {
                *skipped += 1;
                break;
            }
            let mut key = p;
            key.sort_unstable();
            out.insert(key, (gi as u32, t as u32, p));
        }
    }
    out
}

/// The probe's text for the sampled bottom levels and their builds'
/// geometries (empty when none had readable inputs).
pub(crate) fn probe(mem: &impl Memory, sampled: &[(u64, Vec<Geometry>)]) -> String {
    let (mut levels, mut lone, mut paired, mut matched, mut skipped) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut d13_index, mut d13_none, mut d14_none, mut d12_geometry) = (0u64, 0u64, 0u64, 0u64);
    let mut orders: BTreeMap<[u8; 3], u64> = BTreeMap::new();
    let mut examples = Vec::new();
    let (mut close, mut first_miss) = (0u64, None::<String>);
    for (blas, geometries) in sampled {
        let input = inputs(geometries, &mut skipped);
        if input.is_empty() {
            continue;
        }
        // Only a built structure (version 6, not still packed: B-0192).
        let mut h = [0u32];
        if !mem.read(*blas, &mut h) || h[0] & 0xffff != 6 || (h[0] >> 16) & 0x100 != 0 {
            continue;
        }
        let Ok(records) = mirror::linear_records(mem, *blas) else { continue };
        levels += 1;
        for p in records.iter().filter(|&&p| p & 7 == 0) {
            let mut w = [0u32; 16];
            if !mem.read(mirror::node_address(*blas, *p), &mut w) {
                continue;
            }
            if w[12] & 0x80 != 0 {
                paired += 1;
                continue;
            }
            if w[15] & 0xffff != 9 {
                continue;
            }
            lone += 1;
            let slots: [[u32; 3]; 3] = std::array::from_fn(|s| std::array::from_fn(|c| w[3 * s + c]));
            let mut key = slots;
            key.sort_unstable();
            // By position; else by dword 13 (the triangle's index), within
            // 1e-3, in any geometry (B-0190: none matched by position).
            let found = input.get(&key).copied().or_else(|| {
                let near = |a: [u32; 3], b: [u32; 3]| (0..3).all(|c| (f32::from_bits(a[c]) - f32::from_bits(b[c])).abs() <= 1e-3 * (1.0 + f32::from_bits(b[c]).abs()));
                input.values().find(|v| v.1 == w[13] && slots.iter().all(|s| v.2.iter().any(|g| near(*s, *g)))).copied().inspect(|_| close += 1)
            });
            let Some((gi, t, given)) = found else {
                if first_miss.is_none() {
                    let f = |p: [[u32; 3]; 3]| p.map(|v| v.map(f32::from_bits));
                    let all: Vec<f32> = w[..12].iter().map(|x| f32::from_bits(*x)).collect();
                    // The bottom level's bounds (header dwords 4-9), and per
                    // geometry: triangles, formats, transform, its triangle of
                    // the leaf's index, as read and relative to the bounds.
                    let mut hb = [0u32; 6];
                    let bounds: Option<[f32; 6]> = mem.read(*blas + 16, &mut hb).then(|| hb.map(f32::from_bits));
                    let per: Vec<String> = geometries
                        .iter()
                        .enumerate()
                        .take(6)
                        .map(|(gi, g)| {
                            let (n, vf, ix, tr) = match *g {
                                Geometry::Triangles { index_format, vertex_format, indices, vertices, transform, .. } => {
                                    (if index_format == 0 { vertices } else { indices } / 3, vertex_format, index_format, transform != 0)
                                }
                                Geometry::Boxes { count, .. } => (count as u32, 0, 0, false),
                            };
                            let p = input.values().find(|v| v.0 == gi as u32 && v.1 == w[13]).map(|v| f(v.2));
                            let rel = p.zip(bounds).map(|(p, b)| p.map(|v| std::array::from_fn::<f32, 3, _>(|c| (v[c] - b[c]) / (b[c + 3] - b[c]).max(1e-30))));
                            format!("g{gi} n={n} fmt={vf}/{ix}{} tri {p:?} rel {rel:?}", if tr { " T" } else { "" })
                        })
                        .collect();
                    first_miss = Some(format!("leaf dwords 0-11 {all:?}, 12-15 {:x?}; bounds {bounds:?}; {}", &w[12..16], per.join("; ")));
                }
                continue;
            };
            matched += 1;
            let order: [u8; 3] = std::array::from_fn(|s| given.iter().position(|v| (0..3).all(|c| (f32::from_bits(v[c]) - f32::from_bits(slots[s][c])).abs() <= 1e-3 * (1.0 + f32::from_bits(v[c]).abs()))).unwrap_or(9) as u8);
            *orders.entry(order).or_default() += 1;
            d13_index += u64::from(w[13] == t);
            d13_none += u64::from(w[13] == u32::MAX);
            d14_none += u64::from(w[14] == u32::MAX);
            d12_geometry += u64::from(w[12] == gi);
            if examples.len() < 4 {
                let flags = match geometries[gi as usize] {
                    Geometry::Triangles { flags, .. } | Geometry::Boxes { flags, .. } => flags,
                };
                examples.push(format!("{:#x}/{gi}/{flags:#x}/{t}", w[12]));
            }
        }
    }
    if levels == 0 {
        return String::new();
    }
    let orders: Vec<String> = orders.iter().map(|(o, n)| format!("{o:?}:{n}")).collect();
    format!(
        "leaf probe: {levels} bottom levels with readable inputs ({skipped} geometries skipped), lone leaves {lone} (paired {paired}), \
         matched to an input triangle {matched} ({close} of them only within 1e-3 by dword 13); slot order (input vertex in slots 0-2) [{}]; dword 13 = its index {d13_index} (-1 {d13_none}), \
         dword 14 = -1 {d14_none}, dword 12 = the geometry's index {d12_geometry}; examples (dword 12/geometry/flags/index) [{}]; first not matched: {}; geometries by vertex/index format/transform [{}]",
        orders.join(" "),
        examples.join(" "),
        first_miss.unwrap_or_else(|| "none".into()),
        formats(sampled),
    )
}

#[cfg(test)]
mod tests {
    use super::super::mirror::tests::Image;
    use super::*;

    /// Three lone leaves of a bottom level whose build read a vertex buffer
    /// in (this process's) memory: the probe finds each one's triangle, its
    /// slot order, dword 13 = its index, dword 14 = -1.
    #[test]
    fn lone_leaves_are_found_in_their_builds_inputs() {
        let vertices: Vec<f32> = (0..27).map(|k| k as f32 * 0.5 + 1.0).collect();
        let g = Geometry::Triangles {
            flags: 1,
            transform: 0,
            index_format: 0,
            vertex_format: R32G32B32_FLOAT,
            indices: 0,
            vertices: 9,
            index_buffer: 0,
            vertex_buffer: vertices.as_ptr() as u64,
            vertex_stride: 12,
        };
        let blas = 0x1_0000u64;
        let mut m = Image::default();
        let mut header = [0u32; 16];
        header[0] = 6;
        header[3] = 3;
        header[12] = 1 << 3;
        header[13] = 64;
        m.put(blas, &header);
        for t in 0..3usize {
            let mut w = [0u32; 16];
            for s in 0..3 {
                for c in 0..3 {
                    w[3 * s + c] = vertices[9 * t + 3 * s + c].to_bits();
                }
            }
            w[12] = 0x0042_0000;
            w[13] = t as u32;
            w[14] = u32::MAX;
            w[15] = 9;
            m.put(blas + 64 * (1 + t as u64), &w);
        }
        let text = probe(&m, &[(blas, vec![g])]);
        assert!(text.contains("lone leaves 3 (paired 0), matched to an input triangle 3"), "{text}");
        assert!(text.contains("[[0, 1, 2]:3]") && text.contains("dword 13 = its index 3 (-1 0), dword 14 = -1 3"), "{text}");
        assert!(text.contains("0x420000/0/0x1/0"), "{text}");
        drop(vertices);
    }
}
