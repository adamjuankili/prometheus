//! With `VICTORY_HWRT_SHAPES=1` (EXP-0115): the bounds of every host BLAS as
//! the decode pass wrote it, and once a window a census of the instances of
//! the biggest top level: how far each reaches in the world, how much their
//! boxes overlap, and the biggest ones.
//!
//! After a bottom level's decode, a small pass of ours reduces the decoded
//! (cleaned) vertices to their box, into an entry of a buffer the PC reads
//! (per guest bottom level; entries reused round). At a valid top level's
//! build, at most once every `VICTORY_HWRT_STATS_FRAMES` frames and on one
//! at least 80 % as big as the biggest seen, its visible instances' world
//! boxes (each BLAS box under its instance's transform) give one line "hwrt
//! instances": instances, those with a box known, the union's extent, the sum
//! of their boxes' surface areas over the union's (1: no overlap; a BVH over
//! heavily overlapping boxes is slow), how many reach past 50, 200 and
//! 1000 m, and the three biggest.

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

/// Entries of BLAS boxes (24 bytes each: min xyz, max xyz as ordered keys).
const ENTRIES: u32 = 32768;
const ENTRY_BYTES: u64 = 24;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint count; uint entry; uint reset; };
ByteAddressBuffer vertices : register(t0);
RWByteAddressBuffer bounds : register(u0);
groupshared uint g[6];

// A float as a key whose unsigned order is the float's order.
uint key(float f) {
    uint u = asuint(f);
    return (u & 0x80000000) != 0 ? ~u : (u | 0x80000000);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    if (reset != 0) {
        if (id.x < 3) {
            bounds.Store(entry * 24 + 4 * id.x, 0xffffffff);
            bounds.Store(entry * 24 + 12 + 4 * id.x, 0);
        }
        return;
    }
    if (gi < 3) {
        g[gi] = 0xffffffff;
        g[3 + gi] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (id.x < count) {
        uint at = id.x * 36;
        for (uint v = 0; v < 3; v++) {
            float3 p = asfloat(vertices.Load3(at + 12 * v));
            if (all(abs(p) < 1e30)) {
                uint o;
                InterlockedMin(g[0], key(p.x), o);
                InterlockedMin(g[1], key(p.y), o);
                InterlockedMin(g[2], key(p.z), o);
                InterlockedMax(g[3], key(p.x), o);
                InterlockedMax(g[4], key(p.y), o);
                InterlockedMax(g[5], key(p.z), o);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < 3) {
        uint o;
        bounds.InterlockedMin(entry * 24 + 4 * gi, g[gi], o);
        bounds.InterlockedMax(entry * 24 + 12 + 4 * gi, g[3 + gi], o);
    }
}
"#;

/// The float of an ordered key ([`SOURCE`]'s `key`). Pure, for testing.
fn unkey(k: u32) -> f32 {
    f32::from_bits(if k & 0x8000_0000 != 0 { k & 0x7fff_ffff } else { !k })
}

struct Spans {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    buffer: ID3D12Resource,
    gpu: u64,
    data: usize,
    /// Entry by guest bottom level, and the next entry to give.
    entries: HashMap<u64, u32>,
    next: u32,
    /// The frame of the last census, and the biggest top level seen.
    last: Option<u64>,
    biggest: u32,
}

// SAFETY: free-threaded objects and a mapping read under the mutex.
unsafe impl Send for Spans {}

static SPANS: Mutex<Option<Option<Spans>>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Spans) -> R) -> Option<R> {
    let mut guard = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(|| {
            let host = crate::host::host()?;
            let code = crate::hlsl::compile_compute("hwrt spans", SOURCE).map_err(|e| tracing::warn!(error = %e, "hwrt spans: the bounds pass does not compile")).ok()?;
            // SAFETY: the compiled code's own bytes; the root signature is inside it.
            let (root, pso) = unsafe {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
                let pso: ID3D12PipelineState = host
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .ok()?;
                (root, pso)
            };
            let bytes = u64::from(ENTRIES) * ENTRY_BYTES;
            let (buffer, data) = host.mapped_card_buffer(bytes, true).or_else(|| host.shared_buffer_own(bytes))?;
            // SAFETY: a fresh mapping of that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Spans { root, pso, buffer, gpu, data: data as usize, entries: HashMap::new(), next: 0, last: None, biggest: 0 })
        })
        .as_mut()
        .map(f)
}

/// After the decode of guest bottom level `dest` on `list`: its box from the
/// `primitives` host primitives at card address `vertices` (readable as a
/// shader resource now).
pub(crate) fn after_decode(list: &crate::host::HostList, dest: u64, vertices: u64, primitives: u32) {
    if !super::shapes::on() || primitives == 0 {
        return;
    }
    let Some((root, pso, buffer, gpu, entry)) = with(|s| {
        let entry = match s.entries.get(&dest) {
            Some(&e) => e,
            None => {
                let e = s.next;
                s.next = (s.next + 1) % ENTRIES;
                s.entries.retain(|_, v| *v != e);
                s.entries.insert(dest, e);
                e
            }
        };
        (s.root.clone(), s.pso.clone(), s.buffer.clone(), s.gpu, entry)
    }) else {
        return;
    };
    // SAFETY: an open list; live buffers (the bounds buffer kept below); the
    // vertices of `primitives` primitives at `vertices`.
    unsafe {
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pso);
        list.list.SetComputeRootShaderResourceView(1, vertices);
        list.list.SetComputeRootUnorderedAccessView(2, gpu);
        let reset = [0u32, entry, 1];
        list.list.SetComputeRoot32BitConstants(0, 3, reset.as_ptr().cast(), 0);
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[uav_barrier()]);
        let run = [primitives, entry, 0];
        list.list.SetComputeRoot32BitConstants(0, 3, run.as_ptr().cast(), 0);
        list.list.Dispatch(primitives.div_ceil(64), 1, 1);
        list.list.ResourceBarrier(&[uav_barrier()]);
    }
    list.keep(&buffer);
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// A box: min, max.
type Aabb = ([f32; 3], [f32; 3]);

/// The world box of object box `b` under the 3x4 row-major transform `m`.
/// Pure, for testing.
fn world_box(m: &[f32; 12], b: &Aabb) -> Aabb {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for corner in 0..8 {
        let p = [
            if corner & 1 == 0 { b.0[0] } else { b.1[0] },
            if corner & 2 == 0 { b.0[1] } else { b.1[1] },
            if corner & 4 == 0 { b.0[2] } else { b.1[2] },
        ];
        for r in 0..3 {
            let w = m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3];
            lo[r] = lo[r].min(w);
            hi[r] = hi[r].max(w);
        }
    }
    (lo, hi)
}

fn area(b: &Aabb) -> f64 {
    let d: Vec<f64> = (0..3).map(|k| f64::from((b.1[k] - b.0[k]).max(0.0))).collect();
    2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
}

fn extent(b: &Aabb) -> f32 {
    (0..3).map(|k| b.1[k] - b.0[k]).fold(0.0, f32::max)
}

/// The census text of instances given as (guest BLAS, world box). Pure.
fn census(boxes: &[(u64, Aabb)], instances: usize) -> String {
    if boxes.is_empty() {
        return format!("hwrt instances: {instances} instances, no box known yet");
    }
    let mut union: Aabb = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let mut sum = 0.0;
    for (_, b) in boxes {
        for k in 0..3 {
            union.0[k] = union.0[k].min(b.0[k]);
            union.1[k] = union.1[k].max(b.1[k]);
        }
        sum += area(b);
    }
    let over = |m: f32| boxes.iter().filter(|(_, b)| extent(b) > m).count();
    let mut big: Vec<&(u64, Aabb)> = boxes.iter().collect();
    big.sort_by(|a, b| extent(&b.1).total_cmp(&extent(&a.1)));
    let top: Vec<String> = big.iter().take(3).map(|(blas, b)| format!("{blas:#x} {:.0} m", extent(b))).collect();
    format!(
        "hwrt instances: {instances} instances, {} with a box known; the union {:.0} x {:.0} x {:.0} m; the boxes' surface over the union's {:.1}; reaching past 50 m {}, 200 m {}, 1000 m {}; the biggest {}",
        boxes.len(),
        union.1[0] - union.0[0],
        union.1[1] - union.0[1],
        union.1[2] - union.0[2],
        sum / area(&union).max(1e-6),
        over(50.0),
        over(200.0),
        over(1000.0),
        top.join(", "),
    )
}

/// At a valid top level's build from `descs`: the census line, when due.
pub(crate) fn after_top(descs: &[super::check::Desc], frame: u64) {
    if !super::shapes::on() {
        return;
    }
    let n = descs.iter().filter(|d| d.blas != 0 && d.mask != 0).count() as u32;
    let text = with(|s| {
        s.biggest = s.biggest.max(n);
        let due = s.last.is_none_or(|l| frame >= l + super::stats::every());
        if !due || u64::from(n) * 5 < u64::from(s.biggest) * 4 {
            return None;
        }
        s.last = Some(frame);
        let read = |e: u32| -> Option<Aabb> {
            let mut k = [0u32; 6];
            // SAFETY: the mapping holds ENTRIES entries of six dwords; the
            // card wrote them frames ago (or writes them now: a box a frame off).
            unsafe {
                let p = (s.data as *const u32).add(6 * e as usize);
                for (i, v) in k.iter_mut().enumerate() {
                    *v = p.add(i).read_volatile();
                }
            }
            let lo = [unkey(k[0]), unkey(k[1]), unkey(k[2])];
            let hi = [unkey(k[3]), unkey(k[4]), unkey(k[5])];
            ((0..3).all(|i| lo[i].is_finite() && hi[i].is_finite() && lo[i] <= hi[i])).then_some((lo, hi))
        };
        let boxes: Vec<(u64, Aabb)> = descs
            .iter()
            .filter(|d| d.blas != 0 && d.mask != 0)
            .filter_map(|d| {
                let b = read(*s.entries.get(&d.blas)?)?;
                let m: [f32; 12] = std::array::from_fn(|i| f32::from_bits(d.transform[i]));
                Some((d.blas, world_box(&m, &b)))
            })
            .collect();
        Some(census(&boxes, n as usize))
    })
    .flatten();
    if let Some(t) = text {
        tracing::warn!(target: "hwrt", "{t}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_keep_the_floats_order() {
        let key = |f: f32| {
            let u = f.to_bits();
            if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 }
        };
        let v = [-1e6f32, -2.5, -0.0, 0.0, 1e-3, 3.0, 1e6];
        for w in v.windows(2) {
            assert!(key(w[0]) <= key(w[1]), "{w:?}");
        }
        for f in v {
            assert_eq!(unkey(key(f)), f);
        }
    }

    #[test]
    fn a_turned_box_grows_and_the_census_counts_overlap() {
        let id = [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let b = ([0.0, 0.0, 0.0], [2.0, 1.0, 1.0]);
        assert_eq!(world_box(&id, &b), ([10.0, 0.0, 0.0], [12.0, 1.0, 1.0]));
        let boxes = vec![(1u64, b), (2u64, b), (3u64, ([0.0, 0.0, 0.0], [2000.0, 1.0, 1.0]))];
        let t = census(&boxes, 3);
        assert!(t.contains("3 with a box known"), "{t}");
        assert!(t.contains("1000 m 1"), "{t}");
        assert!(t.contains("the biggest 0x3 2000 m"), "{t}");
    }

    #[test]
    fn the_pass_compiles() {
        if let Err(e) = crate::hlsl::compile_compute("hwrt spans test", SOURCE) {
            panic!("{e}");
        }
    }
}
