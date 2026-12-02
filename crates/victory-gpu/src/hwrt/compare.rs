//! `VICTORY_HWRT_COMPARE=<rays>` (RT-1 of native ray tracing): the host's
//! structures against the title's own, ray by ray, in real frames.
//!
//! It rides on the check line's samples (`crate::hwrt::check`; the switch
//! turns sampling on too, and needs `VICTORY_HWRT=1` for the host side):
//!
//! 1. When a sample's copy of the guest structures is read, up to `<rays>`
//!    rays are aimed at random points of random triangles of up to
//!    [`TARGETS`] of its instances (whole bottom levels the copy holds),
//!    from random directions, and each is walked through the copy as the
//!    title walks: the instance's own transform and the node test
//!    (`mirror::walk_instance`), its closest hit or none.
//! 2. At the next host build of that top level (`crate::hwrt::host`), on
//!    the same list after it, a ray-query pass traces the same rays through
//!    the host TLAS and keeps, for each, the closest candidate of its
//!    target instance (found by its description's index, host contribution
//!    bits 1-23: the builder orders the guest's slots itself). A target whose
//!    description no longer
//!    names the same bottom level and transform is dropped.
//! 3. [`WAIT`] frames later one line "hwrt compare": rays that agree (both
//!    miss, or the same triangle pointer, the same facing, distance and
//!    barycentrics within 1e-3), that fall within 2e-3 of an edge (either
//!    side may win), that differ (with the first), for static and moving
//!    instances apart (a moving one may have moved between the copy and the
//!    pass).

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

use super::mirror::{self, InstanceHit, Memory};

/// Rays a sample at most, from `VICTORY_HWRT_COMPARE` (0: off).
pub(crate) fn rays() -> usize {
    static RAYS: OnceLock<usize> = OnceLock::new();
    *RAYS.get_or_init(|| parse(std::env::var("VICTORY_HWRT_COMPARE").ok().as_deref()))
}

fn parse(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("" | "0") => 0,
        Some(v) => v.parse::<usize>().map_or(256, |n| n.clamp(16, 1 << 16)),
    }
}

/// Instances a sample aims at, at most.
pub(crate) const TARGETS: usize = 8;
/// Frames between the pass and its reading.
pub(crate) const WAIT: u64 = 12;
/// Within this of an edge (in barycentrics) either triangle may win.
const EDGE: f32 = 2e-3;
const CLOSE: f32 = 1e-3;

/// One ray of a comparison, in world space, at the instance in `slot` of
/// the copy, whose description is `desc` (node dword 28, when it holds that
/// description).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Ray {
    pub(crate) origin: [f32; 3],
    pub(crate) direction: [f32; 3],
    pub(crate) slot: u32,
    pub(crate) desc: u32,
    /// What the slot named when the rays were made: its bottom level and
    /// the description's transform (dwords 0-11).
    pub(crate) blas: u64,
    pub(crate) transform: [u32; 12],
    pub(crate) fixed: bool,
    /// v3 (`VICTORY_HWRT_LEAVES`): the node its instance's host BLAS starts
    /// at (the bottom level's header dword 13 / 64); 0 for v2.
    pub(crate) first: u32,
    /// The title's walk of it.
    pub(crate) expected: Option<InstanceHit>,
}

/// A small generator of numbers in [0, 1).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn apply(m: &[f32; 12], v: [f32; 3], w: f32) -> [f32; 3] {
    std::array::from_fn(|r| m[4 * r] * v[0] + m[4 * r + 1] * v[1] + m[4 * r + 2] * v[2] + w * m[4 * r + 3])
}

/// v3: the node a bottom level's host BLAS starts at, its header's dword 13
/// / 64 (0 when it does not read).
fn leaves_first(mem: &impl Memory, blas: u64) -> u32 {
    let mut w = [0u32];
    if mem.read(blas + mirror::ELEMENTS_AT, &mut w) { w[0] / 64 } else { 0 }
}

/// The description of instance node `i` of `tlas`: the one its dword 28
/// names when that one's bottom level and transform it holds (the title's
/// builder orders its nodes and splits instances itself), else the one of
/// its slot when that one is its; none else.
pub(crate) fn desc_of(mem: &impl Memory, tlas: &mirror::Tlas, descs: &[super::check::Desc], i: &mirror::Instance) -> Option<usize> {
    let holds = |k: usize| descs.get(k).is_some_and(|d| d.blas == i.blas && d.transform[..] == i.words[..12]);
    let mut tail = [0u32];
    let node = tlas.address + u64::from(tlas.elements) + mirror::INSTANCE_BYTES * u64::from(i.slot);
    if mem.read(node + 112, &mut tail) && holds(tail[0] as usize) {
        return Some(tail[0] as usize);
    }
    holds(i.slot as usize).then_some(i.slot as usize)
}

/// The rays of a sample: aimed at up to [`TARGETS`] instances of `tlas`
/// whose whole bottom level (from its header's root) is in `mem` and whose
/// description is known ([`desc_of`]), `want` rays at most, with the
/// title's walk of each. `seed` varies the rays between samples.
pub(crate) fn make_rays(mem: &impl Memory, tlas: &mirror::Tlas, descs: &[super::check::Desc], want: usize, seed: u64) -> Vec<Ray> {
    let targets: Vec<&mirror::Instance> = tlas
        .instances
        .iter()
        .filter(|i| {
            i.mask != 0
                && i.root.is_some()
                && mirror::header_root(mem, i.blas).ok().flatten() == i.root
                && desc_of(mem, tlas, descs, i).is_some()
        })
        .collect();
    if targets.is_empty() || want == 0 {
        return Vec::new();
    }
    let mut rng = Lcg(seed ^ 0x5157_2bd1_0000_0001);
    // Spread over the targets: every k-th.
    let step = targets.len().div_ceil(TARGETS);
    let chosen: Vec<&mirror::Instance> = targets.iter().step_by(step.max(1)).copied().take(TARGETS).collect();
    let per = want.div_ceil(chosen.len());
    let mut out = Vec::new();
    for i in chosen {
        let Some(desc) = desc_of(mem, tlas, descs, i) else { continue };
        let Some(root) = i.root else { continue };
        let Ok(b) = mirror::read_blas(mem, i.blas, root) else { continue };
        let Some(o2w) = mirror::object_to_world(&i.world_to_object) else { continue };
        if b.vertices.is_empty() {
            continue;
        }
        for _ in 0..per {
            let tri = b.vertices[(rng.next() * b.vertices.len() as f32) as usize % b.vertices.len()];
            let (mut u, mut v) = (rng.next(), rng.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let p: [f32; 3] = std::array::from_fn(|c| tri[0][c] + u * (tri[1][c] - tri[0][c]) + v * (tri[2][c] - tri[0][c]));
            let at = apply(&o2w, p, 1.0);
            // A direction on the sphere.
            let d = loop {
                let d = [2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0];
                let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if (0.2..=1.0).contains(&n) {
                    break d.map(|x| x / n);
                }
            };
            // From well outside the triangle.
            let size = (0..3).map(|c| (tri[1][c] - tri[0][c]).abs() + (tri[2][c] - tri[0][c]).abs()).sum::<f32>();
            let back = 1.0 + 4.0 * size;
            let origin = std::array::from_fn(|c| at[c] - d[c] * back);
            let Ok(expected) = mirror::walk_instance(mem, i, origin, d, f32::INFINITY, 0) else { continue };
            out.push(Ray {
                origin,
                direction: d,
                slot: i.slot,
                desc: desc as u32,
                blas: i.blas,
                transform: descs[desc].transform,
                fixed: i.fixed,
                first: if super::leaves_on() { leaves_first(mem, i.blas) } else { 0 },
                expected,
            });
            if out.len() == want {
                return out;
            }
        }
    }
    out
}

/// The host's closest candidate of a ray's instance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HostHit {
    pub(crate) t: f32,
    pub(crate) u: f32,
    pub(crate) v: f32,
    pub(crate) front: bool,
    pub(crate) primitive: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Agree,
    NearEdge,
    Differ,
}

fn near_edge(i: f32, j: f32) -> bool {
    i < EDGE || j < EDGE || 1.0 - i - j < EDGE
}

/// One ray: the title's walk against the host's candidate.
/// `first`: the node the ray's host BLAS starts at (v3; 0 for v2).
pub(crate) fn judge(first: u32, expected: Option<&InstanceHit>, host: Option<&HostHit>) -> Verdict {
    if expected.is_some_and(|h| near_edge(h.i, h.j)) || host.is_some_and(|h| near_edge(h.u, h.v)) {
        return Verdict::NearEdge;
    }
    match (expected, host) {
        (None, None) => Verdict::Agree,
        (Some(e), Some(h)) => {
            let same = e.triangle == mirror::leaf_pointer(first, h.primitive)
                && e.front == h.front
                && (e.t - h.t).abs() <= CLOSE * e.t.abs().max(1.0)
                && (e.i - h.u).abs() <= CLOSE
                && (e.j - h.v).abs() <= CLOSE;
            if same { Verdict::Agree } else { Verdict::Differ }
        }
        _ => Verdict::Differ,
    }
}

/// The host hit of ray `k` of the pass's output (8 dwords a ray).
pub(crate) fn host_hit(out: &[u32], k: usize) -> Option<HostHit> {
    let r = &out[8 * k..8 * k + 8];
    (r[5] != 0).then(|| HostHit {
        t: f32::from_bits(r[0]),
        u: f32::from_bits(r[1]),
        v: f32::from_bits(r[2]),
        front: r[3] != 0,
        primitive: r[4],
    })
}

/// The rays as the pass reads them: origin and description index (bits),
/// direction and 0.
pub(crate) fn ray_bytes(rays: &[Ray]) -> Vec<u8> {
    rays.iter()
        .flat_map(|r| {
            [r.origin[0], r.origin[1], r.origin[2], f32::from_bits(r.desc), r.direction[0], r.direction[1], r.direction[2], 0.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
        })
        .collect()
}

/// The line of a pass's output for `rays` (`dropped`: rays left out because
/// their slot changed).
pub(crate) fn line(frame: u64, tlas: u64, rays: &[Ray], out: &[u32], dropped: usize) -> String {
    let (mut agree, mut near, mut differ, mut hits) = ([0usize; 2], [0usize; 2], [0usize; 2], 0usize);
    let mut first = None;
    let mut slots = std::collections::BTreeSet::new();
    for (k, r) in rays.iter().enumerate() {
        let host = host_hit(out, k);
        let side = usize::from(!r.fixed);
        slots.insert(r.slot);
        hits += usize::from(r.expected.is_some());
        match judge(r.first, r.expected.as_ref(), host.as_ref()) {
            Verdict::Agree => agree[side] += 1,
            Verdict::NearEdge => near[side] += 1,
            Verdict::Differ => {
                differ[side] += 1;
                first.get_or_insert_with(|| format!("slot {} {:?} along {:?}: title {:?}, host {:?}", r.slot, r.origin, r.direction, r.expected, host));
            }
        }
    }
    let n = rays.len();
    format!(
        "hwrt compare: frame {frame} TLAS {tlas:#x}: {n} rays at {} instances ({hits} hit in the title's walk), {dropped} dropped (slot changed); \
         static: agree {}, near an edge {}, differ {}; moving: agree {}, near an edge {}, differ {}; verdict: {}{}",
        slots.len(),
        agree[0],
        near[0],
        differ[0],
        agree[1],
        near[1],
        differ[1],
        // Moving instances may have moved since the copy: they count only
        // when no static one was aimed at.
        if n > 0 && differ[0] == 0 && (agree[0] + near[0] > 0 || differ[1] == 0) { "agrees" } else { "differs" },
        first.map(|f| format!(" (first: {f})")).unwrap_or_default(),
    )
}

/// The pass: every ray through the host TLAS, the closest candidate of its
/// slot's instance (non-opaque triangles; nothing is committed).
pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), UAV(u0)"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float4> rays : register(t1);
RWStructuredBuffer<uint4> hits : register(u0);
cbuffer C : register(b0) { uint count; };

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) {
        return;
    }
    float4 a = rays[2 * id.x];
    float4 b = rays[2 * id.x + 1];
    uint desc = asuint(a.w);
    RayDesc r;
    r.Origin = a.xyz;
    r.TMin = 0.0;
    r.Direction = b.xyz;
    r.TMax = 1e30;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, r);
    float best = 1e30;
    float2 bary = float2(0, 0);
    uint front = 0;
    uint prim = 0;
    uint found = 0;
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && (q.CandidateInstanceContributionToHitGroupIndex() >> 1) == desc) {
            float t = q.CandidateTriangleRayT();
            if (t >= 0.0 && t < best) {
                best = t;
                bary = q.CandidateTriangleBarycentrics();
                front = q.CandidateTriangleFrontFace() ? 1 : 0;
                prim = q.CandidatePrimitiveIndex();
                found = 1;
            }
        }
    }
    hits[2 * id.x] = uint4(asuint(best), asuint(bary.x), asuint(bary.y), front);
    hits[2 * id.x + 1] = uint4(prim, found, 0, 0);
}
"#;

/// The pass's root signature and pipeline (DXC, `cs_6_5`).
pub(crate) struct Pass {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let code = crate::hlsl::dxc_compile_for("hwrt compare", SOURCE, "main", "cs_6_5")?;
    // SAFETY: the compiled code's own bytes; the root signature is inside it.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        Ok(Pass { root, pso })
    }
}

/// Records the pass: `n` rays at GPU address `rays`, through the TLAS at
/// `tlas`, into `hits` (in unordered access, 32 bytes a ray).
///
/// # Safety
///
/// An open list; live buffers of those sizes; the TLAS built before.
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, pass: &Pass, n: u32, tlas: u64, rays: u64, hits: u64) {
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRoot32BitConstants(0, 1, (&raw const n).cast(), 0);
        list.SetComputeRootShaderResourceView(1, tlas);
        list.SetComputeRootShaderResourceView(2, rays);
        list.SetComputeRootUnorderedAccessView(3, hits);
        list.Dispatch(n.div_ceil(64), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror::tests::{ELEMENTS, TLAS, scene};
    use super::*;

    #[test]
    fn the_switch_is_a_ray_count() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some(" 512 ")), 512);
        assert_eq!(parse(Some("4")), 16);
        assert_eq!(parse(Some("yes")), 256);
    }

    /// The scene's descriptions (what its instance nodes hold).
    fn descs() -> Vec<super::super::check::Desc> {
        let m = scene();
        let t = mirror::read_tlas(&m, TLAS).unwrap();
        t.instances
            .iter()
            .map(|i| super::super::check::Desc {
                transform: std::array::from_fn(|k| i.words[k]),
                id: i.words[12] & 0x00ff_ffff,
                mask: i.mask,
                contribution: i.contribution,
                flags: i.flags,
                blas: i.blas,
            })
            .collect()
    }

    #[test]
    fn rays_are_aimed_at_whole_instances_and_mostly_hit_them() {
        let m = scene();
        let t = mirror::read_tlas(&m, TLAS).unwrap();
        let rays = make_rays(&m, &t, &descs(), 300, 77);
        assert_eq!(rays.len(), 300);
        // The subtree instance (slot 3) and the one without a root (4) are
        // not aimed at.
        let slots: std::collections::BTreeSet<u32> = rays.iter().map(|r| r.slot).collect();
        assert_eq!(slots.into_iter().collect::<Vec<_>>(), [0, 1, 2]);
        let hits = rays.iter().filter(|r| r.expected.is_some()).count();
        assert!(hits > 250, "{hits}");
        // Another seed, other rays.
        assert_ne!(make_rays(&m, &t, &descs(), 300, 78)[0].origin, rays[0].origin);
        // The scene's nodes are in their descriptions' order.
        assert!(rays.iter().all(|r| r.desc == r.slot));
        let _ = ELEMENTS;
    }

    /// Nodes in another order than the descriptions, each naming its own in
    /// dword 28 (as the title's builder writes them): a ray's description
    /// is the one its node names, not its slot's.
    #[test]
    fn a_ray_names_the_description_its_node_names() {
        let mut m = scene();
        let d = descs();
        // Node 0 holds description 2, node 1 description 0, node 2 description 1.
        let reordered = vec![d[1], d[2], d[0], d[3], d[4]];
        for (slot, desc) in [(0u64, 2u32), (1, 0), (2, 1), (3, 3), (4, 4)] {
            m.put(TLAS + u64::from(ELEMENTS) + 128 * slot + 112, &[desc]);
        }
        let t = mirror::read_tlas(&m, TLAS).unwrap();
        let rays = make_rays(&m, &t, &reordered, 300, 77);
        assert_eq!(rays.len(), 300);
        let pairs: std::collections::BTreeSet<(u32, u32)> = rays.iter().map(|r| (r.slot, r.desc)).collect();
        assert_eq!(pairs.into_iter().collect::<Vec<_>>(), [(0, 2), (1, 0), (2, 1)]);
        assert!(rays.iter().all(|r| reordered[r.desc as usize].transform == r.transform && reordered[r.desc as usize].blas == r.blas));
        // A dword 28 that names a description the node does not hold: its slot's.
        m.put(TLAS + u64::from(ELEMENTS) + 112, &[1]);
        let t = mirror::read_tlas(&m, TLAS).unwrap();
        assert_eq!(desc_of(&m, &t, &d, &t.instances[0]), Some(0));
        assert_eq!(desc_of(&m, &t, &reordered, &t.instances[0]), None);
    }

    #[test]
    fn a_ray_agrees_differs_or_falls_near_an_edge() {
        let e = InstanceHit { t: 10.0, triangle: 4 << 3 | 1, i: 0.3, j: 0.3, front: true };
        let h = HostHit { t: 10.000_5, u: 0.300_2, v: 0.299_9, front: true, primitive: 9 };
        assert_eq!(judge(0, Some(&e), Some(&h)), Verdict::Agree);
        assert_eq!(judge(0, None, None), Verdict::Agree);
        assert_eq!(judge(0, Some(&e), None), Verdict::Differ);
        assert_eq!(judge(0, Some(&e), Some(&HostHit { primitive: 8, ..h })), Verdict::Differ);
        assert_eq!(judge(0, Some(&e), Some(&HostHit { front: false, ..h })), Verdict::Differ);
        assert_eq!(judge(0, Some(&e), Some(&HostHit { t: 10.1, ..h })), Verdict::Differ);
        let edge = InstanceHit { i: 0.999, j: 0.0005, ..e };
        assert_eq!(judge(0, Some(&edge), None), Verdict::NearEdge);
        // The output's layout and the line.
        let rays = vec![Ray { origin: [0.0; 3], direction: [0.0, 0.0, 1.0], slot: 2, desc: 2, blas: 0x2_0000, transform: [0; 12], fixed: true, first: 0, expected: Some(e) }];
        let out = [10.0f32.to_bits(), 0.3f32.to_bits(), 0.3f32.to_bits(), 1, 9, 1, 0, 0];
        assert_eq!(host_hit(&out, 0), Some(HostHit { t: 10.0, u: 0.3, v: 0.3, front: true, primitive: 9 }));
        let text = line(5, 0x4_0000, &rays, &out, 0);
        assert!(text.contains("static: agree 1, near an edge 0, differ 0") && text.ends_with("verdict: agrees"), "{text}");
        assert_eq!(ray_bytes(&rays).len(), 32);
    }
}
