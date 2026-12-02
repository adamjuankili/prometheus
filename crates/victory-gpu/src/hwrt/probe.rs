//! `VICTORY_HWRT_PROBE=1` (or `=<width>x<height>`; EXP-0115): the bare cost
//! of tracing our structures, apart from the translated walkers, in several
//! variants side by side on the same rays in the same frame.
//!
//! Once a frame, right after the host builds its biggest valid top level
//! (one with at least 80 % of the previous frame's biggest instance count),
//! small compute passes of ours trace one ray per pixel of a 2560x1440 grid.
//! The rays leave one point, the median of the visible instances' positions
//! (near the camera in a top level built around it), in directions spread
//! evenly over the whole sphere. Each variant has its own two timestamps
//! (builder-time line: "probe ..."; they lie within "the host's mirror
//! work"):
//!
//! - opaque: the top level as built, `RAY_FLAG_FORCE_OPAQUE`, closest hit;
//! - candidates: the same top level with no flag, every non-opaque triangle
//!   candidate committed in the query's loop (the round trips a non-opaque
//!   structure costs, without the walkers' own work);
//! - first hit: `FORCE_OPAQUE` and `ACCEPT_FIRST_HIT_AND_END_SEARCH`
//!   (an occlusion ray's floor);
//! - cleaned: a top level of ours built from the same instances without
//!   those of mask 0 (the placeholders of instances not mirrored), traced as
//!   opaque; its build is timed apart ("probe cleaned build").
//!
//! Each pass writes two sums of its own (hits, and hit distance in metres up
//! to 1000) into a buffer the PC reads; nothing reaches the frame. One line
//! "hwrt probe" per window: probes, rays, instances (and those the cleaned
//! level kept), and per variant the share of rays that hit and their mean
//! distance (from inside closed geometry everything would hit within a
//! metre or two: then the times say little).

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::timing::Call;

/// The grid, from `VICTORY_HWRT_PROBE` (`None`: off).
pub(crate) fn size() -> Option<(u32, u32)> {
    static SIZE: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *SIZE.get_or_init(|| parse(std::env::var("VICTORY_HWRT_PROBE").ok().as_deref()))
}

fn parse(value: Option<&str>) -> Option<(u32, u32)> {
    match value.map(str::trim) {
        None | Some("" | "0") => None,
        Some("1") => Some((2560, 1440)),
        Some(v) => {
            let (w, h) = v.split_once(['x', 'X'])?;
            let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
            (w > 0 && h > 0 && w <= 8192 && h <= 8192).then_some((w, h))
        }
    }
}

/// Probes in flight whose sums are read this many frames later.
const LATE: u64 = 8;
/// Probe slots, reused round (each holds [`VARIANTS`] pairs of sums).
const SLOTS: usize = 32;
/// The traced variants: opaque, candidates, first hit, cleaned.
pub(crate) const VARIANTS: usize = 4;
const NAMES: [&str; VARIANTS] = ["opaque", "candidates", "first hit", "cleaned"];
/// The program each variant runs (cleaned runs the opaque one).
const PROGRAM: [usize; VARIANTS] = [0, 1, 2, 0];
const CALLS: [Call; VARIANTS] = [Call::ProbeOpaque, Call::ProbeCandidates, Call::ProbeFirst, Call::ProbeCleaned];

/// The pass; `VARIANT` 0 (opaque), 1 (candidates) or 2 (first hit) is
/// defined before it.
pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0)"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> sums : register(u0);
cbuffer C : register(b0) { float3 origin; uint width; uint height; uint slot; uint pad0; uint pad1; };

#if VARIANT == 0
#define FLAGS RAY_FLAG_FORCE_OPAQUE
#elif VARIANT == 1
#define FLAGS RAY_FLAG_NONE
#else
#define FLAGS (RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH)
#endif

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    bool inside = id.x < width && id.y < height;
    float u = (id.x + 0.5) / float(width);
    float v = (id.y + 0.5) / float(height);
    float phi = u * 6.28318531;
    float z = 1.0 - 2.0 * v;
    float s = sqrt(max(0.0, 1.0 - z * z));
    RayDesc r;
    r.Origin = origin;
    r.TMin = 0.0;
    r.Direction = float3(s * cos(phi), s * sin(phi), z);
    r.TMax = 1e30;
    uint hit = 0;
    uint dist = 0;
    if (inside) {
        RayQuery<FLAGS> q;
        q.TraceRayInline(scene, FLAGS, 0xff, r);
        while (q.Proceed()) {
#if VARIANT == 1
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                q.CommitNonOpaqueTriangleHit();
            }
#endif
        }
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            hit = 1;
            dist = (uint)min(q.CommittedRayT(), 1000.0);
        }
    }
    uint hits = WaveActiveSum(hit);
    uint dists = WaveActiveSum(dist);
    if (WaveIsFirstLane()) {
        InterlockedAdd(sums[2 * slot], hits);
        InterlockedAdd(sums[2 * slot + 1], dists);
    }
}
"#;

struct Program {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// What a probe recorded: frame, slot, rays, instances, instances kept by
/// the cleaned level (`None`: it was not built).
type Pending = (u64, usize, u64, u32, Option<u32>);

struct State {
    programs: Vec<Program>,
    sums: ID3D12Resource,
    gpu: u64,
    data: usize,
    next: usize,
    pending: VecDeque<Pending>,
    /// The cleaned top level's buffer and its size.
    cleaned: Option<(ID3D12Resource, u64)>,
    /// This frame's biggest valid top level so far (frame, instances), and
    /// the previous frame's.
    biggest: (u64, u32),
    before: u32,
    /// The frame probed last.
    last: u64,
    /// The window's sums: probes, rays, instances, kept, cleaned probes; per
    /// variant hits and metres.
    probes: u64,
    rays: u64,
    instances: u64,
    kept: u64,
    cleaned_probes: u64,
    hits: [u64; VARIANTS],
    metres: [u64; VARIANTS],
}

// SAFETY: D3D12 objects are free-threaded; the mapping is read and written
// under the mutex (the card adds to slots the CPU does not touch then).
unsafe impl Send for State {}

static STATE: Mutex<Option<Option<State>>> = Mutex::new(None);

fn program(device: &ID3D12Device, variant: usize) -> Option<Program> {
    let source = format!("#define VARIANT {variant}\n{SOURCE}");
    let code = match crate::hlsl::dxc_compile_for("hwrt probe", &source, "main", "cs_6_5") {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, variant, "VICTORY_HWRT_PROBE: a probe does not compile (DXC, cs_6_5): no probe");
            return None;
        }
    };
    // SAFETY: the compiled code's own bytes; the root signature is inside it.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).ok()?;
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .ok()?;
        Some(Program { root, pso })
    }
}

fn make() -> Option<State> {
    let host = crate::host::host()?;
    let programs: Vec<Program> = (0..3).map(|v| program(&host.device, v)).collect::<Option<_>>()?;
    let bytes = (8 * VARIANTS * SLOTS) as u64;
    let (sums, data) = host.mapped_card_buffer(bytes, true).or_else(|| host.shared_buffer_own(bytes))?;
    // SAFETY: a fresh mapping of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    // SAFETY: a live buffer.
    let gpu = unsafe { sums.GetGPUVirtualAddress() };
    let (w, h) = size()?;
    tracing::warn!(width = w, height = h, "VICTORY_HWRT_PROBE: one ray a pixel through the biggest top level once a frame, four variants (line \"hwrt probe\", builder time \"probe ...\")");
    Some(State {
        programs,
        sums,
        gpu,
        data: data as usize,
        next: 0,
        pending: VecDeque::new(),
        cleaned: None,
        biggest: (u64::MAX, 0),
        before: 0,
        last: u64::MAX,
        probes: 0,
        rays: 0,
        instances: 0,
        kept: 0,
        cleaned_probes: 0,
        hits: [0; VARIANTS],
        metres: [0; VARIANTS],
    })
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(make).as_mut().map(f)
}

/// The median of the visible instances' positions (their transforms'
/// translations), `None` without one.
fn median_origin(descs: &[super::check::Desc]) -> Option<[f32; 3]> {
    let mut axes: [Vec<f32>; 3] = Default::default();
    for d in descs.iter().filter(|d| d.blas != 0 && d.mask != 0) {
        for (k, axis) in axes.iter_mut().enumerate() {
            let t = f32::from_bits(d.transform[4 * k + 3]);
            if t.is_finite() {
                axis.push(t);
            }
        }
    }
    let mut origin = [0f32; 3];
    for (k, axis) in axes.iter_mut().enumerate() {
        if axis.is_empty() {
            return None;
        }
        let mid = axis.len() / 2;
        axis.select_nth_unstable_by(mid, f32::total_cmp);
        origin[k] = axis[mid];
    }
    Some(origin)
}

/// The host instance descriptions in `bytes` (64 each) whose mask (byte
/// 51) is not 0. Pure, for testing.
fn without_mask_zero(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(super::mirror::INSTANCE_DESC_BYTES)
        .filter(|d| d[51] != 0)
        .flatten()
        .copied()
        .collect()
}

/// Everything the probe needs at a top level's build.
pub(crate) struct At<'a> {
    pub(crate) list: &'a crate::host::HostList,
    pub(crate) list4: &'a ID3D12GraphicsCommandList4,
    pub(crate) device: &'a ID3D12Device5,
    /// The top level just built (card address), behind a UAV barrier.
    pub(crate) tlas: u64,
    /// Scratch memory free after a barrier, and its size.
    pub(crate) scratch: (u64, u64),
    /// The host instance descriptions it was built from.
    pub(crate) bytes: &'a [u8],
    pub(crate) descs: &'a [super::check::Desc],
    pub(crate) instances: u32,
    pub(crate) frame: u64,
}

/// After the host built a valid top level: the probe, when it is this
/// frame's first top level as big as the previous frame's biggest.
pub(crate) fn after_top(at: &At) {
    let Some((w, h)) = size() else { return };
    let frame = at.frame;
    let Some(origin) = median_origin(at.descs) else { return };
    with(|s| {
        s.read(frame);
        if s.biggest.0 != frame {
            s.before = if s.biggest.0 == u64::MAX { 0 } else { s.biggest.1 };
            s.biggest = (frame, 0);
        }
        s.biggest.1 = s.biggest.1.max(at.instances);
        if s.last == frame || u64::from(at.instances) * 5 < u64::from(s.before) * 4 || s.pending.len() >= SLOTS - 1 {
            return;
        }
        s.last = frame;
        let slot = s.next;
        s.next = (s.next + 1) % SLOTS;
        // SAFETY: a slot of the mapping the card is not adding to (its
        // probe was read LATE frames after it ran, SLOTS > LATE).
        unsafe { std::ptr::write_bytes((s.data as *mut u32).add(2 * VARIANTS * slot), 0, 2 * VARIANTS) };
        let kept = s.record(at, origin, slot, (w, h));
        s.pending.push_back((frame, slot, u64::from(w) * u64::from(h), at.instances, kept));
    });
}

impl State {
    /// Sums of probes that have run, into the window's.
    fn read(&mut self, frame: u64) {
        while let Some(&(at, slot, rays, n, kept)) = self.pending.front()
            && at + LATE <= frame
        {
            self.pending.pop_front();
            self.probes += 1;
            self.rays += rays;
            self.instances += u64::from(n);
            if let Some(k) = kept {
                self.kept += u64::from(k);
                self.cleaned_probes += 1;
            }
            for v in 0..VARIANTS {
                // SAFETY: the mapping holds SLOTS * VARIANTS pairs; the card
                // wrote this one frames ago.
                let (hits, metres) = unsafe {
                    let p = (self.data as *const u32).add(2 * (VARIANTS * slot + v));
                    (p.read_volatile(), p.add(1).read_volatile())
                };
                self.hits[v] += u64::from(hits);
                self.metres[v] += u64::from(metres);
            }
        }
    }

    /// Records the variants on the list; the instances the cleaned level
    /// kept, if it was built.
    fn record(&mut self, at: &At, origin: [f32; 3], slot: usize, (w, h): (u32, u32)) -> Option<u32> {
        let list = at.list;
        let cleaned = self.build_cleaned(at);
        let kept = cleaned.map(|(_, k)| k);
        for v in 0..VARIANTS {
            let tlas = if v == 3 {
                match cleaned {
                    Some((gpu, _)) => gpu,
                    None => continue,
                }
            } else {
                at.tlas
            };
            let p = &self.programs[PROGRAM[v]];
            let sum = (VARIANTS * slot + v) as u32;
            let constants: [u32; 8] = [origin[0].to_bits(), origin[1].to_bits(), origin[2].to_bits(), w, h, sum, 0, 0];
            let stamp = super::timing::on().then(|| super::timing::begin_on(list, CALLS[v])).flatten();
            // SAFETY: an open list; the top level built on it before
            // (behind a UAV barrier); the sums buffer lives (kept below).
            unsafe {
                list.list.SetComputeRootSignature(&p.root);
                list.list.SetPipelineState(&p.pso);
                list.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                list.list.SetComputeRootShaderResourceView(1, tlas);
                list.list.SetComputeRootUnorderedAccessView(2, self.gpu);
                list.list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
            }
            super::timing::end_on(list, stamp);
        }
        list.keep(&self.sums);
        kept
    }

    /// The cleaned top level (the instances of mask other than 0), built on
    /// the list with the scratch memory given: its card address and its
    /// instances. `None` when nothing is left or it cannot be built.
    fn build_cleaned(&mut self, at: &At) -> Option<(u64, u32)> {
        let host = crate::host::host()?;
        let kept_bytes = without_mask_zero(at.bytes);
        let kept = (kept_bytes.len() / super::mirror::INSTANCE_DESC_BYTES) as u32;
        if kept == 0 {
            return None;
        }
        let (upload, data) = host.upload_buffer(kept_bytes.len() as u64)?;
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::copy_nonoverlapping(kept_bytes.as_ptr(), data, kept_bytes.len()) };
        at.list.keep(&upload);
        // SAFETY: a live buffer.
        let inputs = super::host::top_inputs(kept, unsafe { upload.GetGPUVirtualAddress() });
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: plain inputs.
        unsafe { at.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        if info.ScratchDataSizeInBytes > at.scratch.1 {
            return None;
        }
        if self.cleaned.as_ref().is_none_or(|c| c.1 < info.ResultDataMaxSizeInBytes) {
            let size = info.ResultDataMaxSizeInBytes.next_power_of_two();
            let buffer = super::host::card_buffer(at.device, size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            if let Some((old, _)) = self.cleaned.replace((buffer, size)) {
                at.list.keep(&old);
            }
        }
        let (buffer, _) = self.cleaned.as_ref()?;
        at.list.keep(buffer);
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let stamp = super::timing::on().then(|| super::timing::begin_on(at.list, Call::ProbeCleanBuild)).flatten();
        // SAFETY: an open list; live buffers; the scratch memory is free
        // after the barrier (the top level's build used it before).
        unsafe {
            at.list.list.ResourceBarrier(&[uav_barrier()]);
            at.list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: at.scratch.0,
                },
                None,
            );
            at.list.list.ResourceBarrier(&[uav_barrier()]);
        }
        super::timing::end_on(at.list, stamp);
        Some((gpu, kept))
    }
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

/// The line for a window of `frames` frames (the builder-time line's).
pub(crate) fn line(frames: f64) {
    if size().is_none() {
        return;
    }
    let Some(text) = with(|s| {
        let probes = s.probes.max(1) as f64;
        let variants: Vec<String> = (0..VARIANTS)
            .map(|v| {
                let rays = if v == 3 { s.rays as f64 * s.cleaned_probes as f64 / probes } else { s.rays as f64 };
                format!(
                    "{} {:.1} % hit at {:.1} m",
                    NAMES[v],
                    100.0 * s.hits[v] as f64 / rays.max(1.0),
                    s.metres[v] as f64 / s.hits[v].max(1) as f64
                )
            })
            .collect();
        let text = format!(
            "hwrt probe: {:.2} probes a frame of {:.0} rays (one point, the whole sphere), {:.0} instances in the probed top level ({:.0} of mask other than 0, the cleaned level, in {} probes); {} (hit distance capped at 1000 m; times: builder-time line, \"probe ...\")",
            s.probes as f64 / frames.max(1.0),
            s.rays as f64 / probes,
            s.instances as f64 / probes,
            s.kept as f64 / s.cleaned_probes.max(1) as f64,
            s.cleaned_probes,
            variants.join(", "),
        );
        s.probes = 0;
        s.rays = 0;
        s.instances = 0;
        s.kept = 0;
        s.cleaned_probes = 0;
        s.hits = [0; VARIANTS];
        s.metres = [0; VARIANTS];
        text
    }) else {
        return;
    };
    tracing::warn!(target: "hwrt", "{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_or_a_grid() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("1")), Some((2560, 1440)));
        assert_eq!(parse(Some("1920x1080")), Some((1920, 1080)));
        assert_eq!(parse(Some("0x10")), None);
        assert_eq!(parse(Some("big")), None);
    }

    #[test]
    fn every_variant_compiles() {
        for v in 0..3 {
            let source = format!("#define VARIANT {v}\n{SOURCE}");
            match crate::hlsl::dxc_compile_for("hwrt probe test", &source, "main", "cs_6_5") {
                Ok(code) => assert!(!code.is_empty()),
                Err(e) => {
                    eprintln!("no DXC for the probe ({e}): not run");
                    return;
                }
            }
        }
    }

    #[test]
    fn the_cleaned_level_leaves_out_mask_zero() {
        let mut bytes = vec![0u8; 3 * 64];
        bytes[51] = 0xff;
        bytes[64 + 51] = 0;
        bytes[128 + 51] = 0x01;
        bytes[128] = 7;
        let kept = without_mask_zero(&bytes);
        assert_eq!(kept.len(), 128);
        assert_eq!(kept[64], 7);
    }

    #[test]
    fn the_origin_is_the_median_of_visible_instances() {
        let desc = |x: f32, y: f32, z: f32, mask: u8| {
            let mut transform = [0u32; 12];
            transform[3] = x.to_bits();
            transform[7] = y.to_bits();
            transform[11] = z.to_bits();
            super::super::check::Desc { transform, id: 0, mask, contribution: 0, flags: 0, blas: 1 }
        };
        let descs = [desc(0.0, 0.0, 0.0, 1), desc(10.0, 5.0, 1.0, 1), desc(1e6, 1e6, 1e6, 1), desc(-5.0, 2.0, 3.0, 0)];
        assert_eq!(median_origin(&descs), Some([10.0, 5.0, 1.0]));
        assert_eq!(median_origin(&[]), None);
    }
}
