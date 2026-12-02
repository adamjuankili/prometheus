//! RT-1 end to end on the software adapter's own ray tracing: the guest
//! structures of `mirror`'s test scene in an "arena" buffer, the decode
//! pass, host BLASes and a host TLAS made as `hwrt::host` makes them, and
//! an inline ray query that hands every candidate to the title's own rule
//! (closest accepted distance, no commit). Its hits are the title walk's
//! (`mirror::tests::title_walk`, the node test of `victory_shader::bvh`):
//! the same instance node, the same triangle pointer, the same facing, the
//! distance and barycentrics within rounding. This is where the host's
//! barycentric order and front-face convention are held against a real
//! implementation of DXR.

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use super::decode;
use super::host::{blas_geometry, blas_inputs, top_inputs};
use super::mirror::tests::{BLAS_A, BLAS_B, ELEMENTS, Hit, Image, TLAS, scene, title_walk};
use super::mirror::{self, Memory};

const TRACE: &str = r#"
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
    RayDesc r;
    r.Origin = a.xyz;
    r.TMin = 0.0;
    r.Direction = b.xyz;
    r.TMax = 1e30;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, asuint(a.w), r);
    float best = 1e30;
    float2 bary = float2(0, 0);
    uint front = 0;
    uint inst = 0xffffffff;
    uint prim = 0;
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            float t = q.CandidateTriangleRayT();
            if (t >= 0.0 && t < best) {
                best = t;
                bary = q.CandidateTriangleBarycentrics();
                front = q.CandidateTriangleFrontFace() ? 1 : 0;
                inst = q.CandidateInstanceID();
                prim = q.CandidatePrimitiveIndex();
            }
        }
    }
    hits[2 * id.x] = uint4(asuint(best), asuint(bary.x), asuint(bary.y), front);
    hits[2 * id.x + 1] = uint4(inst, prim, 0, 0);
}
"#;

struct Rig {
    device: ID3D12Device5,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
    fence: ID3D12Fence,
    done: u64,
}

impl Rig {
    fn new() -> Option<Rig> {
        // SAFETY: plain object creation on a device of our own.
        unsafe {
            let adapter = crate::host::warp_adapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            let device = device?;
            let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), std::mem::size_of_val(&o5) as u32)
                .ok()?;
            if o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
                return None;
            }
            let device: ID3D12Device5 = device.cast().ok()?;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList4 = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            Some(Rig { device, queue, allocator, list, fence, done: 0 })
        }
    }

    fn buffer(&self, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, bytes: u64) -> ID3D12Resource {
        let flags = if kind == D3D12_HEAP_TYPE_DEFAULT { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE };
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe { self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap() };
        out.unwrap()
    }

    fn upload(&self, bytes: &[u8]) -> ID3D12Resource {
        let b = self.buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, bytes.len() as u64);
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of at least that size.
        unsafe {
            b.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
        }
        b
    }

    /// Closes, runs and waits for the list, then opens it again.
    fn run(&mut self) {
        // SAFETY: our list, queue and fence.
        unsafe {
            self.list.Close().unwrap();
            let run: ID3D12CommandList = self.list.cast().unwrap();
            self.queue.ExecuteCommandLists(&[Some(run)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            self.fence.SetEventOnCompletion(self.done, event).unwrap();
            assert_eq!(WaitForSingleObject(event, 120_000), WAIT_OBJECT_0, "the software adapter did not finish");
            let _ = CloseHandle(event);
            assert!(self.device.GetDeviceRemovedReason().is_ok(), "device lost");
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
        }
    }
}

fn uav() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

/// The page holding a structure, from the model's memory.
fn page_of(m: &Image, structure: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; 0x10000];
    for (k, chunk) in bytes.chunks_exact_mut(4).enumerate() {
        let mut w = [0u32];
        if m.read(structure + 4 * k as u64, &mut w) {
            chunk.copy_from_slice(&w[0].to_le_bytes());
        }
    }
    bytes
}

/// The test scene mirrored as `hwrt::host` mirrors it, on the software
/// adapter: its bottom levels A and B in an "arena" buffer, decoded, built
/// with compaction and compacted, and a TLAS of the instances' own
/// descriptions (the subtree instance, slot 3, and the rootless one, slot
/// 4, as mask 0 over a real bottom level). The TLAS, and what must live
/// while it is used.
fn build_scene(rig: &mut Rig, m: &Image) -> (ID3D12Resource, Vec<ID3D12Resource>, std::collections::HashMap<u64, u64>) {
    let decoder = decode::make(&rig.device.cast::<ID3D12Device>().unwrap()).expect("the decode pass compiles");
    // The "arena": A's page at 0, B's at 0x10000.
    let arena_bytes = [page_of(m, BLAS_A), page_of(m, BLAS_B)].concat();
    let upload = rig.upload(&arena_bytes);
    let arena = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, arena_bytes.len() as u64);
    // SAFETY: live buffers of the sizes used; the list is open.
    let base = unsafe { arena.GetGPUVirtualAddress() };
    let jobs = [
        (BLAS_A, decode::Job { start: 0, nodes: 8, arenas: vec![base], pages: vec![[0, 0]], leaves: 0 }),
        (BLAS_B, decode::Job { start: 0, nodes: 4, arenas: vec![base], pages: vec![[0, 0x10000]], leaves: 0 }),
    ];
    let mut kept = Vec::new();
    let mut blas_gpu = std::collections::HashMap::new();
    let mut blas_bytes = std::collections::HashMap::new();
    // The compacted sizes, as `hwrt::host` asks for a static's: into a
    // buffer in unordered access, copied to a read-back one.
    let post = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 256);
    let post_back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 256);
    unsafe {
        use crate::host::transition;
        rig.list.ResourceBarrier(&[transition(&arena, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        rig.list.CopyBufferRegion(&arena, 0, &upload, 0, arena_bytes.len() as u64);
        rig.list.ResourceBarrier(&[transition(&arena, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        let plain: ID3D12GraphicsCommandList = rig.list.cast().unwrap();
        for (k, (structure, job)) in jobs.iter().enumerate() {
            let table = rig.upload(&job.table());
            let vertices = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, job.vertex_bytes());
            decode::record(&plain, &decoder, job, table.GetGPUVirtualAddress(), vertices.GetGPUVirtualAddress(), None);
            rig.list.ResourceBarrier(&[
                uav(),
                transition(&vertices, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            ]);
            let geometry = blas_geometry(vertices.GetGPUVirtualAddress(), 2 * job.nodes);
            let inputs = blas_inputs(
                &geometry,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
            );
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            rig.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
            let result = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, info.ResultDataMaxSizeInBytes);
            let scratch = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, info.ScratchDataSizeInBytes);
            let size_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: post.GetGPUVirtualAddress() + 8 * k as u64,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            rig.list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: result.GetGPUVirtualAddress(),
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                Some(std::slice::from_ref(&size_desc)),
            );
            blas_gpu.insert(*structure, result.GetGPUVirtualAddress());
            blas_bytes.insert(*structure, info.ResultDataMaxSizeInBytes);
            kept.extend([table, vertices, result, scratch]);
        }
        rig.list.ResourceBarrier(&[uav(), transition(&post, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        rig.list.CopyBufferRegion(&post_back, 0, &post, 0, 256);
        rig.run();
        // Compacted: every structure copied to a buffer of its compacted
        // size, which the TLAS then names.
        let mut data = std::ptr::null_mut();
        post_back.Map(0, None, Some(&mut data)).unwrap();
        for (k, (structure, _)) in jobs.iter().enumerate() {
            let size = data.cast::<u64>().add(k).read_unaligned();
            assert!(size > 0 && size <= blas_bytes[structure], "compacted size {size} of {}", blas_bytes[structure]);
            let compact = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, size);
            rig.list.CopyRaytracingAccelerationStructure(
                compact.GetGPUVirtualAddress(),
                blas_gpu[structure],
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
            blas_gpu.insert(*structure, compact.GetGPUVirtualAddress());
            kept.push(compact);
        }
        rig.list.ResourceBarrier(&[uav()]);
    }
    // The TLAS from the instances' own descriptions (dwords 0-11), as the
    // title passes them; the subtree instance (slot 3) is left out: D3D12
    // descriptions name whole bottom levels. An instance without a bottom
    // level is mask 0 over a real one, as `hwrt::host` makes it (a null
    // address, the spec's inactive form, crashes the software adapter's
    // builder).
    let t = mirror::read_tlas(m, TLAS).unwrap();
    let mut descs = Vec::new();
    for i in &t.instances {
        let whole = i.root.is_some() && i.slot != 3;
        let h = mirror::HostInstance {
            transform: std::array::from_fn(|k| f32::from_bits(i.words[k])),
            id: i.slot,
            mask: if whole { i.mask } else { 0 },
            // As the host makes it: the description's index in bits 1-23.
            contribution: i.slot << 1,
            flags: mirror::FORCE_NON_OPAQUE,
            blas: Some(0),
        };
        let blas = if whole { blas_gpu[&i.blas] } else { blas_gpu[&BLAS_A] };
        descs.extend_from_slice(&h.desc(blas));
    }
    let instances = rig.upload(&descs);
    let tlas = unsafe {
        let inputs = top_inputs(t.instances.len() as u32, instances.GetGPUVirtualAddress());
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        rig.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let result = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, info.ResultDataMaxSizeInBytes);
        let scratch = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, info.ScratchDataSizeInBytes);
        rig.list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: result.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        rig.list.ResourceBarrier(&[uav()]);
        kept.push(scratch);
        result
    };
    kept.extend([upload, arena, instances, post, post_back]);
    (tlas, kept, blas_gpu)
}

#[test]
fn the_hosts_ray_queries_find_the_titles_hits() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no software adapter with ray tracing tier 1.1: not run");
        return;
    };
    let code = match crate::hlsl::dxc_compile_for("hwrt trace test", TRACE, "main", "cs_6_5") {
        Ok(code) => code,
        Err(e) => {
            eprintln!("no DXC for the ray-query test shader ({e}): not run");
            return;
        }
    };
    let m = scene();
    let (tlas, kept, _) = build_scene(&mut rig, &m);
    // The rays: the mirror test's three families, for two masks that leave
    // the subtree instance out.
    let mut rays: Vec<([f32; 3], [f32; 3], u8)> = Vec::new();
    for mask in [0xfeu8, 0x40] {
        for x in -24..=24 {
            for y in -16..=16 {
                rays.push(([x as f32 * 0.5 + 0.0312, y as f32 * 0.5 + 0.0117, -30.0], [0.01, 0.02, 1.0], mask));
                rays.push(([x as f32 * 0.5 + 0.0312, y as f32 * 0.5 + 0.0117, 30.0], [-0.01, 0.015, -1.0], mask));
                rays.push(([40.0, y as f32 * 0.5 + 0.0117, x as f32 * 0.25 + 0.0312], [-1.0, 0.01, 0.02], mask));
            }
        }
    }
    let ray_bytes: Vec<u8> = rays
        .iter()
        .flat_map(|(o, d, mask)| {
            [o[0], o[1], o[2], f32::from_bits(u32::from(*mask)), d[0], d[1], d[2], 0.0].into_iter().flat_map(f32::to_le_bytes)
        })
        .collect();
    let ray_buffer = rig.upload(&ray_bytes);
    let hits_bytes = 32 * rays.len() as u64;
    let hits = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hits_bytes);
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, hits_bytes);
    // SAFETY: the trace shader's own root signature and pipeline; live buffers.
    unsafe {
        let root: ID3D12RootSignature = rig.device.CreateRootSignature(0, &code).unwrap();
        let pso: ID3D12PipelineState = rig
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .unwrap();
        rig.list.SetComputeRootSignature(&root);
        rig.list.SetPipelineState(&pso);
        let count = rays.len() as u32;
        rig.list.SetComputeRoot32BitConstants(0, 1, (&raw const count).cast(), 0);
        rig.list.SetComputeRootShaderResourceView(1, tlas.GetGPUVirtualAddress());
        rig.list.SetComputeRootShaderResourceView(2, ray_buffer.GetGPUVirtualAddress());
        rig.list.SetComputeRootUnorderedAccessView(3, hits.GetGPUVirtualAddress());
        rig.list.Dispatch(count.div_ceil(64), 1, 1);
        rig.list.ResourceBarrier(&[crate::host::transition(&hits, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        rig.list.CopyBufferRegion(&back, 0, &hits, 0, hits_bytes);
        rig.run();
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).unwrap();
        let got = std::slice::from_raw_parts(data.cast::<u32>(), 8 * rays.len());
        let (mut compared, mut near, mut hit_count, mut backs, mut shown) = (0, 0, 0, 0, 0);
        let mut differ = std::collections::BTreeMap::new();
        let near_edge = |h: &Hit| h.i < 1e-3 || h.j < 1e-3 || 1.0 - h.i - h.j < 1e-3;
        for (k, &(origin, direction, mask)) in rays.iter().enumerate() {
            let want = title_walk(&m, origin, direction, mask);
            let r = &got[8 * k..8 * k + 8];
            let host = (r[4] != u32::MAX).then(|| Hit {
                t: f32::from_bits(r[0]),
                instance: mirror::instance_pointer(ELEMENTS, r[4]),
                triangle: mirror::linear_pointer(r[5]),
                i: f32::from_bits(r[1]),
                j: f32::from_bits(r[2]),
                front: r[3] != 0,
            });
            if want.as_ref().is_some_and(near_edge) || host.as_ref().is_some_and(near_edge) {
                near += 1;
                continue;
            }
            compared += 1;
            let agree = match (want, host) {
                (None, None) => true,
                (Some(w), Some(h)) => {
                    hit_count += 1;
                    backs += usize::from(!w.front);
                    (w.instance, w.triangle, w.front) == (h.instance, h.triangle, h.front)
                        && (w.t - h.t).abs() <= 1e-4 * w.t.max(1.0)
                        && (w.i - h.i).abs() <= 1e-4
                        && (w.j - h.j).abs() <= 1e-4
                }
                _ => false,
            };
            if !agree {
                let key = (want.map(|w| (w.instance, w.triangle)), host.map(|h| (h.instance, h.triangle)), k % 3);
                *differ.entry(key).or_insert(0usize) += 1;
                if shown < 6 {
                    shown += 1;
                    eprintln!("hwrt-trace: ray {k} {origin:?} {direction:?} mask {mask:#x}: title {want:?} host {host:?}");
                }
            }
        }
        let mut by_instance = std::collections::BTreeMap::new();
        for k in 0..rays.len() {
            if got[8 * k + 4] != u32::MAX {
                *by_instance.entry((got[8 * k + 4], got[8 * k + 5])).or_insert(0usize) += 1;
            }
        }
        eprintln!(
            "hwrt-trace: {compared} compared, {near} near an edge, {hit_count} hits, {backs} back faces; host hits by (instance, primitive): {by_instance:?}; differences by (title, host, family): {differ:?}"
        );
        assert!(differ.is_empty(), "the host's hits differ from the title's (see above)");
        assert!(compared > rays.len() * 9 / 10 && hit_count > 400 && backs > 40, "{compared} compared, {near} near an edge, {hit_count} hits, {backs} back faces");
    }
    drop(kept);
}

/// What a rewritten walker declares (design 5a, as RT-2's translation
/// does): the contexts' TLASes `t0`-`t3` and the HWRT table `t4`, space
/// 900. It counts the valid contexts and, with one, traces context 0's
/// TLAS; with none every lane would run the title's own walk.
const WALKER: &str = r#"
RaytracingAccelerationStructure tlas0 : register(t0, space900);
RaytracingAccelerationStructure tlas1 : register(t1, space900);
RaytracingAccelerationStructure tlas2 : register(t2, space900);
RaytracingAccelerationStructure tlas3 : register(t3, space900);
ByteAddressBuffer table : register(t4, space900);
RWByteAddressBuffer result : register(u0);

[numthreads(1, 1, 1)]
void main() {
    uint valid = 0;
    [unroll] for (uint k = 0; k < 4; k++) {
        valid += table.Load(32 * k + 8);
    }
    result.Store(0, valid);
    result.Store(8, table.Load(28));
    if (valid != 0) {
        RayDesc r;
        r.Origin = float3(0, 0, -10);
        r.TMin = 0.0;
        r.Direction = float3(0, 0, 1);
        r.TMax = 100.0;
        RayQuery<RAY_FLAG_NONE> q;
        uint first = table.Load(8) != 0 ? 0 : (table.Load(40) != 0 ? 1 : (table.Load(72) != 0 ? 2 : 3));
        if (first == 0) q.TraceRayInline(tlas0, RAY_FLAG_NONE, 0xff, r);
        else if (first == 1) q.TraceRayInline(tlas1, RAY_FLAG_NONE, 0xff, r);
        else if (first == 2) q.TraceRayInline(tlas2, RAY_FLAG_NONE, 0xff, r);
        else q.TraceRayInline(tlas3, RAY_FLAG_NONE, 0xff, r);
        uint candidates = 0;
        while (q.Proceed()) {
            candidates++;
        }
        result.Store(4, 1 + candidates);
    }
}
"#;

/// A rewritten walker's pipeline is made with its own root parameters and
/// `hwrt::host::root_parameters()` after them (`pipeline/host.rs`), and
/// runs bound as `hwrt::host::bind` binds it: an all-zero HWRT table (no
/// context: the title's walk everywhere) and the empty TLAS; then a table
/// with one valid context.
#[test]
fn walkers_bind_the_space_900_views() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no software adapter with ray tracing tier 1.1: not run");
        return;
    };
    let code = match crate::hlsl::dxc_compile_for("hwrt walker binding test", WALKER, "main", "cs_6_5") {
        Ok(code) => code,
        Err(e) => {
            eprintln!("no DXC for the binding test shader ({e}): not run");
            return;
        }
    };
    // The shader's own parameter first (its result), then ours, as
    // pipeline/host.rs appends them.
    let mut params = vec![D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 0, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let first = params.len() as u32;
    params.extend(super::host::root_parameters());
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    // SAFETY: the description points at live arrays; objects of our own.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("the root signature serializes");
        let blob = blob.unwrap();
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = rig.device.CreateRootSignature(0, bytes).unwrap();
        let pso: ID3D12PipelineState = rig
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .expect("a walker's pipeline is made with the appended root parameters");
        // The empty TLAS as hwrt::host makes it: one instance of mask 0 over
        // a bottom level of one zero-area triangle.
        let points = rig.upload(&[0u8; 64]);
        let geometry = blas_geometry(points.GetGPUVirtualAddress(), 1);
        let inputs = blas_inputs(&geometry, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        rig.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let blas = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, info.ResultDataMaxSizeInBytes);
        let scratch = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1 << 16);
        rig.list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        rig.list.ResourceBarrier(&[uav()]);
        let none = mirror::HostInstance {
            transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            id: 0,
            mask: 0,
            contribution: 0,
            flags: mirror::FORCE_NON_OPAQUE,
            blas: Some(0),
        };
        let instance = rig.upload(&none.desc(blas.GetGPUVirtualAddress()));
        let inputs = top_inputs(1, instance.GetGPUVirtualAddress());
        rig.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let empty = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, info.ResultDataMaxSizeInBytes);
        rig.list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: empty.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        rig.list.ResourceBarrier(&[uav()]);
        let result = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 256);
        let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 256);
        // No context, then one valid context whose TLAS is the empty one.
        let tables = [
            super::host::table(&[]),
            super::host::table(&[super::host::Context { guest: 0x5f_0000_0100, gpu: empty.GetGPUVirtualAddress(), valid: true, instances: 1, frame: 7 }]),
        ];
        let mut got = Vec::new();
        for t in &tables {
            let table = rig.upload(t);
            rig.list.SetComputeRootSignature(&root);
            rig.list.SetPipelineState(&pso);
            rig.list.SetComputeRootUnorderedAccessView(0, result.GetGPUVirtualAddress());
            // As hwrt::host::bind: the four TLASes (the empty one where no
            // context), the table, and the table again for RT-2a's t5.
            for k in 0..super::host::contexts_n() as u32 {
                rig.list.SetComputeRootShaderResourceView(first + k, empty.GetGPUVirtualAddress());
            }
            rig.list.SetComputeRootShaderResourceView(first + 4, table.GetGPUVirtualAddress());
            rig.list.SetComputeRootShaderResourceView(first + 5, table.GetGPUVirtualAddress());
            rig.list.Dispatch(1, 1, 1);
            rig.list.ResourceBarrier(&[crate::host::transition(&result, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            rig.list.CopyBufferRegion(&back, 0, &result, 0, 16);
            rig.list.ResourceBarrier(&[crate::host::transition(&result, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            rig.run();
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            got.push(std::slice::from_raw_parts(data.cast::<u32>(), 3).to_vec());
            back.Unmap(0, None);
            drop(table);
        }
        // No valid context: nothing traced, the walk emulates. One: traced,
        // no candidate in the empty TLAS. The table's version word is 0 when
        // empty and 2 with a context.
        assert_eq!(got[0][0], 0);
        assert_eq!((got[1][0], got[1][1], got[1][2]), (1, 1, 2));
        drop((points, blas, scratch, instance, empty, result));
    }
}

/// `VICTORY_HWRT_COMPARE` end to end on the software adapter: rays made
/// as the compare line makes them (aimed at the scene's whole instances,
/// walked as the title walks), traced by the compare pass through the
/// scene's mirror, judged by its rule: every ray agrees or falls near an
/// edge.
#[test]
fn the_compare_pass_agrees_with_the_titles_walk() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no software adapter with ray tracing tier 1.1: not run");
        return;
    };
    let device: ID3D12Device = rig.device.cast().unwrap();
    let pass = match super::compare::make(&device) {
        Ok(pass) => pass,
        Err(e) => {
            eprintln!("no DXC for the compare pass ({e}): not run");
            return;
        }
    };
    let m = scene();
    let (tlas, kept, _) = build_scene(&mut rig, &m);
    let t = mirror::read_tlas(&m, TLAS).unwrap();
    let descs: Vec<super::check::Desc> = t
        .instances
        .iter()
        .map(|i| super::check::Desc {
            transform: std::array::from_fn(|k| i.words[k]),
            id: i.words[12] & 0x00ff_ffff,
            mask: i.mask,
            contribution: i.contribution,
            flags: i.flags,
            blas: i.blas,
        })
        .collect();
    let rays = super::compare::make_rays(&m, &t, &descs, 512, 11);
    assert!(rays.len() >= 500, "{}", rays.len());
    let bytes = super::compare::ray_bytes(&rays);
    let upload = rig.upload(&bytes);
    let out_bytes = 32 * rays.len() as u64;
    let hits = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, out_bytes);
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, out_bytes);
    // SAFETY: live buffers of those sizes; the TLAS built before.
    let line = unsafe {
        let plain: ID3D12GraphicsCommandList = rig.list.cast().unwrap();
        super::compare::record(&plain, &pass, rays.len() as u32, tlas.GetGPUVirtualAddress(), upload.GetGPUVirtualAddress(), hits.GetGPUVirtualAddress());
        rig.list.ResourceBarrier(&[uav(), crate::host::transition(&hits, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        rig.list.CopyBufferRegion(&back, 0, &hits, 0, out_bytes);
        rig.run();
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).unwrap();
        let out = std::slice::from_raw_parts(data.cast::<u32>(), 8 * rays.len());
        let mut verdicts = std::collections::BTreeMap::new();
        for (k, r) in rays.iter().enumerate() {
            let v = super::compare::judge(r.first, r.expected.as_ref(), super::compare::host_hit(out, k).as_ref());
            *verdicts.entry(format!("{v:?}")).or_insert(0usize) += 1;
        }
        eprintln!("hwrt-compare test: {verdicts:?}");
        super::compare::line(1, TLAS, &rays, out, 0)
    };
    eprintln!("{line}");
    // (The scene's instances are not marked static: all count as moving.)
    assert!(line.contains("static: agree 0, near an edge 0, differ 0; moving: agree") && line.ends_with("differ 0; verdict: agrees"), "{line}");
    drop((kept, upload, hits, back, tlas));
}

/// What a cull test traces: each ray twice, as the opaque fast path does
/// (`FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES`, the committed hit) and as
/// the candidate path does (no flags, the closest candidate, its facing
/// corrected by contribution bit 0).
const CULL: &str = r#"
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
    RayDesc r;
    r.Origin = rays[2 * id.x].xyz;
    r.TMin = 0.0;
    r.Direction = rays[2 * id.x + 1].xyz;
    r.TMax = 1e30;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> fast;
    fast.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, r);
    while (fast.Proceed()) {
    }
    uint4 a = uint4(0xffffffff, 0, 0, 0);
    if (fast.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        a = uint4(fast.CommittedInstanceID(), fast.CommittedPrimitiveIndex(), asuint(fast.CommittedRayT()), 0);
    }
    RayQuery<RAY_FLAG_NONE> all;
    all.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, r);
    float best = 1e30;
    uint4 b = uint4(0xffffffff, 0, 0, 0);
    while (all.Proceed()) {
        if (all.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            float t = all.CandidateTriangleRayT();
            if (t >= 0.0 && t < best) {
                best = t;
                uint front = (all.CandidateTriangleFrontFace() ? 1 : 0) ^ (all.CandidateInstanceContributionToHitGroupIndex() & 1);
                b = uint4(all.CandidateInstanceID(), all.CandidatePrimitiveIndex(), front, 0);
            }
        }
    }
    hits[2 * id.x] = a;
    hits[2 * id.x + 1] = b;
}
"#;

/// `VICTORY_HWRT_CULL`: with the title's cull bits in the host instances,
/// the hardware's own culling under `RAY_FLAG_CULL_BACK_FACING_TRIANGLES`
/// rejects what the title's walk rejects, for each of its cull modes
/// (none culled, back culled, front culled, and none culled with the
/// facing swapped), and the candidate path's facing, corrected by
/// contribution bit 0, is the title's.
#[test]
fn culling_on_the_card_is_the_titles() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no software adapter with ray tracing tier 1.1: not run");
        return;
    };
    let code = match crate::hlsl::dxc_compile_for("hwrt cull test", CULL, "main", "cs_6_5") {
        Ok(code) => code,
        Err(e) => {
            eprintln!("no DXC for the cull test shader ({e}): not run");
            return;
        }
    };
    let m = scene();
    // The scene's own TLAS is not traced here, but its build is recorded on
    // the open list: it lives until the list has run.
    let (scene_tlas, mut kept, blas_gpu) = build_scene(&mut rig, &m);
    kept.push(scene_tlas);
    let root = mirror::header_root(&m, BLAS_A).unwrap();
    // Four instances of A, 20 apart, one for each of the title's flag cases.
    let both = (mirror::CULL_DISABLE | mirror::FRONT_COUNTERCLOCKWISE) as u8;
    let cases: [u8; 4] = [0, mirror::CULL_DISABLE as u8, mirror::FRONT_COUNTERCLOCKWISE as u8, both];
    assert_eq!(cases.map(mirror::cull_mode), [1, 0, -1, 0]);
    let mut descs = Vec::new();
    let mut instances = Vec::new();
    for (k, &title) in cases.iter().enumerate() {
        let x = 20.0 * k as f32;
        let (flags, contribution) = mirror::host_flags(title, true, false);
        let h = mirror::HostInstance {
            transform: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            id: k as u32,
            mask: 0xff,
            contribution,
            flags,
            blas: Some(0),
        };
        descs.extend_from_slice(&h.desc(blas_gpu[&BLAS_A]));
        instances.push(mirror::Instance {
            slot: k as u32,
            pointer: 0,
            mask: 0xff,
            flags: title,
            contribution: 0,
            root,
            blas: BLAS_A,
            translation_only: false,
            fixed: true,
            world_to_object: [[1.0, 0.0, 0.0, -x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            words: [0; 13],
        });
    }
    let upload = rig.upload(&descs);
    // SAFETY: objects of our own; the bottom level built before.
    let tlas = unsafe {
        let inputs = top_inputs(cases.len() as u32, upload.GetGPUVirtualAddress());
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        rig.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let result = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, info.ResultDataMaxSizeInBytes);
        let scratch = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, info.ScratchDataSizeInBytes);
        rig.list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: result.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        rig.list.ResourceBarrier(&[uav()]);
        kept.extend([scratch, upload]);
        result
    };
    // Rays through each instance's quad and triangle, from both sides.
    let mut rays: Vec<(usize, [f32; 3], [f32; 3])> = Vec::new();
    for k in 0..cases.len() {
        let x = 20.0 * k as f32;
        for a in -7..=7 {
            for b in -7..=7 {
                let (px, py) = (x + a as f32 * 0.37 + 0.011, b as f32 * 0.41 + 0.017);
                rays.push((k, [px, py, -30.0], [0.003, -0.002, 1.0]));
                rays.push((k, [px, py, 30.0], [-0.002, 0.004, -1.0]));
            }
        }
    }
    let ray_bytes: Vec<u8> = rays
        .iter()
        .flat_map(|(_, o, d)| [o[0], o[1], o[2], 0.0, d[0], d[1], d[2], 0.0].into_iter().flat_map(f32::to_le_bytes))
        .collect();
    let ray_buffer = rig.upload(&ray_bytes);
    let out_bytes = 32 * rays.len() as u64;
    let hits = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, out_bytes);
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, out_bytes);
    // SAFETY: the shader's own root signature and pipeline; live buffers.
    unsafe {
        let root_sig: ID3D12RootSignature = rig.device.CreateRootSignature(0, &code).unwrap();
        let pso: ID3D12PipelineState = rig
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root_sig),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .unwrap();
        rig.list.SetComputeRootSignature(&root_sig);
        rig.list.SetPipelineState(&pso);
        let count = rays.len() as u32;
        rig.list.SetComputeRoot32BitConstants(0, 1, (&raw const count).cast(), 0);
        rig.list.SetComputeRootShaderResourceView(1, tlas.GetGPUVirtualAddress());
        rig.list.SetComputeRootShaderResourceView(2, ray_buffer.GetGPUVirtualAddress());
        rig.list.SetComputeRootUnorderedAccessView(3, hits.GetGPUVirtualAddress());
        rig.list.Dispatch(count.div_ceil(64), 1, 1);
        rig.list.ResourceBarrier(&[crate::host::transition(&hits, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        rig.list.CopyBufferRegion(&back, 0, &hits, 0, out_bytes);
        rig.run();
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).unwrap();
        let got = std::slice::from_raw_parts(data.cast::<u32>(), 8 * rays.len());
        let (mut culled_hits, mut checked, mut differ) = (0usize, 0usize, Vec::new());
        for (n, &(k, o, d)) in rays.iter().enumerate() {
            let i = &instances[k];
            let culled = mirror::walk_instance(&m, i, o, d, f32::INFINITY, mirror::cull_mode(cases[k])).unwrap();
            let open = mirror::walk_instance(&m, i, o, d, f32::INFINITY, 0).unwrap();
            let edge = |h: &Option<mirror::InstanceHit>| h.is_some_and(|h| h.i < 2e-3 || h.j < 2e-3 || 1.0 - h.i - h.j < 2e-3);
            if edge(&culled) || edge(&open) {
                continue;
            }
            checked += 1;
            let r = &got[8 * n..8 * n + 8];
            // The opaque fast path: the title's culled closest hit.
            let fast = (r[0] != u32::MAX).then(|| (r[0] as usize, mirror::linear_pointer(r[1])));
            if fast != culled.map(|h| (k, h.triangle)) {
                differ.push(format!("ray {n} mode {}: fast {fast:?}, title {culled:?}", mirror::cull_mode(cases[k])));
            }
            culled_hits += usize::from(culled.is_some());
            // The candidate path: the closest triangle and the title's facing.
            let all = (r[4] != u32::MAX).then(|| (r[4] as usize, mirror::linear_pointer(r[5]), r[6] != 0));
            if all != open.map(|h| (k, h.triangle, h.front)) {
                differ.push(format!("ray {n} flags {:#x}: candidates {all:?}, title {open:?}", cases[k]));
            }
        }
        eprintln!("hwrt-cull test: {checked} rays checked, {culled_hits} hits after culling, {} differences", differ.len());
        assert!(differ.is_empty(), "{:#?}", &differ[..differ.len().min(8)]);
        assert!(checked > 1500 && culled_hits > 600, "{checked} {culled_hits}");
    }
    drop((kept, tlas, ray_buffer, hits, back));
}

/// `VICTORY_HWRT_SLOTS` on the software adapter: a guest top level whose
/// nodes are in another order than the descriptions, each naming its own in
/// dword 28, one description in two nodes and one in none (as the title's
/// builder makes them), stale nodes past the last: each host description's
/// `InstanceID` becomes the lowest slot holding it, the one without a node
/// gets mask 0, the rest of each description is as made.
#[test]
fn host_instances_name_the_slots_the_builder_gave_them() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no software adapter with ray tracing tier 1.1: not run");
        return;
    };
    let device: ID3D12Device = rig.device.cast().unwrap();
    let slotter = super::slots::make(&device).expect("the slots pass compiles");
    // Four descriptions of distinct transforms.
    let descs: Vec<super::check::Desc> = (0..4u32)
        .map(|k| super::check::Desc {
            transform: std::array::from_fn(|n| if n % 5 == 0 { 1.0f32.to_bits() } else if n == 3 { (k as f32 * 10.0).to_bits() } else { 0 }),
            id: 0x100 + k,
            mask: 0xff,
            contribution: 0,
            flags: 0,
            blas: 0x7_0000_0000 + 0x1_0000 * u64::from(k),
        })
        .collect();
    // The guest's nodes: slot -> description, description 2 in none,
    // description 1 in slots 1 and 3; slot 5 a stale node of description 0
    // (lower than nothing: slot 2 holds it first); slot 6 a node whose dword
    // 28 names description 3 but that holds another's content.
    let order: [(u32, u32); 6] = [(0, 3), (1, 1), (2, 0), (3, 1), (5, 0), (6, 3)];
    let elements = 192u32;
    let mut guest = vec![0u32; (elements / 4 + 32 * 8) as usize];
    guest[13] = elements;
    for (slot, k) in order {
        let d = if slot == 6 { &descs[0] } else { &descs[k as usize] };
        let at = (elements / 4 + 32 * slot) as usize;
        guest[at..at + 12].copy_from_slice(&d.transform);
        guest[at + 12] = d.id | u32::from(d.mask) << 24;
        guest[at + 15] = (d.blas >> 8) as u32;
        guest[at + 28] = k;
    }
    let le = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let guest_bytes = le(&guest);
    // The host's descriptions as record_top makes them: id = the index.
    let hosts_bytes: Vec<u8> = descs
        .iter()
        .enumerate()
        .flat_map(|(k, d)| {
            let h = mirror::HostInstance {
                transform: d.transform.map(f32::from_bits),
                id: k as u32,
                mask: 0xff,
                contribution: (k as u32) << 1,
                flags: mirror::FORCE_NON_OPAQUE,
                blas: Some(0),
            };
            h.desc(0x1234_5600 + 256 * k as u64)
        })
        .collect();
    let titles: Vec<u8> = descs.iter().flat_map(|d| d.to_bytes()).collect();
    let arena = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 0x10000);
    let guest_up = rig.upload(&guest_bytes);
    let hosts_up = rig.upload(&hosts_bytes);
    let titles_up = rig.upload(&titles);
    let hosts = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, hosts_bytes.len() as u64);
    let ids = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, hosts_bytes.len() as u64);
    // SAFETY: live buffers of the sizes used; the list is open.
    unsafe {
        use crate::host::transition;
        let job = decode::Job { start: 0, nodes: (guest_bytes.len() / 64) as u32, arenas: vec![arena.GetGPUVirtualAddress()], pages: vec![[0, 0]], leaves: 0 };
        let table = rig.upload(&job.table());
        rig.list.CopyBufferRegion(&arena, 0, &guest_up, 0, guest_bytes.len() as u64);
        rig.list.ResourceBarrier(&[transition(&arena, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        rig.list.CopyBufferRegion(&hosts, 0, &hosts_up, 0, hosts_bytes.len() as u64);
        rig.list.ResourceBarrier(&[transition(&hosts, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        let plain: ID3D12GraphicsCommandList = rig.list.cast().unwrap();
        super::slots::record(
            &plain,
            &slotter,
            &job,
            table.GetGPUVirtualAddress(),
            descs.len() as u32,
            titles_up.GetGPUVirtualAddress(),
            ids.GetGPUVirtualAddress(),
            hosts.GetGPUVirtualAddress(),
        );
        rig.list.ResourceBarrier(&[transition(&hosts, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        rig.list.CopyBufferRegion(&back, 0, &hosts, 0, hosts_bytes.len() as u64);
        rig.run();
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).unwrap();
        let got = std::slice::from_raw_parts(data.cast::<u8>(), hosts_bytes.len());
        let dword = |k: usize, n: usize| u32::from_le_bytes(got[64 * k + 4 * n..64 * k + 4 * n + 4].try_into().unwrap());
        // (InstanceID, mask) per description: 0 in slot 2, 1 in 1 (and 3),
        // 2 in none, 3 in 0 (slot 6 does not hold it).
        let ids_masks: Vec<(u32, u32)> = (0..4).map(|k| (dword(k, 12) & 0x00ff_ffff, dword(k, 12) >> 24)).collect();
        assert_eq!(ids_masks, [(2, 0xff), (1, 0xff), (2, 0), (0, 0xff)]);
        // Everything else as made.
        for k in 0..4 {
            for n in (0..16).filter(|&n| n != 12) {
                let want = u32::from_le_bytes(hosts_bytes[64 * k + 4 * n..64 * k + 4 * n + 4].try_into().unwrap());
                assert_eq!(dword(k, n), want, "description {k} dword {n}");
            }
        }
        drop(table);
    }
    drop((arena, guest_up, hosts_up, titles_up, hosts, ids, back));
}

/// RT-4 end to end on the software adapter: the decode pass of the scene's
/// bottom levels fills their entries of the table of bottom levels, and the
/// put pass then writes the host's top level into a third page of the
/// "arena" with the roots it found there: the title's walk reads the
/// instance nodes the CPU model makes with the true roots, word for word.
#[test]
fn the_put_top_level_takes_the_roots_the_decode_found() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no software adapter with ray tracing tier 1.1: not run");
        return;
    };
    let device: ID3D12Device = rig.device.cast().unwrap();
    let decoder = decode::make(&device).expect("the decode pass compiles");
    let putter = super::put::make(&device).expect("the put pass compiles");
    let m = scene();
    // The scene's descriptions of its three whole-bottom-level instances.
    let descs: Vec<super::check::Desc> = (0..3u64)
        .map(|slot| {
            let mut w = [0u32; 16];
            assert!(m.read(TLAS + u64::from(ELEMENTS) + 128 * slot, &mut w));
            let mut b = Vec::new();
            for k in 0..14 {
                b.extend(w[k].to_le_bytes());
            }
            b.extend((u64::from(w[15]) << 8).to_le_bytes());
            super::check::Desc::parse(&b).unwrap()
        })
        .collect();
    // A's page at 0, B's at 0x10000, the top level's at 0x20000.
    let arena_bytes = [page_of(&m, BLAS_A), page_of(&m, BLAS_B), vec![0u8; 0x10000]].concat();
    let upload = rig.upload(&arena_bytes);
    let arena = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, arena_bytes.len() as u64);
    let bottoms = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
    let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 0x10000);
    let made = super::direct::top(&descs, |_| Some(super::direct::Bottom { root: Some(1), bounds: None }));
    let want = super::direct::top(&descs, |b| super::direct::bottom(&m, b));
    let le = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut kept = Vec::new();
    // SAFETY: live buffers of the sizes used; the list is open.
    unsafe {
        use crate::host::transition;
        let base = arena.GetGPUVirtualAddress();
        let plain: ID3D12GraphicsCommandList = rig.list.cast().unwrap();
        rig.list.ResourceBarrier(&[transition(&arena, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        rig.list.CopyBufferRegion(&arena, 0, &upload, 0, arena_bytes.len() as u64);
        rig.list.ResourceBarrier(&[transition(&arena, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        for (entry, page, nodes) in [(0u32, 0u32, 8u32), (1, 0x10000, 4)] {
            let job = decode::Job { start: 0, nodes, arenas: vec![base], pages: vec![[0, page]], leaves: 0 };
            let table = rig.upload(&job.table());
            let vertices = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, job.vertex_bytes());
            decode::record(&plain, &decoder, &job, table.GetGPUVirtualAddress(), vertices.GetGPUVirtualAddress(), Some((bottoms.GetGPUVirtualAddress(), entry)));
            kept.extend([table, vertices]);
        }
        rig.list.ResourceBarrier(&[uav()]);
        let job = decode::Job { start: 0, nodes: (4 * made.words.len() / 64) as u32, arenas: vec![base], pages: vec![[0, 0x20000]], leaves: 0 };
        let table = rig.upload(&job.table());
        let words = rig.upload(&le(&made.words));
        let entries = rig.upload(&le(&[0, 0, 1]));
        super::put::record(
            &plain,
            &putter,
            &job,
            made.elements,
            table.GetGPUVirtualAddress(),
            words.GetGPUVirtualAddress(),
            entries.GetGPUVirtualAddress(),
            bottoms.GetGPUVirtualAddress(),
        );
        rig.list.ResourceBarrier(&[transition(&arena, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        rig.list.CopyBufferRegion(&back, 0, &arena, 0x20000, 0x10000);
        rig.run();
        kept.extend([table, words, entries]);
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).unwrap();
        let got = std::slice::from_raw_parts(data.cast::<u32>(), made.words.len());
        assert_eq!(got, &want.words[..], "the top level as the model makes it with the true roots");
        let mut image = scene();
        image.put(0x8_0000, got);
        let t = mirror::read_tlas(&image, 0x8_0000).unwrap();
        assert_eq!(t.instances.iter().map(|i| i.root).collect::<Vec<_>>(), [Some(1 << 3 | 5), Some(1 << 3 | 5), Some(1 << 3)]);
    }
    drop((kept, upload, arena, bottoms, back));
}
