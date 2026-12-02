//! RT-1b of native ray tracing: the decode pass. On the card, at the list
//! position where the title's builder has just made (or rehydrated) a
//! bottom level, the structure's triangles are written as the host's
//! builder takes them: [`super::mirror::linear_vertices`], dword for dword.
//!
//! The structure lies in the arenas of title memory by address
//! (`crate::memory`), on the card only. The pass reads them through root
//! views of up to [`ARENAS`] arena buffers (no view heap: the bound heap is
//! the title's) and a page table the CPU writes: per 64 KiB title page from
//! the structure's first, the arena slot and the byte offset of the page in
//! that arena's buffer ([`NOT_THERE`] when the page has no arena copy).
//! Arena buffers decay to their common state between submissions and are
//! promoted to unordered access by the first use in a list, as the
//! builder's own dispatches use them.
//!
//! One thread a 64-byte node from the structure's start, two host
//! primitives a node (36 bytes each: three vertices of three floats): a
//! leaf node's triangle 0, and triangle 1 when its dword 12 has the pair
//! bit; every other slot gets a zero-area triangle at the structure's
//! bounds corner ([`super::mirror::empty_point`]), which no ray hits. (NaN
//! vertices, the inactive form of the DXR spec, made the software
//! adapter's builder lose parts of the triangles beside them: the end to
//! end test in `trace_tests.rs` found it.) The leaves are the header's
//! dword-3 count of nodes from its elements' offset (dword 13): the linear
//! layout the check line tests.

use windows::Win32::Graphics::Direct3D12::*;

/// Arena buffers one pass reads, at most.
pub(crate) const ARENAS: usize = 8;
/// A page table entry's slot for a page with no arena copy.
pub(crate) const NOT_THERE: u32 = 0xff;
/// Bytes of one host primitive's vertices.
pub(crate) const SLOT_BYTES: u64 = 36;
/// Threads a group.
pub(crate) const GROUP: u32 = 64;
/// Nodes one pass decodes, at most (groups in one dimension).
pub(crate) const MOST_NODES: u32 = 65535 * GROUP;

/// `VICTORY_HWRT_TRACE`: an empty slot is a zero-area triangle at a real
/// vertex (its own leaf's vertex 0, else a leaf's by node), spread like the
/// geometry, not all at the structure's bounds corner (a knot rays wade
/// through). NaN slots were worse: they stay in structures built for
/// updates (B-0201).
pub(crate) static SPREAD_EMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), UAV(u8), SRV(t0), UAV(u9), UAV(u10)"
cbuffer Job : register(b0) {
    uint slots;   // threads: 64-byte nodes from the structure's start (v2),
                  // or nodes from its leaves' first (v3)
    uint start;   // the structure's byte offset in its first page
    uint pages;   // entries of the page table
    uint leaves;  // 1: v3, thread n decodes node (header dword 13 / 64) + n
    uint entry;   // its entry in the bottom levels' table (0xffffffff: none)
    uint spread;  // 1: an empty slot sits at a real vertex (its leaf's, else a leaf's by node), not the corner
    uint shapes;  // 1: VICTORY_HWRT_SHAPES, the census of the leaf triangles into `census`
    uint clean;   // VICTORY_HWRT_CLEAN_TRIS: 1 broken leaf triangles collapse to a point, 2 only the far-off ones
};
RWByteAddressBuffer arena0 : register(u0);
RWByteAddressBuffer arena1 : register(u1);
RWByteAddressBuffer arena2 : register(u2);
RWByteAddressBuffer arena3 : register(u3);
RWByteAddressBuffer arena4 : register(u4);
RWByteAddressBuffer arena5 : register(u5);
RWByteAddressBuffer arena6 : register(u6);
RWByteAddressBuffer arena7 : register(u7);
RWByteAddressBuffer vertices : register(u8);
ByteAddressBuffer table : register(t0);
// RT-4: per host BLAS, its header's root, dwords 4-9, and whether read.
RWByteAddressBuffer bottoms : register(u9);
// VICTORY_HWRT_SHAPES (EXP-0115): dwords 0 decodes, 1 headers that do not
// read or name no leaves or no finite bounds, 2 leaf triangles, 3 of them
// degenerate (no area), 4 with a vertex at (0, 0, 0), 5 outside their
// header's bounds, 6 with an edge over 100 m, 7 not finite, 8 collapsed
// (VICTORY_HWRT_CLEAN_TRIS).
RWByteAddressBuffer census : register(u10);

uint4 arena_load(uint slot, uint at) {
    [forcecase] switch (slot) {
        case 0: return arena0.Load4(at);
        case 1: return arena1.Load4(at);
        case 2: return arena2.Load4(at);
        case 3: return arena3.Load4(at);
        case 4: return arena4.Load4(at);
        case 5: return arena5.Load4(at);
        case 6: return arena6.Load4(at);
        case 7: return arena7.Load4(at);
        default: return uint4(0, 0, 0, 0);
    }
}

// 16 bytes at byte `offset` of the structure (16-aligned: never across a page).
bool load16(uint offset, out uint4 v) {
    uint a = start + offset;
    uint page = a >> 16;
    v = uint4(0, 0, 0, 0);
    if (page >= pages) {
        return false;
    }
    uint2 e = table.Load2(page * 8);
    if (e.x > 7) {
        return false;
    }
    v = arena_load(e.x, e.y + (a & 0xffff));
    return true;
}

void put(uint slot, uint3 a, uint3 b, uint3 c) {
    uint at = slot * 36;
    vertices.Store3(at, a);
    vertices.Store3(at + 12, b);
    vertices.Store3(at + 24, c);
}

// A slot that is no leaf triangle: zero area at one point, which no ray
// hits (NaN, the inactive form, is mishandled by some builders).
void put_point(uint slot, uint3 c) {
    put(slot, c, c, c);
}

uint3 vertex(uint w[16], uint v) {
    return uint3(w[3 * v], w[3 * v + 1], w[3 * v + 2]);
}

// VICTORY_HWRT_SHAPES: one leaf triangle into the census.
void shape(uint3 a, uint3 b, uint3 c, float3 lo, float3 hi, bool bounded) {
    uint o;
    float3 p = asfloat(a);
    float3 q = asfloat(b);
    float3 r = asfloat(c);
    census.InterlockedAdd(8, 1, o);
    // (NaN fails every comparison)
    bool finite = all(abs(p) < 1e30) && all(abs(q) < 1e30) && all(abs(r) < 1e30);
    if (!finite) {
        census.InterlockedAdd(28, 1, o);
        return;
    }
    float3 e0 = q - p;
    float3 e1 = r - p;
    float3 e2 = r - q;
    float longest = max(dot(e0, e0), max(dot(e1, e1), dot(e2, e2)));
    float3 n = cross(e0, e1);
    if (longest == 0.0 || dot(n, n) <= 1e-12 * longest * longest) {
        census.InterlockedAdd(12, 1, o);
    }
    if (all(a == 0) || all(b == 0) || all(c == 0)) {
        census.InterlockedAdd(16, 1, o);
    }
    if (bounded) {
        float3 pad = 0.01 * (hi - lo) + 0.01;
        float3 mn = min(p, min(q, r));
        float3 mx = max(p, max(q, r));
        if (any(mn < lo - pad) || any(mx > hi + pad)) {
            census.InterlockedAdd(20, 1, o);
        }
    }
    if (longest > 100.0 * 100.0) {
        census.InterlockedAdd(24, 1, o);
    }
}

// VICTORY_HWRT_CLEAN_TRIS: whether a leaf vertex lies inside the header's bounds (with 1 % of
// them and 1 cm to spare), or is finite when the bounds do not read.
bool inside(float3 p, float3 lo, float3 hi, bool bounded) {
    if (!all(abs(p) < 1e30)) {
        return false;
    }
    // (2: a vertex counts as outside only far off: a quarter of the bounds and 1 m beyond them,
    // or at the origin when the origin lies outside the bounds)
    if (clean == 2) {
        float3 far = 0.25 * (hi - lo) + 1.0;
        float3 near = 0.01 * (hi - lo) + 0.01;
        bool origin_out = any(lo - near > 0.0) || any(hi + near < 0.0);
        if (bounded && origin_out && all(p == 0.0)) {
            return false;
        }
        return !bounded || (all(p >= lo - far) && all(p <= hi + far));
    }
    float3 pad = 0.01 * (hi - lo) + 0.01;
    return !bounded || (all(p >= lo - pad) && all(p <= hi + pad));
}

// VICTORY_HWRT_CLEAN_TRIS: a leaf triangle the title's walk could never reach or that no ray can
// hit sensibly: not finite, a vertex outside its header's bounds, no area, or an edge longer than
// the bounds' diagonal. It becomes a zero-area point (still a primitive, so primitive n is record
// n) at one of its vertices that is inside, else the bounds' centre, else `empty`.
bool clean_triangle(inout uint3 a, inout uint3 b, inout uint3 c, float3 lo, float3 hi, bool bounded, uint3 empty) {
    float3 p = asfloat(a);
    float3 q = asfloat(b);
    float3 r = asfloat(c);
    bool ip = inside(p, lo, hi, bounded);
    bool iq = inside(q, lo, hi, bounded);
    bool ir = inside(r, lo, hi, bounded);
    bool bad = !(ip && iq && ir);
    if (!bad) {
        float3 e0 = q - p;
        float3 e1 = r - p;
        float3 e2 = r - q;
        float longest = max(dot(e0, e0), max(dot(e1, e1), dot(e2, e2)));
        float3 n = cross(e0, e1);
        bad = longest == 0.0 || dot(n, n) <= 1e-12 * longest * longest;
        if (bounded && clean != 2) {
            float3 d = hi - lo;
            bad = bad || longest > dot(d, d) * 1.0001 + 1e-4;
        }
    }
    if (bad) {
        uint3 at = ip ? a : (iq ? b : (ir ? c : (bounded ? asuint(0.5 * (lo + hi)) : empty)));
        a = at;
        b = at;
        c = at;
    }
    return bad;
}

// Triangle k (0 or 1) of the node: the vertex neither barycentric weighs,
// then I's, then J's (victory_shader::bvh::triangle_vertices).
void emit_triangle(uint w[16], uint k, uint slot, float3 lo, float3 hi, bool bounded, uint3 empty) {
    uint id = w[15] >> (8 * k);
    uint i = id & 3;
    uint j = (id >> 2) & 3;
    uint first = (3 - i - j) & 3;
    uint map = k == 0 ? 0x210 : 0x231;
    uint3 a = vertex(w, (map >> (4 * first)) & 0xf);
    uint3 b = vertex(w, (map >> (4 * i)) & 0xf);
    uint3 c = vertex(w, (map >> (4 * j)) & 0xf);
    if (shapes != 0) {
        shape(a, b, c, lo, hi, bounded);
    }
    if (clean != 0 && clean_triangle(a, b, c, lo, hi, bounded, empty) && shapes != 0) {
        uint o;
        census.InterlockedAdd(32, 1, o);
    }
    put(slot, a, b, c);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = id.x;
    if (n >= slots) {
        return;
    }
    uint4 h0;
    uint4 h1;
    uint4 h3;
    bool ok = load16(0, h0);
    bool corner_ok = load16(16, h1);
    ok = load16(48, h3) && ok;
    // The structure's bounds corner (header dwords 4-6), where empty slots
    // sit so that they do not widen the host's bounds; the origin if it is
    // not a finite point.
    float3 corner = asfloat(h1.xyz);
    if (!corner_ok || any(isnan(corner)) || any(isinf(corner))) {
        corner = float3(0, 0, 0);
    }
    uint3 empty = asuint(corner);
    if (n == 0 && entry != 0xffffffff) {
        uint4 h2;
        bool more = load16(32, h2);
        bottoms.Store4(entry * 32, uint4(ok ? h3.x : 0, h1.x, h1.y, h1.z));
        bottoms.Store4(entry * 32 + 16, uint4(h1.w, h2.x, h2.y, (ok && corner_ok && more) ? 1 : 0));
    }
    uint count = h0.w;
    uint first = h3.y >> 6;
    // VICTORY_HWRT_SHAPES: the header's bounds (dwords 4-9), and the census
    // of the decode itself (by its thread 0).
    uint4 hb = uint4(0, 0, 0, 0);
    bool hb_ok = (shapes != 0 || clean != 0) && load16(32, hb);
    float3 lo = asfloat(h1.xyz);
    float3 hi = float3(asfloat(h1.w), asfloat(hb.x), asfloat(hb.y));
    bool bounded = hb_ok && corner_ok && all(abs(lo) < 1e30) && all(abs(hi) < 1e30) && all(lo <= hi);
    if (shapes != 0 && n == 0) {
        uint o;
        census.InterlockedAdd(0, 1, o);
        if (!ok || count == 0 || !bounded) {
            census.InterlockedAdd(4, 1, o);
        }
    }
    // The node this thread decodes into slots 2n, 2n + 1.
    uint node = leaves != 0 ? first + n : n;
    bool leaf = ok && (h3.y & 63) == 0 && node >= first && node - first < count;
    uint w[16];
    [unroll] for (uint q = 0; q < 16; q++) {
        w[q] = 0;
    }
    if (leaf) {
        uint4 a;
        uint4 b;
        uint4 c;
        uint4 d;
        bool got = load16(node * 64, a);
        got = load16(node * 64 + 16, b) && got;
        got = load16(node * 64 + 32, c) && got;
        got = load16(node * 64 + 48, d) && got;
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
        w[8] = c.x; w[9] = c.y; w[10] = c.z; w[11] = c.w;
        w[12] = d.x; w[13] = d.y; w[14] = d.z; w[15] = d.w;
        leaf = got;
    }
    // VICTORY_HWRT_TRACE: empty slots spread over the geometry, no knot at
    // one corner (B-0201: NaN ones stayed in updatable structures).
    if (spread != 0) {
        if (leaf) {
            empty = uint3(w[0], w[1], w[2]);
        } else if (ok && count > 0) {
            uint4 q;
            if (load16((first + (node % count)) * 64, q)) {
                empty = q.xyz;
            }
        }
    }
    if (leaf) {
        emit_triangle(w, 0, 2 * n, lo, hi, bounded, empty);
    } else {
        put_point(2 * n, empty);
    }
    if (leaf && (w[12] & 0x80) != 0) {
        emit_triangle(w, 1, 2 * n + 1, lo, hi, bounded, empty);
    } else {
        put_point(2 * n + 1, empty);
    }
}
"#;

/// The pass's root signature and pipeline.
pub(crate) struct Decoder {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Decoder {}
// SAFETY: as above.
unsafe impl Sync for Decoder {}

pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Decoder> {
    let code = crate::hlsl::compile_compute("hwrt decode", SOURCE)?;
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
        Ok(Decoder { root, pso })
    }
}

/// One structure for the pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Job {
    /// The structure's byte offset in its first page, and its nodes.
    pub(crate) start: u32,
    pub(crate) nodes: u32,
    /// GPU addresses of the arena buffers its pages are in (at most
    /// [`ARENAS`]).
    pub(crate) arenas: Vec<u64>,
    /// Per page from the structure's first: arena slot, page offset.
    pub(crate) pages: Vec<[u32; 2]>,
    /// `VICTORY_HWRT_LEAVES` (v3, design 5a): leaf nodes decoded from the
    /// leaves' first (header dword 13), at most; 0: every node from the
    /// structure's start (v2).
    pub(crate) leaves: u32,
}

impl Job {
    /// The page table's bytes.
    pub(crate) fn table(&self) -> Vec<u8> {
        self.pages.iter().flat_map(|e| e.iter().flat_map(|w| w.to_le_bytes())).collect()
    }

    /// The nodes the pass decodes (two host primitives each).
    pub(crate) fn slots(&self) -> u32 {
        if self.leaves > 0 { self.leaves } else { self.nodes }
    }

    /// Bytes of its vertices.
    pub(crate) fn vertex_bytes(&self) -> u64 {
        2 * u64::from(self.slots()) * SLOT_BYTES
    }
}

/// Records the pass for `job`: its page table at GPU address `table`, its
/// vertices to GPU address `vertices` (in unordered access); with
/// `bottoms` (RT-4), the header's root and dwords 4-9 into entry `.1` of the
/// bottom levels' table at GPU address `.0` ([`super::put::ENTRY_BYTES`]
/// an entry, in unordered access).
///
/// # Safety
///
/// An open list; every address is of a live buffer of the sizes the job
/// names.
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, d: &Decoder, job: &Job, table: u64, vertices: u64, bottoms: Option<(u64, u32)>) {
    let entry = bottoms.map_or(super::put::NO_ENTRY, |b| b.1);
    // VICTORY_HWRT_SHAPES: the census's buffer (unused slot: the vertices, never written).
    let census = super::shapes::gpu();
    let constants = [
        job.slots(),
        job.start,
        job.pages.len() as u32,
        u32::from(job.leaves > 0),
        entry,
        u32::from(SPREAD_EMPTY.load(std::sync::atomic::Ordering::Relaxed)),
        u32::from(census.is_some()),
        super::clean_tris(),
    ];
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&d.root);
        list.SetPipelineState(&d.pso);
        list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        for k in 0..ARENAS {
            // An unused slot names one that is (never read: no entry has it).
            let at = job.arenas.get(k).or(job.arenas.first()).copied().unwrap_or(vertices);
            list.SetComputeRootUnorderedAccessView(1 + k as u32, at);
        }
        list.SetComputeRootUnorderedAccessView(1 + ARENAS as u32, vertices);
        list.SetComputeRootShaderResourceView(2 + ARENAS as u32, table);
        // Without an entry nothing is written there.
        list.SetComputeRootUnorderedAccessView(3 + ARENAS as u32, bottoms.map_or(vertices, |b| b.0));
        list.SetComputeRootUnorderedAccessView(4 + ARENAS as u32, census.unwrap_or(vertices));
        list.Dispatch(job.slots().div_ceil(GROUP), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror::tests::{BLAS_C, put_linear, scene};
    use super::super::mirror::{self, Memory};
    use super::*;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES, bytes: u64) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(1),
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
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap() };
        out.unwrap()
    }

    fn map(b: &ID3D12Resource) -> *mut u8 {
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of our own.
        unsafe { b.Map(0, None, Some(&mut data)).unwrap() };
        data.cast()
    }

    /// The card's decode of a structure that starts near the end of a page
    /// (its leaves on the next page, in another arena slot) equals the CPU
    /// model's linear reading bit for bit, NaN slots included. On the
    /// software adapter.
    #[test]
    fn the_card_decodes_as_the_model_reads() {
        let mut m = scene();
        put_linear(&mut m);
        for structure in [BLAS_C, super::super::mirror::tests::BLAS_A] {
            decode_case(&m, structure, 0);
        }
        // v3 (VICTORY_HWRT_LEAVES): from the leaves' first node, the same
        // slots; past the header's leaves zero-area (C: 3 leaves of 4 asked).
        for (structure, leaves) in [(BLAS_C, 4), (super::super::mirror::tests::BLAS_A, 2)] {
            decode_case(&m, structure, leaves);
        }
    }

    fn decode_case(m: &super::super::mirror::tests::Image, structure: u64, leaves: u32) {
        let nodes = 8u32;
        let want = mirror::linear_vertices(m, structure, 2 * nodes).unwrap();
        assert!(want.iter().any(Option::is_some), "{structure:#x}: no triangles in the model");
        // The structure's bytes, from the model's memory.
        let mut bytes = vec![0u8; nodes as usize * 64];
        for (k, chunk) in bytes.chunks_exact_mut(4).enumerate() {
            let mut w = [0u32];
            if m.read(structure + 4 * k as u64, &mut w) {
                chunk.copy_from_slice(&w[0].to_le_bytes());
            }
        }
        // Placed at 0xff00 of a page: header and nodes 1-3 in page 0 (arena
        // slot 2, at 0x20000 of the buffer), nodes 4-7 in page 1 (slot 5, at 0).
        let start = 0xff00u32;
        let arena_bytes = 0x30000usize;
        let mut arena = vec![0xEEu8; arena_bytes];
        arena[0x20000 + start as usize..0x30000].copy_from_slice(&bytes[..0x100]);
        arena[..bytes.len() - 0x100].copy_from_slice(&bytes[0x100..]);
        // SAFETY: a device and objects of our own on the software adapter.
        unsafe {
            let Ok(adapter) = crate::host::warp_adapter() else {
                eprintln!("no software adapter: not run");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("no software device: not run");
                return;
            }
            let device = device.unwrap();
            let d = make(&device).expect("the decode pass compiles");
            let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, arena_bytes as u64);
            std::ptr::copy_nonoverlapping(arena.as_ptr(), map(&upload), arena_bytes);
            let card = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, arena_bytes as u64);
            let base = card.GetGPUVirtualAddress();
            let job = Job {
                start,
                nodes,
                arenas: vec![base, base, base, base, base, base, base, base],
                pages: vec![[2, 0x20000], [5, 0]],
                leaves,
            };
            let table_bytes = job.table();
            let table = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
            std::ptr::copy_nonoverlapping(table_bytes.as_ptr(), map(&table), table_bytes.len());
            let out = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, job.vertex_bytes());
            let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, job.vertex_bytes());
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            use crate::host::transition;
            list.ResourceBarrier(&[transition(&card, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyBufferRegion(&card, 0, &upload, 0, arena_bytes as u64);
            list.ResourceBarrier(&[transition(&card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            // RT-4: entry 3 of a table of bottom levels gets the header.
            let entries = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, 256);
            let entries_back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 256);
            record(&list, &d, &job, table.GetGPUVirtualAddress(), out.GetGPUVirtualAddress(), Some((entries.GetGPUVirtualAddress(), 3)));
            list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &out, 0, job.vertex_bytes());
            list.ResourceBarrier(&[transition(&entries, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&entries_back, 0, &entries, 0, 256);
            list.Close().unwrap();
            let run: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(run)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            assert_eq!(WaitForSingleObject(event, 60_000), WAIT_OBJECT_0, "the software adapter did not finish");
            let _ = CloseHandle(event);
            assert!(device.GetDeviceRemovedReason().is_ok());
            let got = std::slice::from_raw_parts(map(&back).cast::<u32>(), 2 * job.slots() as usize * 9);
            // v3: slot k is v2's slot 2 * first + k.
            let mut elements = [0u32];
            assert!(m.read(structure + 52, &mut elements));
            let shift = if leaves > 0 { 2 * (elements[0] / 64) as usize } else { 0 };
            let want: Vec<Option<[[f32; 3]; 3]>> = (0..2 * job.slots() as usize).map(|k| want.get(shift + k).copied().flatten()).collect();
            let empty = mirror::empty_point(m, structure);
            for (slot, w) in want.iter().enumerate() {
                let expect: Vec<u32> = match w {
                    Some(v) => v.iter().flatten().map(|x| x.to_bits()).collect(),
                    None => [empty; 3].iter().flatten().map(|x| x.to_bits()).collect(),
                };
                assert_eq!(&got[9 * slot..9 * slot + 9], &expect[..], "{structure:#x} slot {slot}");
            }
            // The entry: the header's root and dwords 4-9, read.
            let entry = std::slice::from_raw_parts(map(&entries_back).cast::<u32>().add(8 * 3), 8);
            let mut header = [0u32; 10];
            assert!(m.read(structure + 16, &mut header[4..10]));
            assert!(m.read(structure + 48, &mut header[..1]));
            assert_eq!(entry, [header[0], header[4], header[5], header[6], header[7], header[8], header[9], 1], "{structure:#x}");
            // C's leaves are slots 6-11: nodes 3-5 (the linear test scene).
            if structure == BLAS_C && leaves == 0 {
                assert!(want[6].is_some() && want[11].is_some() && want[9].is_none());
            }
        }
    }
}
