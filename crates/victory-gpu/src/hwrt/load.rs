//! `VICTORY_HWRT_NATIVE_BUILD=1` (full RT-4, EXP-0115 route 1): the guest
//! bottom level written by the host from the title's build inputs, in
//! place of the title's builder. Each triangle gets a lone leaf in input
//! order (node `1 + t` for triangle `t`, EXP-0116's layout): dwords 0-8 its
//! three vertices (in [`SLOT_ORDER`]), 9-11 zero, 12 [`K11`], 13 its index
//! in its geometry (`-1` when a vertex's x is NaN), 14 `-1`, 15 `9` (`0`
//! when inactive). Node 0 is the header: version 6 with the bottom-level
//! mark, dword 3 the leaves, dword 12 the root (the first leaf), dword 13
//! the leaves' byte offset (64). The decode pass then reads it as it reads
//! the builder's (triangle `t` = host primitive `2 (t + 1)`).
//!
//! Title memory by address is read and written through root views of up to
//! [`super::decode::ARENAS`] copies and a table of `(page, copy, offset)`
//! sorted by page (vertex, index and transform data, and the structure).

use windows::Win32::Graphics::Direct3D12::*;

use super::decode::{ARENAS, GROUP};

/// Dword 12 of a lone leaf: the builder's k[11]: 1 in every lone leaf the
/// check's leaf probe saw (EXP-0115, B-0193, B-0194).
pub(crate) const K11: u32 = 1;
/// The input vertex in leaf slots 0, 1, 2 of a lone leaf (dword 15 = 9):
/// input order (the probe's leaves look so; the CPU cannot read the inputs).
pub(crate) const SLOT_ORDER: [u32; 3] = [0, 1, 2];

const LOAD_HEAD: &str = r#"
#define COHERENT
#define RS "RootConstants(num32BitConstants=20, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), SRV(t0)"
cbuffer G : register(b0) {
    uint triangles; uint first_leaf; uint entries; uint k11;
    uint vb_page; uint vb_off; uint stride; uint vformat;
    uint ib_page; uint ib_off; uint iformat; uint tr_page;
    uint tr_off; uint dest_page; uint dest_off; uint header;
    uint order0; uint order1; uint order2; uint unused;
};
"#;

/// Title memory by address (`entries` from the pass's constants).
const ACCESS: &str = r#"
COHERENT RWByteAddressBuffer a0 : register(u0);
COHERENT RWByteAddressBuffer a1 : register(u1);
COHERENT RWByteAddressBuffer a2 : register(u2);
COHERENT RWByteAddressBuffer a3 : register(u3);
COHERENT RWByteAddressBuffer a4 : register(u4);
COHERENT RWByteAddressBuffer a5 : register(u5);
COHERENT RWByteAddressBuffer a6 : register(u6);
COHERENT RWByteAddressBuffer a7 : register(u7);
// (page, copy, offset of the page in it, 0), sorted by page.
ByteAddressBuffer table : register(t0);

bool find(uint page, out uint slot, out uint offset) {
    uint lo = 0;
    uint hi = entries;
    slot = 0xff;
    offset = 0;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint4 e = table.Load4(16 * mid);
        if (e.x == page) {
            slot = e.y;
            offset = e.z;
            return e.y < 8;
        }
        if (e.x < page) { lo = mid + 1; } else { hi = mid; }
    }
    return false;
}

uint ld(uint page, uint off) {
    page += off >> 16;
    off &= 0xffff;
    uint s;
    uint o;
    if (!find(page, s, o)) {
        return 0;
    }
    uint at = o + off;
    [forcecase] switch (s) {
        case 0: return a0.Load(at);
        case 1: return a1.Load(at);
        case 2: return a2.Load(at);
        case 3: return a3.Load(at);
        case 4: return a4.Load(at);
        case 5: return a5.Load(at);
        case 6: return a6.Load(at);
        default: return a7.Load(at);
    }
}

void st(uint page, uint off, uint v) {
    page += off >> 16;
    off &= 0xffff;
    uint s;
    uint o;
    if (!find(page, s, o)) {
        return;
    }
    uint at = o + off;
    [forcecase] switch (s) {
        case 0: a0.Store(at, v); break;
        case 1: a1.Store(at, v); break;
        case 2: a2.Store(at, v); break;
        case 3: a3.Store(at, v); break;
        case 4: a4.Store(at, v); break;
        case 5: a5.Store(at, v); break;
        case 6: a6.Store(at, v); break;
        default: a7.Store(at, v); break;
    }
}
"#;

const LOAD_BODY: &str = r#"
float snorm16(uint x) {
    return max(float(int(x << 16) >> 16) / 32767.0, -1.0);
}

float3 vertex(uint i, out bool known) {
    uint off = vb_off + i * stride;
    known = true;
    [forcecase] switch (vformat) {
        case 6: return asfloat(uint3(ld(vb_page, off), ld(vb_page, off + 4), ld(vb_page, off + 8)));
        case 16: return float3(asfloat(ld(vb_page, off)), asfloat(ld(vb_page, off + 4)), 0.0);
        case 10: {
            uint a = ld(vb_page, off);
            uint b = ld(vb_page, off + 4);
            return float3(f16tof32(a & 0xffff), f16tof32(a >> 16), f16tof32(b & 0xffff));
        }
        case 34: {
            uint a = ld(vb_page, off);
            return float3(f16tof32(a & 0xffff), f16tof32(a >> 16), 0.0);
        }
        case 13: {
            uint a = ld(vb_page, off);
            uint b = ld(vb_page, off + 4);
            return float3(snorm16(a & 0xffff), snorm16(a >> 16), snorm16(b & 0xffff));
        }
        case 37: {
            uint a = ld(vb_page, off);
            return float3(snorm16(a & 0xffff), snorm16(a >> 16), 0.0);
        }
        case 2: return asfloat(uint3(ld(vb_page, off), ld(vb_page, off + 4), ld(vb_page, off + 8)));
        case 11: {
            uint a = ld(vb_page, off);
            uint b = ld(vb_page, off + 4);
            return float3(a & 0xffff, a >> 16, b & 0xffff) / 65535.0;
        }
        case 35: {
            uint a = ld(vb_page, off);
            return float3(float(a & 0xffff) / 65535.0, float(a >> 16) / 65535.0, 0.0);
        }
        case 28: {
            uint a = ld(vb_page, off);
            return float3(a & 0xff, (a >> 8) & 0xff, (a >> 16) & 0xff) / 255.0;
        }
        case 49: {
            uint a = ld(vb_page, off);
            return float3(float(a & 0xff) / 255.0, float((a >> 8) & 0xff) / 255.0, 0.0);
        }
        case 31: {
            uint a = ld(vb_page, off);
            return float3(max(float(int(a << 24) >> 24) / 127.0, -1.0), max(float(int(a << 16) >> 24) / 127.0, -1.0), max(float(int(a << 8) >> 24) / 127.0, -1.0));
        }
        case 51: {
            uint a = ld(vb_page, off);
            return float3(max(float(int(a << 24) >> 24) / 127.0, -1.0), max(float(int(a << 16) >> 24) / 127.0, -1.0), 0.0);
        }
        case 24: {
            uint a = ld(vb_page, off);
            return float3(a & 0x3ff, (a >> 10) & 0x3ff, (a >> 20) & 0x3ff) / 1023.0;
        }
        default:
            known = false;
            return float3(0, 0, 0);
    }
}

uint index(uint k) {
    if (iformat == 42 || iformat == 39) {
        return ld(ib_page, ib_off + 4 * k);
    }
    if (iformat == 57 || iformat == 53) {
        uint b = ib_off + 2 * k;
        uint w = ld(ib_page, b & ~3u);
        return (b & 2) != 0 ? w >> 16 : w & 0xffff;
    }
    return k;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint t = id.x;
    if (header != 0xffffffff && t == 0) {
        uint h = dest_off;
        st(dest_page, h, 6u | 0x80000000u);
        [unroll] for (uint q = 1; q < 16; q++) {
            st(dest_page, h + 4 * q, 0);
        }
        st(dest_page, h + 12, header);
        st(dest_page, h + 48, header > 0 ? (1u << 3) : 0u);
        st(dest_page, h + 52, 64);
    }
    if (t >= triangles) {
        return;
    }
    float3 p[3];
    bool ok = true;
    [unroll] for (uint c = 0; c < 3; c++) {
        bool known;
        p[c] = vertex(index(3 * t + c), known);
        ok = ok && known;
    }
    if (tr_page != 0xffffffff) {
        float m[12];
        [unroll] for (uint k = 0; k < 12; k++) {
            m[k] = asfloat(ld(tr_page, tr_off + 4 * k));
        }
        [unroll] for (uint c = 0; c < 3; c++) {
            float3 v = p[c];
            p[c] = float3(m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3],
                          m[4] * v.x + m[5] * v.y + m[6] * v.z + m[7],
                          m[8] * v.x + m[9] * v.y + m[10] * v.z + m[11]);
        }
    }
    bool active = ok && !isnan(p[0].x) && !isnan(p[1].x) && !isnan(p[2].x);
    uint leaf = dest_off + 64 * (first_leaf + t);
    uint order[3] = { order0, order1, order2 };
    [unroll] for (uint s = 0; s < 3; s++) {
        float3 v = p[order[s]];
        st(dest_page, leaf + 12 * s, asuint(v.x));
        st(dest_page, leaf + 12 * s + 4, asuint(v.y));
        st(dest_page, leaf + 12 * s + 8, asuint(v.z));
    }
    st(dest_page, leaf + 36, 0);
    st(dest_page, leaf + 40, 0);
    st(dest_page, leaf + 44, 0);
    st(dest_page, leaf + 48, k11 & ~0x80u);
    st(dest_page, leaf + 52, active ? t : 0xffffffff);
    st(dest_page, leaf + 56, 0xffffffff);
    st(dest_page, leaf + 60, active ? 9u : 0u);
}
"#;

/// The tree pass: levels of 32-bit box nodes (two node slots each) over the
/// leaves, lower first, for the walks that stay emulated: a node's children
/// are four leaves (their triangles' boxes) or four nodes of the level below
/// (the union of their boxes); the root (the one node of the last level)
/// writes the header's bounds and root too. A pass of its own with loops, not
/// unrolled: every unrolled access is a page search and an eight-way switch,
/// and with those the load pass grew past what the driver compiles quickly
/// (217 s to run its test on the card) and what the software adapter runs
/// right. `mode` 0: level `level` only, a thread a node; 1: one group walks
/// from level `level` up to the root, a device-memory barrier between levels
/// (no barrier between dispatches a level: B-0208/B-0209, the host's mirror
/// work went from 7 to 18 ms with a dispatch and a barrier a level).
const TREE_HEAD: &str = r#"
// Levels in one group read what other threads of it wrote.
#define COHERENT globallycoherent
#define RS "RootConstants(num32BitConstants=8, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), SRV(t0)"
cbuffer G : register(b0) {
    uint triangles; uint entries; uint dest_page; uint dest_off;
    uint mode; uint level; uint pad0; uint pad1;
};
"#;

/// The tree pass's threads a group.
pub(crate) const TREE_GROUP: u32 = 256;

const TREE_BODY: &str = r#"
static const uint NONE = 0xffffffff;

float3 load3(uint at) {
    float3 v;
    [loop] for (uint j = 0; j < 3; j++) {
        v[j] = asfloat(ld(dest_page, at + 4 * j));
    }
    return v;
}

void store3(uint at, float3 v) {
    [loop] for (uint j = 0; j < 3; j++) {
        st(dest_page, at + 4 * j, asuint(v[j]));
    }
}

// Level `n`: its first node and nodes, its children's first node and count
// (`tree_levels` on the host).
void level_of(uint n, out uint first, out uint count, out uint child_first, out uint child_count) {
    child_first = 1;
    child_count = triangles;
    first = triangles + 1;
    count = (triangles + 3) / 4;
    [loop] for (uint i = 0; i < n; i++) {
        child_first = first;
        child_count = count;
        first += 2 * count;
        count = (count + 3) / 4;
    }
}

// Node `k` of a level.
void box_node(uint k, uint first, uint count, uint child_first, uint child_count, bool leaves) {
    uint node = first + 2 * k;
    uint at = dest_off + 64 * node;
    float3 all_lo = float3(1e30, 1e30, 1e30);
    float3 all_hi = float3(-1e30, -1e30, -1e30);
    [loop] for (uint c = 0; c < 4; c++) {
        uint ci = 4 * k + c;
        uint pointer = NONE;
        float3 lo = asfloat(uint3(0x7fc00000u, 0x7fc00000u, 0x7fc00000u));
        float3 hi = lo;
        float3 ul = float3(1e30, 1e30, 1e30);
        float3 uh = float3(-1e30, -1e30, -1e30);
        bool any_box = false;
        if (ci < child_count && leaves) {
            // A leaf: its triangle's box, unless inactive (dword 15 = 0).
            uint leaf = child_first + ci;
            uint l = dest_off + 64 * leaf;
            if (ld(dest_page, l + 60) != 0) {
                [loop] for (uint q = 0; q < 3; q++) {
                    float3 v = load3(l + 12 * q);
                    ul = min(ul, v);
                    uh = max(uh, v);
                }
                any_box = true;
                pointer = leaf << 3;
            }
        } else if (ci < child_count) {
            // A box node of the level below: the union of its children's boxes.
            uint child = child_first + 2 * ci;
            uint b0 = dest_off + 64 * child + 16;
            [loop] for (uint q = 0; q < 4; q++) {
                float3 l2 = load3(b0 + 24 * q);
                float3 h2 = load3(b0 + 24 * q + 12);
                if (!any(isnan(l2)) && !any(isnan(h2))) {
                    ul = min(ul, l2);
                    uh = max(uh, h2);
                    any_box = true;
                }
            }
            if (any_box) {
                pointer = (child << 3) | 5;
            }
        }
        if (any_box) {
            lo = ul;
            hi = uh;
            all_lo = min(all_lo, lo);
            all_hi = max(all_hi, hi);
        }
        st(dest_page, at + 4 * c, pointer);
        store3(at + 16 + 24 * c, lo);
        store3(at + 28 + 24 * c, hi);
    }
    // The root (the one node of the last level): its bounds and pointer into
    // the header (dwords 4-9, 12).
    if (count == 1) {
        store3(dest_off + 16, all_lo);
        store3(dest_off + 28, all_hi);
        st(dest_page, dest_off + 48, (node << 3) | 5);
    }
}

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint first;
    uint count;
    uint child_first;
    uint child_count;
    level_of(level, first, count, child_first, child_count);
    if (mode == 0) {
        if (id.x < count) {
            box_node(id.x, first, count, child_first, child_count, level == 0);
        }
        return;
    }
    bool leaves = level == 0;
    [loop] while (true) {
        for (uint k = gi; k < count; k += 256) {
            box_node(k, first, count, child_first, child_count, leaves);
        }
        if (count <= 1) {
            break;
        }
        DeviceMemoryBarrierWithGroupSync();
        child_first = first;
        child_count = count;
        first += 2 * count;
        count = (count + 3) / 4;
        leaves = false;
    }
}
"#;

/// The passes' root signatures and pipelines: the load pass, the tree pass.
pub(crate) struct Loader {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) tree_root: ID3D12RootSignature,
    pub(crate) tree_pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Loader {}
// SAFETY: as above.
unsafe impl Sync for Loader {}

/// A compute pipeline from compiled code with its root signature inside.
fn pipeline(device: &ID3D12Device, code: &[u8]) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    // SAFETY: the compiled code's own bytes; the root signature is inside it.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        Ok((root, pso))
    }
}

pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Loader> {
    // DXC: the system compiler takes some 35 s over this pass (its loads and
    // stores inlined everywhere), long enough to stall the title in the
    // builder call that makes the card (B-0195, B-0196: the title crashed).
    let code = crate::hlsl::dxc_compile_for("hwrt load", &[LOAD_HEAD, ACCESS, LOAD_BODY].concat(), "main", "cs_6_0")?;
    let (root, pso) = pipeline(device, &code)?;
    let code = crate::hlsl::dxc_compile_for("hwrt tree", &[TREE_HEAD, ACCESS, TREE_BODY].concat(), "main", "cs_6_0")?;
    let (tree_root, tree_pso) = pipeline(device, &code)?;
    Ok(Loader { root, pso, tree_root, tree_pso })
}

/// Where title memory is on the card for the pass: the copies (at most
/// [`ARENAS`]) and `(page, copy, offset)` sorted by page.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Pages {
    pub(crate) copies: Vec<u64>,
    pub(crate) entries: Vec<[u32; 4]>,
}

impl Pages {
    /// Adds the pages of `[start, start + len)` as `crate::memory::on_card`
    /// found them (`copies`, per page from the first: copy slot, offset);
    /// false when more than [`ARENAS`] copies would be needed.
    pub(crate) fn add(&mut self, start: u64, copies: &[u64], pages: &[[u32; 2]]) -> bool {
        for (k, p) in pages.iter().enumerate() {
            let Some(&gpu) = copies.get(p[0] as usize) else { continue };
            let slot = match self.copies.iter().position(|&c| c == gpu) {
                Some(s) => s,
                None if self.copies.len() < ARENAS => {
                    self.copies.push(gpu);
                    self.copies.len() - 1
                }
                None => return false,
            };
            let page = (start >> 16) as u32 + k as u32;
            if !self.entries.iter().any(|e| e[0] == page) {
                self.entries.push([page, slot as u32, p[1], 0]);
            }
        }
        self.entries.sort_unstable_by_key(|e| e[0]);
        true
    }

    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.entries.iter().flat_map(|e| e.iter().flat_map(|w| w.to_le_bytes())).collect()
    }
}

/// One geometry's dispatch: its triangles from leaf `first_leaf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub(crate) triangles: u32,
    pub(crate) first_leaf: u32,
    pub(crate) vertex_buffer: u64,
    pub(crate) stride: u32,
    pub(crate) vertex_format: u32,
    pub(crate) index_buffer: u64,
    pub(crate) index_format: u32,
    /// 0: none.
    pub(crate) transform: u64,
}

/// Records one geometry's dispatch into the structure at title address
/// `dest`; `header`: the structure's leaves when this dispatch writes the
/// header too.
///
/// # Safety
///
/// An open list; `table` holds `pages.entries`; the copies live and in a
/// state shaders may read and write.
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, l: &Loader, pages: &Pages, table: u64, dest: u64, g: &Geometry, header: Option<u32>) {
    let split = |a: u64| ((a >> 16) as u32, (a & 0xffff) as u32);
    let (vb_page, vb_off) = split(g.vertex_buffer);
    let (ib_page, ib_off) = split(g.index_buffer);
    let (tr_page, tr_off) = if g.transform == 0 { (u32::MAX, 0) } else { split(g.transform) };
    let (dest_page, dest_off) = split(dest);
    let c = [
        g.triangles, g.first_leaf, pages.entries.len() as u32, K11,
        vb_page, vb_off, g.stride, g.vertex_format,
        ib_page, ib_off, g.index_format, tr_page,
        tr_off, dest_page, dest_off, header.unwrap_or(u32::MAX),
        SLOT_ORDER[0], SLOT_ORDER[1], SLOT_ORDER[2], 0,
    ];
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&l.root);
        list.SetPipelineState(&l.pso);
        list.SetComputeRoot32BitConstants(0, c.len() as u32, c.as_ptr().cast(), 0);
        for k in 0..ARENAS {
            list.SetComputeRootUnorderedAccessView(1 + k as u32, pages.copies.get(k).or(pages.copies.first()).copied().unwrap_or(0));
        }
        list.SetComputeRootShaderResourceView(1 + ARENAS as u32, table);
        list.Dispatch(g.triangles.max(1).div_ceil(GROUP), 1, 1);
    }
}


/// The box levels over `triangles` lone leaves (nodes 1..=triangles), lower
/// first, each `(first node, nodes, child level's first node, its count,
/// children are leaves)`: box32 nodes (two node slots each) after the leaves,
/// four children a node in input order. None for no triangles.
pub(crate) fn tree_levels(triangles: u32) -> Vec<(u32, u32, u32, u32, bool)> {
    let mut out = Vec::new();
    let (mut next, mut child_first, mut child_count, mut leaves) = (triangles + 1, 1, triangles, true);
    while child_count > 0 {
        let count = child_count.div_ceil(4);
        out.push((next, count, child_first, child_count, leaves));
        if count == 1 {
            break;
        }
        child_first = next;
        child_count = count;
        next += 2 * count;
        leaves = false;
    }
    out
}

/// The 64-byte nodes a structure of `triangles` lone leaves takes with its
/// box tree (header, leaves, boxes).
pub(crate) fn nodes_with_tree(triangles: u32) -> u32 {
    1 + triangles + 2 * tree_levels(triangles).iter().map(|l| l.1).sum::<u32>()
}

/// Structures of at most this many triangles get their whole tree from one
/// group (four leaf-level nodes a thread at most); larger ones their leaf
/// level from a dispatch of its own first.
pub(crate) const ONE_GROUP_TRIANGLES: u32 = 16 * TREE_GROUP;

/// Records the box tree over the leaves the load pass wrote at `dest` (after
/// [`record`] and a barrier on the same list): one group from the leaves up,
/// or for a large structure its leaf level wide and then one group; the
/// root's bounds and pointer go into the header. A barrier behind it.
///
/// # Safety
///
/// As [`record`].
pub(crate) unsafe fn record_tree(list: &ID3D12GraphicsCommandList, l: &Loader, pages: &Pages, table: u64, dest: u64, triangles: u32) {
    let levels = tree_levels(triangles);
    let Some(&(_, leaf_nodes, ..)) = levels.first() else { return };
    let (dest_page, dest_off) = ((dest >> 16) as u32, (dest & 0xffff) as u32);
    let entries = pages.entries.len() as u32;
    let uav = || D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    };
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&l.tree_root);
        list.SetPipelineState(&l.tree_pso);
        for k in 0..ARENAS {
            list.SetComputeRootUnorderedAccessView(1 + k as u32, pages.copies.get(k).or(pages.copies.first()).copied().unwrap_or(0));
        }
        list.SetComputeRootShaderResourceView(1 + ARENAS as u32, table);
        let mut from = 0u32;
        if triangles > ONE_GROUP_TRIANGLES {
            let c = [triangles, entries, dest_page, dest_off, 0, 0, 0, 0];
            list.SetComputeRoot32BitConstants(0, c.len() as u32, c.as_ptr().cast(), 0);
            list.Dispatch(leaf_nodes.div_ceil(TREE_GROUP), 1, 1);
            list.ResourceBarrier(&[uav()]);
            from = 1;
        }
        if (from as usize) < levels.len() {
            let c = [triangles, entries, dest_page, dest_off, 1, from, 0, 0];
            list.SetComputeRoot32BitConstants(0, c.len() as u32, c.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
        }
        list.ResourceBarrier(&[uav()]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::decode;
    use super::*;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, bytes: u64) -> ID3D12Resource {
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
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap() };
        out.unwrap()
    }

    fn upload(device: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
        let b = buffer(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, bytes.len() as u64);
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of at least that size.
        unsafe {
            b.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
        }
        b
    }

    /// Structure words from title address `.0` on, for the title's walk.
    struct Words<'a>(u64, &'a [u32]);

    impl super::super::mirror::Memory for Words<'_> {
        fn read(&self, at: u64, out: &mut [u32]) -> bool {
            let Some(k) = at.checked_sub(self.0).map(|b| (b / 4) as usize) else { return false };
            match self.1.get(k..k + out.len()) {
                Some(x) => {
                    out.copy_from_slice(x);
                    true
                }
                None => false,
            }
        }
    }

    /// An instance of the bottom level at `blas` with root `root`, untransformed.
    fn instance(blas: u64, root: u32) -> super::super::mirror::Instance {
        super::super::mirror::Instance {
            slot: 0,
            pointer: 6,
            mask: 0xff,
            flags: 0,
            contribution: 0,
            root: Some(root),
            blas,
            translation_only: true,
            fixed: false,
            world_to_object: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            words: [0; 13],
        }
    }

    /// On the software adapter: two indexed triangles (16-bit indices, one
    /// with a NaN vertex) loaded into a structure in another copy; the decode
    /// pass then gives triangle 0 at host primitive 2, its vertices in the
    /// slot order, and the NaN one inactive.
    #[test]
    fn the_load_pass_writes_lone_leaves_the_decode_reads() {
        let positions: [[f32; 3]; 4] = [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 3.0, 1.0], [f32::NAN, 0.0, 0.0]];
        let mut input = vec![0u8; 0x10000];
        for (k, p) in positions.iter().enumerate() {
            for c in 0..3 {
                input[12 * k + 4 * c..12 * k + 4 * c + 4].copy_from_slice(&p[c].to_le_bytes());
            }
        }
        for (k, i) in [0u16, 1, 2, 0, 1, 3].iter().enumerate() {
            input[0x100 + 2 * k..0x102 + 2 * k].copy_from_slice(&i.to_le_bytes());
        }
        // Title addresses: inputs in page 0x50, the structure at page 0x60 + 0x100.
        let (vb, ib, dest) = (0x50u64 << 16, (0x50u64 << 16) + 0x100, (0x60u64 << 16) + 0x100);
        // SAFETY: objects of our own on the software adapter.
        unsafe {
            let Ok(adapter) = crate::host::warp_adapter() else {
                eprintln!("no software adapter: not run");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let began = std::time::Instant::now();
            let loader = make(&device).expect("the load pass compiles");
            eprintln!("load and tree passes made in {:?}", began.elapsed());
            let decoder = decode::make(&device).expect("the decode pass compiles");
            let inputs = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 0x10000);
            let structure = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 0x10000);
            let input_up = upload(&device, &input);
            let mut pages = Pages::default();
            assert!(pages.add(vb, &[inputs.GetGPUVirtualAddress()], &[[0, 0]]));
            assert!(pages.add(dest, &[structure.GetGPUVirtualAddress()], &[[0, 0]]));
            let table = upload(&device, &pages.bytes());
            let g = Geometry { triangles: 2, first_leaf: 1, vertex_buffer: vb, stride: 12, vertex_format: 6, index_buffer: ib, index_format: 57, transform: 0 };
            let job = decode::Job { start: 0x100, nodes: 3, arenas: vec![structure.GetGPUVirtualAddress()], pages: vec![[0, 0]], leaves: 0 };
            let dtable = upload(&device, &job.table());
            let out = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, job.vertex_bytes());
            let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, job.vertex_bytes());
            let words_back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 0x100 + 320);
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            use crate::host::transition;
            list.CopyBufferRegion(&inputs, 0, &input_up, 0, 0x10000);
            list.ResourceBarrier(&[transition(&inputs, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            record(&list, &loader, &pages, table.GetGPUVirtualAddress(), dest, &g, Some(2));
            let uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
            };
            list.ResourceBarrier(&[uav]);
            record_tree(&list, &loader, &pages, table.GetGPUVirtualAddress(), dest, 2);
            decode::record(&list, &decoder, &job, dtable.GetGPUVirtualAddress(), out.GetGPUVirtualAddress(), None);
            list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &out, 0, job.vertex_bytes());
            list.ResourceBarrier(&[transition(&structure, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&words_back, 0, &structure, 0, 0x100 + 320);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            assert_eq!(WaitForSingleObject(event, 60_000), WAIT_OBJECT_0);
            assert!(device.GetDeviceRemovedReason().is_ok(), "device removed: {:?}", device.GetDeviceRemovedReason());
            eprintln!("made and ran in {:?}", began.elapsed());
            let _ = CloseHandle(event);
            let mut data = std::ptr::null_mut();
            words_back.Map(0, None, Some(&mut data)).unwrap();
            let w = std::slice::from_raw_parts(data.cast::<u32>().add(0x40), 80);
            // The root: the box node after the leaves (node 3), the header's
            // bounds the active triangle'"'"'s.
            assert_eq!((w[0], w[3], w[12], w[13]), (6 | 0x8000_0000, 2, 3 << 3 | 5, 64), "header");
            assert_eq!(&w[4..10], &[0.0f32, 0.0, 1.0, 2.0, 3.0, 1.0].map(f32::to_bits)[..], "header bounds");
            assert_eq!(&w[48..52], &[1 << 3, u32::MAX, u32::MAX, u32::MAX], "box children: the active leaf");
            assert_eq!(&w[52..58], &[0.0f32, 0.0, 1.0, 2.0, 3.0, 1.0].map(f32::to_bits)[..], "its box");
            // The title's own walk (the software model the emulated walkers follow) finds the
            // triangle through the box root, and nothing outside it.
            let instance = instance(dest, w[12]);
            let walk = |origin: [f32; 3]| super::super::mirror::walk_instance(&Words(dest, w), &instance, origin, [0.0, 0.0, 1.0], 1e30, 0);
            let hit = walk([0.5, 0.5, -5.0]).expect("the walk reads the structure").expect("a hit");
            assert!(hit.triangle == 1 << 3 && (hit.t - 6.0).abs() < 1e-4, "the walk's hit: leaf 1 (triangle 0) at 6, not {:?}", (hit.triangle, hit.t));
            assert!(walk([5.0, 5.0, -5.0]).expect("the walk reads the structure").is_none(), "a miss outside the box");
            assert_eq!(tree_levels(2), [(3, 1, 1, 2, true)]);
            assert_eq!((tree_levels(5), nodes_with_tree(5)), (vec![(6, 2, 1, 5, true), (10, 1, 6, 2, false)], 1 + 5 + 6));
            assert_eq!((w[16 + 12], w[16 + 13], w[16 + 14], w[16 + 15]), (K11 & !0x80, 0, u32::MAX, 9), "leaf 0");
            assert_eq!((w[32 + 13], w[32 + 15]), (u32::MAX, 0), "the NaN triangle is inactive");
            back.Map(0, None, Some(&mut data)).unwrap();
            let v = std::slice::from_raw_parts(data.cast::<f32>(), 6 * 9);
            let expect: Vec<f32> = SLOT_ORDER.iter().flat_map(|&s| positions[s as usize]).collect();
            assert_eq!(&v[18..27], &expect[..], "triangle 0 at host primitive 2");
        }
    }

    /// On the software adapter: 5000 triangles without indices over several
    /// pages (some inactive), past [`ONE_GROUP_TRIANGLES`]: the leaf level
    /// from a dispatch of its own, the six levels above from one group. The
    /// header's bounds are the active triangles', and the title's walk finds
    /// each sampled triangle through the tree (and nothing for an inactive one).
    #[test]
    fn the_tree_pass_boxes_a_large_structure_for_the_title_s_walk() {
        const N: u32 = 5000;
        let corner = |t: u32| (f32::from((t % 100) as u16), f32::from((t / 100) as u16), 1.0 + (t % 7) as f32 * 0.25);
        let inactive = |t: u32| t % 97 == 5;
        let mut input = Vec::with_capacity(36 * N as usize);
        for t in 0..N {
            let (x, y, z) = corner(t);
            let first = if inactive(t) { f32::NAN } else { x };
            for p in [[first, y, z], [x + 0.9, y, z], [x, y + 0.9, z]] {
                for c in p {
                    input.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        let in_pages = (input.len() as u64).div_ceil(0x10000);
        input.resize((in_pages * 0x10000) as usize, 0);
        let nodes = nodes_with_tree(N);
        let bytes = 0x100 + 64 * u64::from(nodes);
        let out_pages = bytes.div_ceil(0x10000);
        let (vb, dest) = (0x50u64 << 16, (0x100u64 << 16) + 0x100);
        assert_eq!(tree_levels(N).len(), 7);
        // SAFETY: objects of our own on the software adapter.
        unsafe {
            let Ok(adapter) = crate::host::warp_adapter() else {
                eprintln!("no software adapter: not run");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let loader = make(&device).expect("the load pass compiles");
            let inputs = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, input.len() as u64);
            let structure = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, out_pages * 0x10000);
            let input_up = upload(&device, &input);
            let mut pages = Pages::default();
            let spread = |n: u64| (0..n).map(|k| [0, (k * 0x10000) as u32]).collect::<Vec<_>>();
            assert!(pages.add(vb, &[inputs.GetGPUVirtualAddress()], &spread(in_pages)));
            assert!(pages.add(dest, &[structure.GetGPUVirtualAddress()], &spread(out_pages)));
            let table = upload(&device, &pages.bytes());
            let g = Geometry { triangles: N, first_leaf: 1, vertex_buffer: vb, stride: 12, vertex_format: 6, index_buffer: 0, index_format: 0, transform: 0 };
            let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, bytes);
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            use crate::host::transition;
            list.CopyBufferRegion(&inputs, 0, &input_up, 0, input.len() as u64);
            list.ResourceBarrier(&[transition(&inputs, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            record(&list, &loader, &pages, table.GetGPUVirtualAddress(), dest, &g, Some(N));
            let uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
            };
            list.ResourceBarrier(&[uav]);
            record_tree(&list, &loader, &pages, table.GetGPUVirtualAddress(), dest, N);
            list.ResourceBarrier(&[transition(&structure, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &structure, 0, bytes);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            assert_eq!(WaitForSingleObject(event, 120_000), WAIT_OBJECT_0);
            assert!(device.GetDeviceRemovedReason().is_ok());
            let _ = CloseHandle(event);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let w = std::slice::from_raw_parts(data.cast::<u32>().add(0x40), 16 * nodes as usize);
            // The header: N leaves, the root the one node of the last level, the active
            // triangles' bounds.
            let root_node = tree_levels(N).last().unwrap().0;
            assert_eq!((w[0], w[3], w[12]), (6 | 0x8000_0000, N, root_node << 3 | 5), "header");
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for t in (0..N).filter(|&t| !inactive(t)) {
                let (x, y, z) = corner(t);
                for (k, (a, b)) in [(x, x + 0.9), (y, y + 0.9), (z, z)].into_iter().enumerate() {
                    lo[k] = lo[k].min(a);
                    hi[k] = hi[k].max(b);
                }
            }
            let bounds: Vec<f32> = w[4..10].iter().map(|&b| f32::from_bits(b)).collect();
            assert_eq!(bounds, [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]], "header bounds");
            let instance = instance(dest, w[12]);
            for t in (0..N).step_by(13) {
                let (x, y, z) = corner(t);
                let hit = super::super::mirror::walk_instance(&Words(dest, w), &instance, [x + 0.2, y + 0.2, -5.0], [0.0, 0.0, 1.0], 1e30, 0)
                    .expect("the walk reads the structure");
                if inactive(t) {
                    assert!(hit.is_none(), "triangle {t} is inactive: {hit:?}");
                } else {
                    let hit = hit.unwrap_or_else(|| panic!("triangle {t}: no hit"));
                    assert!(hit.triangle == (1 + t) << 3 && (hit.t - (z + 5.0)).abs() < 1e-3, "triangle {t}: {:?}", (hit.triangle, hit.t));
                }
            }
        }
    }
}
