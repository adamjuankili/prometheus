//! RT-4 (EXP-0035): the put pass. Words the host made of a structure
//! ([`super::direct`]) are stored into title memory on the card, where the
//! title's walks read it: the arenas of title memory by address
//! (`crate::memory`), through the same root views and page table as the
//! decode pass ([`super::decode`]).
//!
//! What only the card knows is filled in on the way: each instance node's
//! root (dword 14, low 30 bits) is its bottom level's header root, which the
//! decode pass left in the host's table of bottom levels (an entry per host
//! BLAS, 32 bytes: the root, the header's dwords 4-9, whether written); an
//! instance without an entry, or whose entry has no root, gets none
//! (`0x3fffffff`). Bits 30-31 stay as the host made them.

use windows::Win32::Graphics::Direct3D12::*;

use super::decode::{ARENAS, GROUP, Job};

/// Bytes of an entry of the bottom levels' table.
pub(crate) const ENTRY_BYTES: u64 = 32;
/// An instance whose bottom level has no entry.
pub(crate) const NO_ENTRY: u32 = 0xffff_ffff;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), SRV(t0), SRV(t1), SRV(t2), UAV(u8), SRV(t3)"
cbuffer Put : register(b0) {
    uint quads;     // 16-byte pieces of the structure
    uint start;     // the structure's byte offset in its first page
    uint pages;     // entries of the page table
    uint elements;  // byte offset of its instance nodes (0: none)
    uint mode;      // 0: put the words; 1: the boxes of one level (bounds pass)
    uint first;     // mode 1: the level's first box node in the tree
    uint count;     // mode 1: its box nodes
    uint unused;
};
RWByteAddressBuffer arena0 : register(u0);
RWByteAddressBuffer arena1 : register(u1);
RWByteAddressBuffer arena2 : register(u2);
RWByteAddressBuffer arena3 : register(u3);
RWByteAddressBuffer arena4 : register(u4);
RWByteAddressBuffer arena5 : register(u5);
RWByteAddressBuffer arena6 : register(u6);
RWByteAddressBuffer arena7 : register(u7);
ByteAddressBuffer table : register(t0);
ByteAddressBuffer words : register(t1);
ByteAddressBuffer entries : register(t2);
// Written by the decode pass in the same list (unordered access).
RWByteAddressBuffer bottoms : register(u8);

void arena_store(uint slot, uint at, uint4 v) {
    [forcecase] switch (slot) {
        case 0: arena0.Store4(at, v); break;
        case 1: arena1.Store4(at, v); break;
        case 2: arena2.Store4(at, v); break;
        case 3: arena3.Store4(at, v); break;
        case 4: arena4.Store4(at, v); break;
        case 5: arena5.Store4(at, v); break;
        case 6: arena6.Store4(at, v); break;
        case 7: arena7.Store4(at, v); break;
        default: break;
    }
}

// The bounds pass (mode 1): the boxes of one level of the host's top level.
ByteAddressBuffer tree : register(t3);

uint4 arena_load4(uint slot, uint at) {
    [forcecase] switch (slot) {
        case 0: return arena0.Load4(at);
        case 1: return arena1.Load4(at);
        case 2: return arena2.Load4(at);
        case 3: return arena3.Load4(at);
        case 4: return arena4.Load4(at);
        case 5: return arena5.Load4(at);
        case 6: return arena6.Load4(at);
        default: return arena7.Load4(at);
    }
}

bool place(uint offset, out uint slot, out uint at) {
    uint a = start + offset;
    uint page = a >> 16;
    slot = 0xff;
    at = 0;
    if (page >= pages) {
        return false;
    }
    uint2 t = table.Load2(page * 8);
    slot = t.x;
    at = t.y + (a & 0xffff);
    return t.x <= 7;
}

uint load_dword(uint offset) {
    uint s;
    uint at;
    if (!place(offset & ~15u, s, at)) {
        return 0x7fc00000;
    }
    uint4 v = arena_load4(s, at);
    uint k = (offset >> 2) & 3;
    return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w;
}

void store_dword(uint offset, uint value) {
    uint s;
    uint at;
    if (!place(offset & ~15u, s, at)) {
        return;
    }
    uint4 v = arena_load4(s, at);
    uint k = (offset >> 2) & 3;
    if (k == 0) { v.x = value; } else if (k == 1) { v.y = value; } else if (k == 2) { v.z = value; } else { v.w = value; }
    arena_store(s, at, v);
}

static const float WIDE = 1e30;

void child_box(uint child, out float3 lo, out float3 hi) {
    lo = float3(WIDE, WIDE, WIDE);
    hi = float3(-WIDE, -WIDE, -WIDE);
    if (child == 0xffffffff) {
        return;
    }
    if ((child & 0x80000000) != 0) {
        uint s = child & 0x7fffffff;
        uint e = entries.Load(4 * s);
        bool known = false;
        float3 bl = float3(0, 0, 0);
        float3 bh = float3(0, 0, 0);
        if (e != 0xffffffff) {
            uint4 a = bottoms.Load4(32 * e);
            uint4 b = bottoms.Load4(32 * e + 16);
            bl = asfloat(uint3(a.y, a.z, a.w));
            bh = asfloat(uint3(b.x, b.y, b.z));
            known = b.w != 0 && all(bl <= bh) && any(bl != bh) && all(abs(bl) < WIDE) && all(abs(bh) < WIDE);
        }
        if (!known) {
            lo = float3(-WIDE, -WIDE, -WIDE);
            hi = float3(WIDE, WIDE, WIDE);
            return;
        }
        uint node = elements + 128 * s;
        float m[12];
        [unroll] for (uint k = 0; k < 12; k++) {
            m[k] = asfloat(words.Load(node + 4 * k));
        }
        [unroll] for (uint c = 0; c < 8; c++) {
            float3 p = float3((c & 1) ? bh.x : bl.x, (c & 2) ? bh.y : bl.y, (c & 4) ? bh.z : bl.z);
            float3 q = float3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
                              m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                              m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
            lo = min(lo, q);
            hi = max(hi, q);
        }
        return;
    }
    // A lower box: the union of its four.
    uint offset = tree.Load(32 * child);
    [unroll] for (uint c = 0; c < 4; c++) {
        float3 l = asfloat(uint3(load_dword(offset + 16 + 24 * c), load_dword(offset + 20 + 24 * c), load_dword(offset + 24 + 24 * c)));
        float3 h = asfloat(uint3(load_dword(offset + 28 + 24 * c), load_dword(offset + 32 + 24 * c), load_dword(offset + 36 + 24 * c)));
        if (!any(isnan(l)) && !any(isnan(h))) {
            lo = min(lo, l);
            hi = max(hi, h);
        }
    }
}

void bounds(uint k) {
    if (k >= count) {
        return;
    }
    uint row = 32 * (first + k);
    uint offset = tree.Load(row);
    uint4 children = tree.Load4(row + 4);
    [unroll] for (uint c = 0; c < 4; c++) {
        uint child = c == 0 ? children.x : c == 1 ? children.y : c == 2 ? children.z : children.w;
        float3 lo;
        float3 hi;
        child_box(child, lo, hi);
        uint at = offset + 16 + 24 * c;
        bool none = child == 0xffffffff;
        store_dword(at, none ? 0x7fc00000 : asuint(lo.x));
        store_dword(at + 4, none ? 0x7fc00000 : asuint(lo.y));
        store_dword(at + 8, none ? 0x7fc00000 : asuint(lo.z));
        store_dword(at + 12, none ? 0x7fc00000 : asuint(hi.x));
        store_dword(at + 16, none ? 0x7fc00000 : asuint(hi.y));
        store_dword(at + 20, none ? 0x7fc00000 : asuint(hi.z));
    }
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (mode == 1) {
        bounds(id.x);
        return;
    }
    uint q = id.x;
    if (q >= quads) {
        return;
    }
    uint offset = q * 16;
    uint4 v = words.Load4(offset);
    // Dwords 12-15 of an instance node: its root from its bottom level.
    if (elements != 0 && offset >= elements && ((offset - elements) & 127) == 48) {
        uint e = entries.Load(4 * ((offset - elements) >> 7));
        uint root = 0x3fffffff;
        if (e != 0xffffffff) {
            uint r = bottoms.Load(32 * e);
            if ((int)r > 0) {
                root = r & 0x3fffffff;
            }
        }
        v.z = (v.z & 0xc0000000) | root;
    }
    uint a = start + offset;
    uint page = a >> 16;
    if (page >= pages) {
        return;
    }
    uint2 t = table.Load2(page * 8);
    if (t.x > 7) {
        return;
    }
    arena_store(t.x, t.y + (a & 0xffff), v);
}
"#;

/// The pass's root signature and pipeline.
pub(crate) struct Putter {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Putter {}
// SAFETY: as above.
unsafe impl Sync for Putter {}

pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Putter> {
    // DXC: the system compiler is slow over passes like this (see `load`).
    let code = crate::hlsl::dxc_compile_for("hwrt put", SOURCE, "main", "cs_6_0")?;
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
        Ok(Putter { root, pso })
    }
}

/// Records the pass: the structure `job` places (its `nodes` 64-byte nodes
/// from `job.start`) gets the words at GPU address `words` (`4 * 16 *
/// job.nodes` bytes); with `elements` (the instance nodes' byte offset,
/// 0: none) each instance node's root from `bottoms` by its entry in
/// `entries` (a u32 an instance).
///
/// # Safety
///
/// An open list; every address is of a live buffer of the sizes named; the
/// arenas and `bottoms` in a state shaders may write (their common state,
/// promoted, or unordered access).
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, p: &Putter, job: &Job, elements: u32, table: u64, words: u64, entries: u64, bottoms: u64) {
    let quads = 4 * job.nodes;
    let constants = [quads, job.start, job.pages.len() as u32, elements, 0, 0, 0, 0];
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&p.root);
        list.SetPipelineState(&p.pso);
        list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        for k in 0..ARENAS {
            // An unused slot names one that is (never written: no entry has it).
            let at = job.arenas.get(k).or(job.arenas.first()).copied().unwrap_or(0);
            list.SetComputeRootUnorderedAccessView(1 + k as u32, at);
        }
        let base = 1 + ARENAS as u32;
        list.SetComputeRootShaderResourceView(base, table);
        list.SetComputeRootShaderResourceView(base + 1, words);
        list.SetComputeRootShaderResourceView(base + 2, if elements == 0 { words } else { entries });
        // (Not read without instance nodes: any buffer that may be a view.)
        let first_arena = job.arenas.first().copied().unwrap_or(0);
        list.SetComputeRootUnorderedAccessView(base + 3, if elements == 0 { first_arena } else { bottoms });
        // (The tree is the bounds pass's; not read here.)
        list.SetComputeRootShaderResourceView(base + 4, words);
        list.Dispatch(quads.div_ceil(GROUP), 1, 1);
    }
}

/// The bounds pass over the top level the put pass wrote (`job`, its
/// instance nodes at `elements`): one dispatch a level of `tree` (rows of
/// 32 bytes: the box node's offset, its four children), lower levels first,
/// each box's children from their bottom levels' header bounds (the table
/// of bottom levels) turned by their transforms (the words), or the union
/// of a lower box's four; boxes that hold everything where a bottom level's
/// bounds are not known.
///
/// # Safety
///
/// As [`record`], after it on the same list.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_bounds(
    list: &ID3D12GraphicsCommandList,
    p: &Putter,
    job: &Job,
    elements: u32,
    table: u64,
    words: u64,
    entries: u64,
    bottoms: u64,
    tree: u64,
    levels: &[(u32, u32)],
) {
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&p.root);
        list.SetPipelineState(&p.pso);
        for k in 0..ARENAS {
            let at = job.arenas.get(k).or(job.arenas.first()).copied().unwrap_or(0);
            list.SetComputeRootUnorderedAccessView(1 + k as u32, at);
        }
        let base = 1 + ARENAS as u32;
        list.SetComputeRootShaderResourceView(base, table);
        list.SetComputeRootShaderResourceView(base + 1, words);
        list.SetComputeRootShaderResourceView(base + 2, entries);
        list.SetComputeRootUnorderedAccessView(base + 3, bottoms);
        list.SetComputeRootShaderResourceView(base + 4, tree);
        let uav = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        };
        for &(first, count) in levels {
            let c = [0, job.start, job.pages.len() as u32, elements, 1, first, count, 0];
            list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
            list.ResourceBarrier(&[uav()]);
            list.Dispatch(count.max(1).div_ceil(GROUP), 1, 1);
        }
        list.ResourceBarrier(&[uav()]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct::{self, Bottom};
    use super::super::mirror::tests::{BLAS_A, BLAS_B, ELEMENTS, Image, TLAS, scene};
    use super::super::mirror::{self, Memory};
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

    fn le(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The scene's descriptions of slots 0-2 and, in slot 3, one more of B
    /// whose bottom level has no entry.
    fn descs(m: &Image) -> Vec<super::super::check::Desc> {
        (0..4u64)
            .map(|slot| {
                let mut w = [0u32; 16];
                assert!(m.read(TLAS + u64::from(ELEMENTS) + 128 * slot.min(2), &mut w));
                let mut b = Vec::new();
                for k in 0..14 {
                    b.extend(w[k].to_le_bytes());
                }
                b.extend((u64::from(w[15]) << 8).to_le_bytes());
                super::super::check::Desc::parse(&b).unwrap()
            })
            .collect()
    }

    /// On the software adapter: the host's top level put across two pages
    /// of two arena slots (a page table as the decode pass has), its
    /// instances' roots from the bottom levels' table, is the CPU model's
    /// with the true roots, word for word; an instance without an entry has
    /// no root and keeps its translation-only bit.
    #[test]
    fn the_card_puts_the_models_top_level_with_the_roots_it_knows() {
        let m = scene();
        let descs = descs(&m);
        // What the host knows when it records: bottom levels with roots it
        // cannot see (a stand-in), no bounds.
        let made = direct::top(&descs, |b| Some(Bottom { root: Some(1), bounds: None }).filter(|_| b != 0));
        let want = direct::top(&descs[..3], |b| direct::bottom(&m, b));
        let bytes = 4 * made.words.len();
        assert!(bytes.is_multiple_of(64) && bytes > 0x100, "{bytes}");
        let start = 0xff00u32;
        let arena_bytes = 0x30000u64;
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
            let p = make(&device).expect("the put pass compiles");
            let card = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, arena_bytes);
            let base = card.GetGPUVirtualAddress();
            // Page 0 in slot 2 at 0x20000 of the buffer, page 1 in slot 5 at 0.
            let job = Job { start, nodes: (bytes / 64) as u32, arenas: vec![base; 8], pages: vec![[2, 0x20000], [5, 0]], leaves: 0 };
            let table = upload(&device, &job.table());
            let words = upload(&device, &le(&made.words));
            // Entries: A's is 0, B's 1; slot 3's bottom level has none.
            let entries = upload(&device, &le(&[0, 0, 1, NO_ENTRY]));
            let mut table_of_bottoms = vec![0u32; 16];
            table_of_bottoms[0] = mirror::header_root(&m, BLAS_A).unwrap().unwrap();
            table_of_bottoms[8] = mirror::header_root(&m, BLAS_B).unwrap().unwrap();
            let bottoms_up = upload(&device, &le(&table_of_bottoms));
            let bottoms = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, 256);
            let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, arena_bytes);
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            use crate::host::transition;
            list.CopyBufferRegion(&bottoms, 0, &bottoms_up, 0, 64);
            list.ResourceBarrier(&[transition(&bottoms, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            // The arena in its common state, promoted by the pass's views.
            record(
                &list,
                &p,
                &job,
                made.elements,
                table.GetGPUVirtualAddress(),
                words.GetGPUVirtualAddress(),
                entries.GetGPUVirtualAddress(),
                bottoms.GetGPUVirtualAddress(),
            );
            list.ResourceBarrier(&[transition(&card, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &card, 0, arena_bytes);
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
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let got = std::slice::from_raw_parts(data.cast::<u8>(), arena_bytes as usize);
            // The structure as the title reads it: page 0's part, then page 1's.
            let mut put = got[0x20000 + start as usize..0x30000].to_vec();
            put.extend_from_slice(&got[..bytes - 0x100]);
            let put: Vec<u32> = put.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            // Slots 0-2 and the header and boxes as the model with true roots
            // (the tree differs only in slot 3, which the model of three
            // leaves out: compare instance nodes of slots 0-2 and the roots).
            let node = |words: &[u32], elements: u32, s: usize| words[(elements / 4) as usize + 32 * s..][..32].to_vec();
            for s in 0..3 {
                let mut expect = node(&want.words, want.elements, s);
                let ours = node(&put, made.elements, s);
                // The parent's box node is where the bigger tree has it.
                expect[29] = ours[29];
                assert_eq!(ours, expect, "slot {s}");
            }
            let slot3 = node(&put, made.elements, 3);
            assert_eq!(slot3[14] & 0x3fff_ffff, 0x3fff_ffff, "no entry: no root");
            assert_eq!(slot3[14] >> 31, 1, "B's instance only translates");
            // Everything else as made.
            for (k, (&a, &b)) in put.iter().zip(&made.words).enumerate() {
                let in_node = k >= (made.elements / 4) as usize && (k - (made.elements / 4) as usize) % 32 == 14;
                if !in_node {
                    assert_eq!(a, b, "dword {k}");
                }
            }
            // The title's walk reads it: three instances with their roots.
            let mut image = scene();
            image.put(0x8_0000, &put);
            let t = mirror::read_tlas(&image, 0x8_0000).unwrap();
            assert_eq!(t.instances.iter().map(|i| i.root).collect::<Vec<_>>()[..3], [Some(1 << 3 | 5), Some(1 << 3 | 5), Some(1 << 3)]);
            assert_eq!(t.instances[3].root, None);
        }
    }
}
