//! `VICTORY_HWRT_SLOTS=1` (native ray tracing, RT-1): the host instances'
//! `InstanceID` from the guest top level the title's builder made.
//!
//! The title's builder orders the instance nodes of a top level itself and
//! may give one instance several nodes (0.4.1, B-0140/B-0141: 5,189 nodes
//! for 3,914 descriptions, every one of them a description's content, node
//! dword 28 = that description's index, slot = index for 96). The walk's
//! injected instance pointer is made from `InstanceID`, so `InstanceID` must
//! be a slot whose node is the instance's, not the description's index.
//!
//! At the builder's place, after its dispatches, a pass of three steps over
//! the guest top level on the card (the decode pass's root views and page
//! table, [`super::decode`]):
//!
//! 0. per description, its slot: none (`0xffffffff`);
//! 1. per slot the top level can hold (the size the builder told the title):
//!    the node at the header's elements offset (dword 13) plus 128 bytes a
//!    slot; when its dword 28 names a description whose transform (dwords
//!    0-11), id (dword 12 low 24 bits) and bottom level (dword 15 x 256) it
//!    holds, the lowest such slot is that description's (nodes past the
//!    builder's last are left from earlier builds: either another instance,
//!    which does not hold the content, or this one at a higher slot);
//! 2. per description, its host instance's `InstanceID` (the description's
//!    dword 12 low 24 bits) becomes that slot, or its mask 0 when no node
//!    holds it (the title's walk could not reach it either).

use windows::Win32::Graphics::Direct3D12::*;

use super::decode::{ARENAS, GROUP, Job};

/// A description without a node.
pub(crate) const NONE: u32 = 0xffff_ffff;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), SRV(t0), SRV(t1), UAV(u8), UAV(u9)"
cbuffer C : register(b0) {
    uint count;   // descriptions
    uint start;   // the top level's byte offset in its first page
    uint pages;   // entries of the page table
    uint slots;   // slots it can hold
    uint step;    // 0, 1, 2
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
// The title's descriptions, 64 bytes each (D3D12_RAYTRACING_INSTANCE_DESC).
ByteAddressBuffer titles : register(t1);
RWByteAddressBuffer ids : register(u8);
// The host's descriptions, 64 bytes each.
RWByteAddressBuffer hosts : register(u9);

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

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint k = id.x;
    if (step == 0) {
        if (k < count) {
            ids.Store(4 * k, 0xffffffff);
        }
        return;
    }
    if (step == 2) {
        if (k < count) {
            uint s = ids.Load(4 * k);
            uint w = hosts.Load(64 * k + 48);
            w = s != 0xffffffff ? (w & 0xff000000) | (s & 0x00ffffff) : (w & 0x00ffffff);
            hosts.Store(64 * k + 48, w);
        }
        return;
    }
    if (k >= slots) {
        return;
    }
    uint4 h;
    if (!load16(48, h) || (h.y & 63) != 0) {
        return;
    }
    uint node = h.y + 128 * k;
    uint4 a, b, c, d, t;
    bool ok = load16(node, a);
    ok = load16(node + 16, b) && ok;
    ok = load16(node + 32, c) && ok;
    ok = load16(node + 48, d) && ok;
    ok = load16(node + 112, t) && ok;
    uint n = t.x;
    if (!ok || n >= count) {
        return;
    }
    uint4 da = titles.Load4(64 * n);
    uint4 db = titles.Load4(64 * n + 16);
    uint4 dc = titles.Load4(64 * n + 32);
    uint4 dd = titles.Load4(64 * n + 48);
    bool same = all(a == da) && all(b == db) && all(c == dc)
        && (d.x & 0x00ffffff) == (dd.x & 0x00ffffff)
        && d.w == ((dd.z >> 8) | (dd.w << 24));
    if (same) {
        uint was;
        ids.InterlockedMin(4 * n, k, was);
    }
}
"#;

/// The pass's root signature and pipeline.
pub(crate) struct Slotter {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slotter {}
// SAFETY: as above.
unsafe impl Sync for Slotter {}

pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Slotter> {
    let code = crate::hlsl::compile_compute("hwrt slots", SOURCE)?;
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
        Ok(Slotter { root, pso })
    }
}

/// The slots a top level of `bytes` can hold, at most (its elements after
/// the header at least).
pub(crate) fn slots_in(bytes: u64) -> u32 {
    (bytes.saturating_sub(64) / 128).min(1 << 24) as u32
}

/// Records the three steps for `count` descriptions: the guest top level
/// `job` places (`job.nodes` 64-byte nodes from `job.start`) with its page
/// table at `table`, the title's descriptions at `titles`, a buffer of
/// `count` u32s at `ids`, the host's descriptions at `hosts` (both in
/// unordered access).
///
/// # Safety
///
/// An open list; every address is of a live buffer of the sizes named; the
/// arenas in a state shaders may read (their common state, promoted).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, s: &Slotter, job: &Job, table: u64, count: u32, titles: u64, ids: u64, hosts: u64) {
    let slots = slots_in(64 * u64::from(job.nodes));
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&s.root);
        list.SetPipelineState(&s.pso);
        for k in 0..ARENAS {
            let at = job.arenas.get(k).or(job.arenas.first()).copied().unwrap_or(ids);
            list.SetComputeRootUnorderedAccessView(1 + k as u32, at);
        }
        let base = 1 + ARENAS as u32;
        list.SetComputeRootShaderResourceView(base, table);
        list.SetComputeRootShaderResourceView(base + 1, titles);
        list.SetComputeRootUnorderedAccessView(base + 2, ids);
        list.SetComputeRootUnorderedAccessView(base + 3, hosts);
        let uav = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        };
        for step in 0..3u32 {
            let constants = [count, job.start, job.pages.len() as u32, slots, step];
            list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
            let threads = if step == 1 { slots } else { count };
            if threads > 0 {
                list.Dispatch(threads.div_ceil(GROUP), 1, 1);
            }
            list.ResourceBarrier(&[uav()]);
        }
    }
}
