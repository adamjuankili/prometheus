//! Ray-tracing structures' views picked from the view heap and read as data
//! (`VICTORY_HWRT_VIEWS=1`, RT-2a of the native ray-tracing design).
//!
//! Four shadow-ray programs of the title (`CS_TraceShadowRays_Full`,
//! `_FullAdaptive`, `_Quarter`, `_Eighth`) load the view of the top level
//! they walk from the view heap at a byte offset they compute
//! (`s_load_dwordx4 s[0:3], s[6:7], s21`) and never use it as a view: they
//! take the structure's address out of its first two dwords (dword 0 bits
//! 8-31, dword 1 bits 0-7), read the header at that address plus 48 and walk
//! from there with node tests over the whole address space. A view at a
//! fixed place of a table gets its address from a user-data dword the host
//! computes ([`super::USER_VIEW_ADDRESS`]); one picked by index had none, so
//! the four were refused ("a descriptor read only as data") and their
//! dispatches dropped. With the switch they read it from the host's table of
//! view addresses by heap slot ([`super::SLOT_VIEW_ADDRESSES`]): the
//! structure's title address, 0 for a slot holding any other view. The
//! other dwords stay without a value, as for a table's view.
//!
//! Only programs that would otherwise be refused change, so translations
//! made with the switch off are the same as before it existed. Part of the
//! translation: the shader cache keys on it while it is on.

#[cfg(test)]
thread_local! {
    /// [`hwrt_views`] for the tests of one thread.
    pub(super) static TEST_HWRT_VIEWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether a ray-tracing structure's view the code picks from the view heap
/// at an index it computes, and only reads as numbers, takes its address from
/// the host's table ([`super::SLOT_VIEW_ADDRESSES`]); `VICTORY_HWRT_VIEWS=1`,
/// off by default.
pub fn hwrt_views() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HWRT_VIEWS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_VIEWS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use super::super::shader::{SLOT_MEMORY, SLOT_STRIDES_COUNT, SLOT_VIEW_ADDRESSES};
    use super::super::{HostShader, lower};
    use super::TEST_HWRT_VIEWS;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{ShaderError, io, ir, resource, structure};

    /// Lowers a wave32 compute program of one thread with the table of views
    /// at s0 (a raw UAV at its third entry) and the view heap at s1, with the
    /// switch `on` or off; the DXIL is validated when `dxil.dll` is there.
    fn build(words: &[u32], on: bool) -> Result<HostShader, ShaderError> {
        let param = |root, user_data| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: 0,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 16,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        let before = TEST_HWRT_VIEWS.replace(Some(on));
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        });
        TEST_HWRT_VIEWS.set(before);
        let lowered = lowered?;
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: Vec::new(),
            hwrt: lowered.hwrt,
        };
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
        }
        Ok(shader)
    }

    /// The table at s[2:3], its raw UAV's descriptor in s[20:23].
    const TABLE: &[u32] = &[
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
    ];

    /// The view at byte `at` of the view heap in s[16:19], as the title loads
    /// its top level's: the heap at s[6:7], the byte in s12.
    fn picked(at: u32) -> Vec<u32> {
        vec![
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xBE8C_03FF, // s_mov_b32 s12, at
            at,
            0xF408_0403, // s_load_dwordx4 s[16:19], s[6:7], s12
            0x1800_0000,
        ]
    }

    /// The address bits the title takes of the view: dword 0 without its low
    /// byte in s4, dword 1's low byte in s5.
    const ADDRESS: &[u32] = &[
        0x8704_FF10, // s_and_b32 s4, s16, 0xffffff00
        0xFFFF_FF00,
        0x8705_FF11, // s_and_b32 s5, s17, 0xff
        0x0000_00FF,
    ];

    /// Stores s4 and s5 at bytes 0 and 4 of the UAV.
    const STORE: &[u32] = &[
        0x7E08_0204, // v_mov_b32 v4, s4
        0x7E0A_0205, // v_mov_b32 v5, s5
        0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
        0x8005_0400,
        0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
        0x8005_0500,
        0xBF81_0000, // s_endpgm
    ];

    /// The title's whole use of the view (`CS_TraceShadowRays_Full` at
    /// 0x1d44..0x1dc0): the structure's base in 256-byte units from dwords
    /// 0 and 1, and the header's root pointer read by address at base + 48.
    const WALK_START: &[u32] = &[
        0x8711_FF11, // s_and_b32 s17, s17, 0xffff
        0x0000_FFFF,
        0x9092_8810, // s_lshr_b64 s[18:19], s[16:17], 8
        0x8F98_8812, // s_lshl_b64 s[24:25], s[18:19], 8
        0x8818_B018, // s_or_b32 s24, s24, 48
        0xF400_010C, // s_load_dword s4, s[24:25], null
        0xFA00_0000,
        0xBE85_0312, // s_mov_b32 s5, s18
    ];

    /// Without the switch the program is refused as before; with it, it
    /// reads the host's table of view addresses and nothing else new.
    #[test]
    fn a_picked_structure_view_read_as_data_needs_the_switch() {
        let words = [TABLE, &picked(5 * 32), ADDRESS, STORE].concat();
        match build(&words, false) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(what, "a descriptor read only as data");
            }
            other => panic!("refused without the switch: {other:?}"),
        }
        let shader = build(&words, true).expect("translates with the switch");
        assert_eq!(shader.root_srvs, [SLOT_VIEW_ADDRESSES]);
        assert!(shader.root_uavs.is_empty());
        // (No user-data dword of the host's: the heap base is 0.)
        assert!(shader.user_data.iter().all(|u| u.root == RootType::Table), "{:?}", shader.user_data);
    }

    /// The title's shape, from the load to the header's read by address,
    /// translates with the switch (and reads title memory by address).
    #[test]
    fn the_shadow_tracers_start_of_walk_translates() {
        let words = [TABLE, &picked(7 * 32), WALK_START, STORE].concat();
        assert!(build(&words, false).is_err());
        let shader = build(&words, true).expect("translates with the switch");
        assert!(shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES), "{:?}", shader.root_srvs);
        assert!(shader.root_srvs.contains(&SLOT_MEMORY), "{:?}", shader.root_srvs);
    }

    /// A view the code uses as one, or whose address it takes from a fixed
    /// place of a table, does not read the table, switch or not.
    #[test]
    fn other_views_do_not_read_the_table() {
        // A buffer picked from the heap and read through.
        let load = [
            0xE030_0004, // buffer_load_dword v5, off, s[16:19], 0 offset:4
            0x8004_0500,
            0x7E0A_0505, // v_readfirstlane_b32 s5, v5
            0xBE84_0380, // s_mov_b32 s4, 0
        ];
        let words = [TABLE, &picked(32), &load, STORE].concat();
        for on in [false, true] {
            let shader = build(&words, on).expect("translates");
            assert!(!shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES), "switch {on}");
        }
        // The same program translates to the same code with the switch on
        // and off: only refused programs change.
        assert_eq!(build(&words, false).unwrap().dxil, build(&words, true).unwrap().dxil);
    }

    /// The table entry of every slot the program picks, the last one for an
    /// index past the table: run on the host GPU and WARP with a table of
    /// made-up addresses bound at the root SRV.
    #[cfg(windows)]
    #[test]
    fn the_address_comes_from_the_table_by_heap_slot() {
        use super::super::host::{Dispatch, Host, Root, View};
        let entries = SLOT_STRIDES_COUNT as usize;
        let mut table = vec![0u32; 2 * entries];
        let entry = |slot: usize| (0x4000_0000 | (slot as u32) << 8 | 0x3f, 0x5a00 | (slot as u32 & 0x1f));
        for slot in [0usize, 3, 5, 1000, entries - 1] {
            let (lo, hi) = entry(slot);
            (table[2 * slot], table[2 * slot + 1]) = (lo, hi);
        }
        let texel = [[0.0f32; 4]; 1];
        let views = [View::Texture(1, 1, &texel), View::Texture(1, 1, &texel), View::RawUav(2)];
        let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        for (at, slot) in [(5 * 32, 5), (3 * 32, 3), (1000 * 32, 1000), (0xFFFF_FFE0, entries - 1), (32 * 7, 7)] {
            let shader = build(&[TABLE, &picked(at), ADDRESS, STORE].concat(), true).expect("translates");
            let (lo, hi) = if slot == 7 { (0, 0) } else { entry(slot) };
            let want = [lo & 0xFFFF_FF00, hi & 0xFF];
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let host = match Host::new(warp) {
                    Ok(host) => host,
                    Err(e) => {
                        eprintln!("no SM 6.6 {label} device ({e}); skipped");
                        continue;
                    }
                };
                let (root, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("{label}: {e}"));
                let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
                let got = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (0, Root::Constants(ud)),
                                (1, Root::View { srv: true, data: table.clone() }),
                            ],
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                assert_eq!(got[0][..2], want, "{label}: byte {at:#x} of the heap, slot {slot}");
            }
        }
    }
}
