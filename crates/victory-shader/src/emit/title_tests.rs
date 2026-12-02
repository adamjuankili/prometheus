//! The title's own compute programs on the host GPU, each translated in two forms and run with
//! the same synthetic inputs, their unordered views compared (EXP-0057, EXP-0058): what a form
//! changes against the console's semantics.
//!
//! `VICTORY_TITLE_PROGRAMS=<container or folder>`: containers as the title passes them at
//! pipeline creation (out of a pipeline book's `known-shaders.bin`; they hold the title's code:
//! keep them out of the repository). Without it the test does nothing; it is `#[ignore]`d:
//! `cargo test -p victory-shader --lib title_programs -- --ignored --nocapture`.
//!
//! The forms, `VICTORY_TITLE_FORMS` (default `wide,32,32x`), each for a host of 32-lane waves
//! and run on the card (WARP has waves of 4 lanes, no card here waves of 64): `wide` with every
//! per-lane branch whose wave decision is known taken by the whole console wave, as the console
//! runs it (the reference), `32` as the host translates it, `32x` the same once more (two runs
//! of one form that differ: a race), `exact` with `VICTORY_WIDE_EXACT` for it (EXP-0058). The
//! first form is the one the others are compared with.
//! The program's views are found in its DXIL (`dxc -dumpbin`: each heap handle's index as
//! user data plus an offset, and its kind); each table's user data gets its own base in a heap
//! of 8,192 views (the last the null slot every other index is clamped to). Every form zeroes
//! the program's LDS first (what a group reads of LDS it did not write is then the same in every
//! run and form; on the console it is what an earlier group left). Inputs are
//! pseudo-random per seed (`VICTORY_TITLE_SEEDS`, default 6): floats in [0, 1), whole numbers
//! to 256, small integers and pairs of 16-bit ones (tile coordinates), zeros; `VICTORY_TITLE_GROUPS`
//! (`x,y,z`, default `8,8,1`) groups, `VICTORY_TITLE_STOP_IF=<file>` stops before the next
//! program once that file exists.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use windows::Win32::Graphics::Direct3D12::*;

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, RootType, lower};

/// Heap slots for views (the last one the null slot) and samplers.
const VIEWS: u32 = 8192;
const SAMPLERS: u32 = 2048;
/// Each table's base, in views: the table of the title's root parameter k at `(k + 1) * TABLE`.
const TABLE: u32 = 512;
/// Texture and image sizes.
const SIDE: u32 = 128;

/// What a heap handle of the DXIL is.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Kind {
    Texture2D,
    Texture3D,
    Cube,
    TextureUav,
    UintTextureUav,
    TypedBuffer,
    RawBuffer,
    Structured(u32),
    RawUav,
    TypedUav,
    Cbv,
    Sampler,
    Other(String),
}

fn kind_of(text: &str) -> Kind {
    let t = text.trim();
    let base = t.split('<').next().unwrap_or(t);
    match base {
        "Texture2D" => Kind::Texture2D,
        "Texture3D" => Kind::Texture3D,
        "TextureCube" => Kind::Cube,
        "RWTexture2D" if t.contains("U32") || t.contains("I32") => Kind::UintTextureUav,
        "RWTexture2D" => Kind::TextureUav,
        "TypedBuffer" => Kind::TypedBuffer,
        "ByteAddressBuffer" => Kind::RawBuffer,
        "RWByteAddressBuffer" => Kind::RawUav,
        "RWTypedBuffer" => Kind::TypedUav,
        "StructuredBuffer" => {
            let stride = t.split("stride=").nth(1).and_then(|s| s.trim_end_matches('>').parse().ok()).unwrap_or(4);
            Kind::Structured(stride)
        }
        "CBuffer" => Kind::Cbv,
        "SamplerState" | "SamplerComparisonState" => Kind::Sampler,
        _ => Kind::Other(t.to_owned()),
    }
}

/// A DXIL value as user data: `(user-data dword + add) >> shift`, or a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expr {
    Ud { dword: u32, add: i64, shift: u32 },
    Const(i64),
}

/// The heap handles of a `dxc -dumpbin` listing: (index expression, sampler heap, kind); a
/// handle whose index control flow picks (`phi`, `select`) once for each.
fn heap_handles(text: &str) -> Vec<(Expr, bool, Kind)> {
    let mut user_data_handles: Vec<String> = Vec::new();
    let mut ud_binding: Vec<String> = Vec::new();
    let mut loads: HashMap<String, u32> = HashMap::new();
    let mut vals: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut pending: HashMap<String, (Vec<Expr>, bool)> = HashMap::new();
    let mut out = Vec::new();
    let operand = |vals: &HashMap<String, Vec<Expr>>, s: &str| -> Option<Vec<Expr>> {
        let s = s.trim().trim_start_matches("i32 ").trim();
        if let Some(name) = s.strip_prefix('%') {
            vals.get(name.trim()).cloned()
        } else {
            s.parse::<i64>().ok().map(|c| vec![Expr::Const(c)])
        }
    };
    let map2 = |a: Option<Vec<Expr>>, b: Option<Vec<Expr>>, f: &dyn Fn(Expr, Expr) -> Option<Expr>| -> Option<Vec<Expr>> {
        let (a, b) = (a?, b?);
        let mut v = Vec::new();
        for &x in &a {
            for &y in &b {
                v.push(f(x, y)?);
            }
        }
        v.dedup();
        (v.len() <= 16).then_some(v)
    };
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix('%') else { continue };
        let Some((name, rhs)) = rest.split_once(" = ") else { continue };
        let name = name.trim().to_owned();
        if rhs.contains("@dx.op.createHandleFromBinding") && rhs.contains("i32 0, i32 0, i32 0, i8 2") {
            ud_binding.push(name);
        } else if rhs.contains("@dx.op.annotateHandle") {
            let arg = rhs.split("%dx.types.Handle %").nth(1).and_then(|s| s.split(',').next()).unwrap_or("").to_owned();
            if ud_binding.contains(&arg) {
                user_data_handles.push(name);
            } else if let Some((es, sampler)) = pending.remove(&arg) {
                let kind = line.split("resource: ").nth(1).map_or(Kind::Other(String::new()), kind_of);
                out.extend(es.into_iter().map(|e| (e, sampler, kind.clone())));
            }
        } else if rhs.contains("@dx.op.cbufferLoadLegacy") {
            let mut parts = rhs.split("%dx.types.Handle %").nth(1).unwrap_or("").split(',');
            let h = parts.next().unwrap_or("").trim().to_owned();
            let reg = parts
                .next()
                .and_then(|r| r.trim().trim_start_matches("i32 ").split(')').next().and_then(|r| r.trim().parse::<u32>().ok()));
            if let (true, Some(reg)) = (user_data_handles.contains(&h), reg) {
                loads.insert(name, reg);
            }
        } else if let Some(args) = rhs.strip_prefix("extractvalue %dx.types.CBufRet.i32 %") {
            let mut p = args.split(',');
            let from = p.next().unwrap_or("").trim();
            let k = p.next().and_then(|k| k.trim().parse::<u32>().ok());
            if let (Some(&reg), Some(k)) = (loads.get(from), k) {
                vals.insert(name, vec![Expr::Ud { dword: reg * 4 + k, add: 0, shift: 0 }]);
            }
        } else if let Some(args) = rhs.strip_prefix("add i32 ") {
            let (a, b) = args.split_once(',').unwrap_or(("", ""));
            let e = map2(operand(&vals, a), operand(&vals, b), &|x, y| match (x, y) {
                (Expr::Ud { dword, add, shift: 0 }, Expr::Const(c)) | (Expr::Const(c), Expr::Ud { dword, add, shift: 0 }) => {
                    Some(Expr::Ud { dword, add: add + c, shift: 0 })
                }
                (Expr::Const(x), Expr::Const(y)) => Some(Expr::Const(x + y)),
                _ => None,
            });
            if let Some(e) = e {
                vals.insert(name, e);
            }
        } else if let Some(args) = rhs.strip_prefix("lshr i32 ") {
            let (a, b) = args.split_once(',').unwrap_or(("", ""));
            let e = map2(operand(&vals, a), operand(&vals, b), &|x, y| match (x, y) {
                (Expr::Ud { dword, add, shift: 0 }, Expr::Const(s)) => Some(Expr::Ud { dword, add, shift: s as u32 }),
                (Expr::Const(x), Expr::Const(s)) => Some(Expr::Const(x >> s)),
                _ => None,
            });
            if let Some(e) = e {
                vals.insert(name, e);
            }
        } else if let Some(args) = rhs.strip_prefix("phi i32 ") {
            // [ %a, %bb ], [ 5, %bb ] ...
            let mut all = Vec::new();
            let mut ok = true;
            for arm in args.split('[').skip(1) {
                let v = arm.split(',').next().unwrap_or("");
                match operand(&vals, v) {
                    Some(e) => all.extend(e),
                    None => ok = false,
                }
            }
            all.dedup();
            if ok && !all.is_empty() && all.len() <= 16 {
                vals.insert(name, all);
            }
        } else if let Some(args) = rhs.strip_prefix("select i1 ") {
            let mut p = args.split(',');
            let _cond = p.next();
            let (a, b) = (p.next().unwrap_or(""), p.next().unwrap_or(""));
            if let (Some(mut x), Some(y)) = (operand(&vals, a), operand(&vals, b)) {
                x.extend(y);
                x.dedup();
                vals.insert(name, x);
            }
        } else if rhs.contains("@dx.op.binary.i32(i32 40,") {
            // UMin with the null slot: the index as it is
            let args = rhs.split("(i32 40,").nth(1).unwrap_or("");
            let a = args.split(',').next().unwrap_or("");
            if let Some(e) = operand(&vals, a) {
                vals.insert(name, e);
            }
        } else if rhs.contains("@dx.op.createHandleFromHeap") {
            let args = rhs.split("(i32 218,").nth(1).unwrap_or("");
            let mut p = args.split(',');
            let index = p.next().unwrap_or("");
            let sampler = p.next().is_some_and(|s| s.contains("true"));
            match operand(&vals, index) {
                Some(e) => {
                    pending.insert(name, (e, sampler));
                }
                None => out.push((Expr::Const(-1), sampler, Kind::Other("a computed index".into()))),
            }
        }
    }
    out
}

fn dumpbin(dxil: &[u8], dir: &Path, name: &str) -> Option<String> {
    let dxc = match std::env::var_os("VICTORY_PC_DXC") {
        Some(p) => PathBuf::from(p),
        None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
    };
    let file = dir.join(format!("{name}.dxil"));
    std::fs::write(&file, dxil).ok()?;
    let out = std::process::Command::new(dxc).arg("-dumpbin").arg(&file).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let _ = std::fs::write(dir.join(format!("{name}.ll")), &text);
    Some(text)
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A dword of the mix the module notes name.
    fn word(&mut self) -> u32 {
        let r = self.next();
        match r % 10 {
            0..=3 => ((r >> 8) as u32 as f32 / u32::MAX as f32).to_bits(),
            4 | 5 => (((r >> 8) % 256) as f32).to_bits(),
            6 => ((r >> 8) % 16) as u32,
            7 => (((r >> 8) % 8) as u32) << 16 | ((r >> 16) % 8) as u32,
            _ => 0,
        }
    }
    fn float(&mut self) -> f32 {
        let r = self.next();
        if r % 8 == 0 { 0.0 } else { (r >> 11) as f32 / (1u64 << 53) as f32 }
    }
}

/// One form's run: each unordered view's dwords, in heap order; or why there is none.
fn run(host: &Host, shader: &HostShader, seed: u64, slots: &BTreeMap<u32, Kind>, groups: [u32; 3]) -> Result<Vec<Vec<u32>>, String> {
    let (root, pso) = host.compute_pipeline(shader)?;
    // (every input from the seed and where it goes alone, the same for every form)
    let rng = |what: u64| Rng(seed.wrapping_mul(0x1_0000_0001) ^ what.wrapping_mul(0x9E37_79B9));
    // user data: a table's base by the title's root parameter
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        let value = match u.root {
            RootType::Table => table_base(u.slot),
            RootType::Constants => (rng(0x100 + u64::from(u.slot) * 64 + u64::from(u.dword)).next() % 64) as u32,
            _ => 0,
        };
        if let Some(d) = ud.get_mut(u.index as usize) {
            *d = value;
        }
    }
    let texels: Vec<Vec<[f32; 4]>> = slots
        .keys()
        .map(|&i| {
            let mut r = rng(0x10_0000 + u64::from(i));
            (0..SIDE * SIDE).map(|_| [r.float(), r.float(), r.float(), r.float()]).collect()
        })
        .collect();
    let words: Vec<Vec<u32>> = slots
        .keys()
        .map(|&i| {
            let mut r = rng(0x20_0000 + u64::from(i));
            (0..16384).map(|_| r.word()).collect()
        })
        .collect();
    let mut views: Vec<View> = (0..VIEWS).map(|_| View::Null).collect();
    for (n, (&i, kind)) in slots.iter().enumerate() {
        if i >= VIEWS - 1 {
            continue;
        }
        let w = &words[n];
        views[i as usize] = match kind {
            Kind::Texture2D => View::Texture(SIDE, SIDE, &texels[n]),
            Kind::Texture3D => View::Texture3D(16, 16, 16, &texels[n][..4096]),
            Kind::Cube => View::Cube(32, 1, &texels[n][..6 * 32 * 32]),
            Kind::TextureUav => View::TextureUavFrom(SIDE, SIDE, &w[..]),
            Kind::UintTextureUav => View::UintTextureUav(SIDE, SIDE),
            Kind::TypedBuffer => View::Buffer { data: w, stride: Stride::Typed },
            Kind::RawBuffer => View::Buffer { data: w, stride: Stride::Raw },
            Kind::Structured(s) => View::Buffer { data: w, stride: Stride::Structured(*s) },
            Kind::RawUav => View::RawUav(16384),
            Kind::TypedUav => View::TypedUav {
                data: w,
                format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT,
                elem_bytes: 16,
            },
            Kind::Cbv => View::Cbv(&w[..4096]),
            Kind::Sampler | Kind::Other(_) => View::Null,
        };
    }
    let samplers: Vec<D3D12_SAMPLER_DESC> = (0..SAMPLERS)
        .map(|_| D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: 16.0,
            ..Default::default()
        })
        .collect();
    let mut roots = vec![(0, Root::Constants(ud))];
    let mut root_views: Vec<(u8, u8)> = shader
        .root_cbvs
        .iter()
        .map(|&r| (r, 0))
        .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
        .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
        .collect();
    root_views.sort_unstable();
    root_views.dedup();
    for (n, &(slot, kind)) in root_views.iter().enumerate() {
        let param = 1 + n as u32;
        let mut r = rng(0x30_0000 + u64::from(slot));
        let data: Vec<u32> = (0..16384).map(|_| r.word()).collect();
        roots.push((param, match kind {
            0 => Root::View { srv: false, data: data[..4096].to_vec() },
            1 => Root::View { srv: true, data },
            _ => Root::Uav(4 << 20),
        }));
    }
    host.dispatch(&root, &pso, &Dispatch { roots, views: &views, samplers: &samplers, groups })
}

/// The user data of the table of title root parameter `slot`: its first view's index times 32.
fn table_base(slot: u8) -> u32 {
    (u32::from(slot) + 1) * TABLE * 32
}

/// The heap slot of each handle the forms' DXIL names, with the user data a run gives
/// ([`run`]).
fn slots_of(shader: &HostShader, handles: &[(Expr, bool, Kind)], report: &mut Vec<String>) -> BTreeMap<u32, Kind> {
    let mut base = HashMap::new();
    for u in &shader.user_data {
        if u.root == RootType::Table {
            base.insert(u.index, table_base(u.slot));
        }
    }
    let mut slots = BTreeMap::new();
    for (e, sampler, kind) in handles {
        if *sampler {
            continue;
        }
        let index = match *e {
            Expr::Ud { dword, add, shift } => {
                let Some(&b) = base.get(&dword) else {
                    report.push(format!("a handle on user data {dword} that is no table"));
                    continue;
                };
                ((i64::from(b) + add) >> shift) as u32
            }
            Expr::Const(c) if c >= 0 => c as u32,
            Expr::Const(_) => {
                report.push(format!("{kind:?}"));
                continue;
            }
        };
        if let Some(old) = slots.insert(index, kind.clone())
            && old != *kind
        {
            report.push(format!("slot {index}: {old:?} and {kind:?}"));
        }
    }
    slots
}

/// Dwords that differ between two runs of one view: (exactly, beyond float tolerance).
fn differ(a: &[u32], b: &[u32]) -> (usize, usize, Option<usize>) {
    let (mut exact, mut far, mut first) = (0, 0, None);
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x == y {
            continue;
        }
        exact += 1;
        let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
        let close = fx.is_finite() && fy.is_finite() && (fx - fy).abs() <= 1e-3 * fx.abs().max(fy.abs()).max(1.0)
            || fx.is_nan() && fy.is_nan();
        if !close {
            far += 1;
            first.get_or_insert(i);
        }
    }
    (exact, far, first)
}

#[test]
#[ignore]
fn title_programs_agree_in_their_forms() {
    let Some(path) = std::env::var_os("VICTORY_TITLE_PROGRAMS") else {
        eprintln!("VICTORY_TITLE_PROGRAMS not set; nothing run");
        return;
    };
    let path = PathBuf::from(path);
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&path).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        v.sort();
        v
    } else {
        vec![path]
    };
    let forms_env = std::env::var("VICTORY_TITLE_FORMS").unwrap_or_else(|_| "wide,32,32x".into());
    let forms: Vec<&str> = forms_env.split(',').map(str::trim).filter(|f| !f.is_empty()).collect();
    let seeds: u64 = std::env::var("VICTORY_TITLE_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
    let groups: [u32; 3] = std::env::var("VICTORY_TITLE_GROUPS")
        .ok()
        .and_then(|s| {
            let v: Vec<u32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            v.try_into().ok()
        })
        .unwrap_or([8, 8, 1]);
    let dir = std::env::temp_dir().join("victory-title-tests");
    let _ = std::fs::create_dir_all(&dir);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let card = Host::new(false).ok();
    let warp = Host::new(true).ok();
    for h in [&card, &warp].into_iter().flatten() {
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: the query writes the structure of the given size.
        let _ = unsafe { h.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32) };
        eprintln!("device: waves of {}..{} lanes", o1.WaveLaneCountMin, o1.WaveLaneCountMax);
    }
    super::set_view_heap_limit(VIEWS - 1);
    // (`VICTORY_TITLE_STOP_IF=<file>`: stop before the next program once that file exists, a
    // benchmark's gate say)
    let stop = std::env::var_os("VICTORY_TITLE_STOP_IF").map(PathBuf::from);
    for file in files {
        if stop.as_ref().is_some_and(|s| s.exists()) {
            eprintln!("stopped before {}: {} exists", file.display(), stop.as_ref().unwrap().display());
            break;
        }
        let bytes = std::fs::read(&file).unwrap();
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        // each form: its translation
        let mut shaders: Vec<(&str, HostShader)> = Vec::new();
        for &form in &forms {
            if form == "32x" {
                if let Some((_, s)) = shaders.iter().find(|(f, _)| *f == "32") {
                    let s = s.clone();
                    shaders.push((form, s));
                }
                continue;
            }
            let lanes = if form.starts_with("64") { 64 } else { 32 };
            let was = lower::TEST_HOST_WAVE.replace(Some(lanes));
            let all = super::WIDE_ALL.replace(form == "wide");
            let zero = lower::TEST_LDS_ZERO.replace(true);
            let exact = lower::TEST_WIDE_EXACT.replace(form == "exact");
            // (EXP-0128: `nv<bits>`, the translation with `VICTORY_NV_FLOAT=<bits>`; `lds` in
            // the name, with `VICTORY_CODE_TABLE_LDS=1`)
            let nv_bits = form.strip_prefix("nv").and_then(|b| b.trim_end_matches("lds").parse::<u32>().ok());
            let nv = lower::TEST_NV.replace(nv_bits.map(|b| b & super::nv::ALL));
            let rdna = lower::TEST_RDNA.replace(nv_bits.map(|b| b & super::rdna::ALL));
            let table = lower::TEST_CODE_TABLE_LDS.replace(form.contains("lds").then_some(true));
            let t = super::translate(&bytes);
            lower::TEST_CODE_TABLE_LDS.set(table);
            lower::TEST_RDNA.set(rdna);
            lower::TEST_NV.set(nv);
            let rec = lower::take_quad_record();
            lower::TEST_WIDE_EXACT.set(exact);
            lower::TEST_LDS_ZERO.set(zero);
            super::WIDE_ALL.set(all);
            lower::TEST_HOST_WAVE.set(was);
            match t {
                Ok(s) => {
                    eprintln!("{name} {form}: translated{}", rec.form.map_or(String::new(), |f| format!(", form {f}")));
                    shaders.push((form, s));
                }
                Err(e) => eprintln!("{name} {form}: refused: {e}"),
            }
        }
        if shaders.len() < 2 {
            continue;
        }
        let mut report = Vec::new();
        let mut slots: BTreeMap<u32, Kind> = BTreeMap::new();
        for (form, s) in shaders.iter().filter(|(f, _)| *f != "32x") {
            let Some(text) = dumpbin(&s.dxil, &dir, &format!("{name}-{form}")) else {
                eprintln!("{name}: no dxc -dumpbin");
                return;
            };
            let handles = heap_handles(&text);
            slots.extend(slots_of(s, &handles, &mut report));
        }
        report.sort();
        report.dedup();
        eprintln!("{name}: {} views {:?}{}", slots.len(), slots.values().collect::<Vec<_>>(), if report.is_empty() { String::new() } else { format!("; not placed: {}", report.join(", ")) });
        for seed in 0..seeds {
            if stop.as_ref().is_some_and(|s| s.exists()) {
                eprintln!("{name}: stopped before seed {seed}");
                break;
            }
            let mut outs: Vec<(&str, Vec<Vec<u32>>)> = Vec::new();
            // (EXP-0128: `VICTORY_TITLE_TIMES=<n>`: each form's dispatch n times more on the
            // card first, timed: ms for one)
            let repeat: u32 = std::env::var("VICTORY_TITLE_TIMES").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            let mut times = Vec::new();
            for (form, s) in &shaders {
                let host = if form.ends_with('w') { &warp } else { &card };
                let Some(host) = host else { continue };
                super::host::DISPATCH_REPEAT.set(repeat);
                super::host::DISPATCH_MS.set(0.0);
                match run(host, s, 0x5EED_0000 + seed, &slots, groups) {
                    Ok(o) => outs.push((form, o)),
                    Err(e) => eprintln!("{name} seed {seed} {form}: not run: {e}"),
                }
                super::host::DISPATCH_REPEAT.set(0);
                if repeat > 0 {
                    times.push(format!("{form} {:.4} ms", super::host::DISPATCH_MS.get()));
                }
            }
            if !times.is_empty() {
                eprintln!("{name} seed {seed} times: {}", times.join(", "));
            }
            let Some(((rf, reference), rest)) = outs.split_first() else { continue };
            let written: usize = reference.iter().map(|v| v.iter().filter(|&&w| w != 0).count()).sum();
            let mut line = format!("{name} seed {seed}: {rf} wrote {written} nonzero dwords");
            for (form, o) in rest {
                let mut views = Vec::new();
                for (k, (a, b)) in reference.iter().zip(o).enumerate() {
                    let (exact, far, first) = differ(a, b);
                    if far > 0 && std::env::var_os("VICTORY_TITLE_DUMP").is_some() {
                        // (texels of 4 dwords, 128 a row)
                        let mut shown = 0;
                        for t in 0..a.len() / 4 {
                            let (x, y) = (&a[4 * t..4 * t + 4], &b[4 * t..4 * t + 4]);
                            if x != y && shown < 24 {
                                shown += 1;
                                let f = |w: &[u32]| w.iter().map(|&d| format!("{:.4}", f32::from_bits(d))).collect::<Vec<_>>().join(" ");
                                eprintln!("  view {k} texel ({}, {}): {} / {}", t % SIDE as usize, t / SIDE as usize, f(x), f(y));
                            }
                        }
                        let rows: std::collections::BTreeSet<usize> = (0..a.len() / 4).filter(|&t| a[4 * t..4 * t + 4] != b[4 * t..4 * t + 4]).map(|t| t / SIDE as usize).collect();
                        eprintln!("  view {k}: rows {rows:?}");
                    }
                    if exact > 0 {
                        views.push(format!("view {k}: {exact} differ, {far} beyond 1e-3{}", first.map_or(String::new(), |i| format!(" (first dword {i}: {:#x} / {:#x})", a[i], b[i]))));
                    }
                }
                line += &format!(" | {form}: {}", if views.is_empty() { "same".into() } else { views.join("; ") });
            }
            eprintln!("{line}");
        }
    }
}

/// `VICTORY_REFLECTIONS_WIDE=1` takes the reflections' thirteen programs off the wave-wide
/// fallback's default skip list (EXP-0057); a list named by `VICTORY_WAVE_WIDE_FALLBACK_SKIP`
/// stays what it names.
#[test]
fn the_reflections_switch_empties_the_default_skip_list_only() {
    let default = lower::wide_skip_list(None, false);
    assert_eq!(default.len(), 13);
    assert!(default.iter().any(|h| h == "7168dd781ca7efb9"), "the SSR prepass is on it");
    assert!(lower::wide_skip_list(None, true).is_empty());
    assert_eq!(lower::wide_skip_list(Some("7168DD78, 0ffd3b91+"), true), ["7168dd78", "0ffd3b91"]);
    assert!(lower::wide_skip_list(Some(""), false).is_empty());
}

/// `VICTORY_WIDE_EXACT`: `1` all (but the two light atlases), a list, or nothing.
#[test]
fn the_wide_exact_switch_names_all_or_a_list() {
    assert_eq!(lower::wide_exact_list(None), (false, Vec::new()));
    assert_eq!(lower::wide_exact_list(Some("0")), (false, Vec::new()));
    assert_eq!(lower::wide_exact_list(Some("1")), (true, Vec::new()));
    assert_eq!(lower::wide_exact_list(Some("CE79E9EB,466ec41d+")), (false, vec!["ce79e9eb".to_owned(), "466ec41d".to_owned()]));
}

/// `VICTORY_LDS_ZERO`: `reflections` the thirteen, a list, or nothing.
#[test]
fn the_lds_zero_switch_names_the_reflections_or_a_list() {
    assert!(lower::lds_zero_list(None).is_empty());
    assert!(lower::lds_zero_list(Some("0")).is_empty());
    assert_eq!(lower::lds_zero_list(Some("reflections")), lower::wide_skip_list(None, false));
    assert_eq!(lower::lds_zero_list(Some("780546BE")), ["780546be"]);
}
