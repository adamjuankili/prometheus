//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (ive for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// A pixel shader translated for draws under the console's sample mask
    /// ([`Shader::masked`]).
    #[cfg(windows)]
    masked: bool,
    #[cfg(windows)]
    masked_twin: OnceLock<Arc<Shader>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                masked: false,
                #[cfg(windows)]
                masked_twin: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// Oversized mesh templates are linked to a pixel signature at PSO creation.
    mesh_requires_link: bool,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container, self.masked);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => {
                        crate::dropstats::shader_untranslated();
                        tracing::warn!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            "shader does not translate; its pipelines' draws are dropped"
                        )
                    }
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// This pixel shader as translated for draws under the console's sample
    /// mask (`victory_shader::emit::with_pixel_mask`): another shader to
    /// pipelines and the pipeline library (its hash ends in "-mask").
    pub(crate) fn masked(&self) -> Arc<Shader> {
        self.masked_twin
            .get_or_init(|| {
                Arc::new(Shader {
                    stage: self.stage,
                    hash: format!("{}-mask", self.hash),
                    container: self.container.clone(),
                    ambient: None,
                    translated: OnceLock::new(),
                    masked: true,
                    masked_twin: OnceLock::new(),
                })
            })
            .clone()
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8], masked: bool) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if masked {
        crate::shader_cache::host_shader_masked(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    let mesh_requires_link = host.stage == HwStage::Ms
        && victory_shader::emit::mesh_link_enabled()
        && victory_shader::emit::mesh_requires_link(&host.dxil).map_err(|e| e.to_string())?;
    Ok(Translated {
        mesh_requires_link,
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// Whether a compute pipeline walks ray-tracing structures: the node tests
/// in its code (`crate::hwrt::stats`), `None` without any. Looked at only
/// while they are counted (`VICTORY_HWRT_STATS=1`).
#[cfg(windows)]
fn walks(shaders: &[Arc<Shader>]) -> Option<crate::hwrt::stats::Walks> {
    let [shader] = shaders else { return None };
    if shader.stage != "compute" || !crate::hwrt::stats::on() {
        return None;
    }
    let mut w = crate::hwrt::stats::Walks::default();
    for program in shader.programs()? {
        let Ok(code) = victory_shader::gfx10::decode(&program.code) else {
            continue;
        };
        for name in code.iter().filter_map(|i| i.name()) {
            match name {
                "image_bvh_intersect_ray" => w.tests = w.tests.saturating_add(1),
                "image_bvh64_intersect_ray" => {
                    w.tests = w.tests.saturating_add(1);
                    w.wide = w.wide.saturating_add(1);
                }
                _ => {}
            }
        }
        // The walk loops the opaque path takes, by the translator's own recognition (a
        // program with 64-bit node tests only).
        if w.wide > 0
            && let Ok(p) = victory_shader::spill::build(&program)
        {
            let opaque = victory_shader::hwrt::find(&p)
                .iter()
                .filter(|f| matches!(&f.1, victory_shader::hwrt::Found::Walk(walk) if walk.narrows && !walk.textures))
                .count();
            w.opaque = w.opaque.saturating_add(opaque.min(255) as u8);
        }
    }
    (w.tests > 0).then_some(w)
}

/// The node tests of the title's pipeline `this` and its shader's hash,
/// when it walks ray-tracing structures and they are counted ([`walks`]).
#[cfg(windows)]
pub(crate) fn walker<'a>(this: This) -> Option<(crate::hwrt::stats::Walks, &'a str)> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    Some((p.walks?, p.shaders.first()?.hash.as_str()))
}

/// The first shader's hash of the title's pipeline `this`
/// (`VICTORY_HWRT_CENSUS`).
#[cfg(windows)]
pub(crate) fn shader_hash<'a>(this: This) -> Option<&'a str> {
    if this.is_null() {
        return None;
    }
    Some(pipeline(this).shaders.first()?.hash.as_str())
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// The structure builder's state for reports (`crate::hwrt`), asking
/// nothing to be made: allowed, running (every one of its pipelines made
/// and not resting), the builder pipelines the title has created, and of
/// them those refused and those not made yet (the first refused named).
#[cfg(windows)]
pub(crate) fn builder_status() -> String {
    let b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    let refused: Vec<String> = b.pipelines.iter().filter(|p| make::made(p) == Some(false)).map(|p| make::hashes(p)).collect();
    let pending = b.pipelines.iter().filter(|p| make::made(p).is_none()).count();
    let runs = builder_allowed() && b.whole && b.off != b.pipelines.len() && crate::frame::current() >= b.rests;
    format!(
        "builder {} ({} programs, {} refused{}, {} not made yet)",
        if !builder_allowed() {
            "off"
        } else if runs {
            "running"
        } else {
            "NOT running"
        },
        b.pipelines.len(),
        refused.len(),
        refused.first().map(|h| format!(": {h}")).unwrap_or_default(),
        pending,
    )
}

/// `VICTORY_BVH_BUILDER=1`.
#[cfg(windows)]
pub(crate) fn builder_allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !builder_allowed() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// The host pipeline with its pixel shader translated for the console's
    /// sample mask, made on the first draw under one ([`host_pipeline_masked`]);
    /// `None` without a pixel shader.
    #[cfg(windows)]
    masked: OnceLock<Option<Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// The node tests of a program that walks ray-tracing structures
    /// ([`walks`]).
    #[cfg(windows)]
    walks: Option<crate::hwrt::stats::Walks>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The host pipeline of a title pipeline for a draw under the console's
/// sample mask: its pixel shader discards the pixels the mask leaves out
/// (`victory_shader::emit::with_pixel_mask`). `None` while it is being made
/// (its first use starts that) or when there is none; the draw then takes
/// [`host_pipeline`].
#[cfg(windows)]
pub(crate) fn host_pipeline_masked<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let masked = p
        .masked
        .get_or_init(|| {
            let ps = p.shaders.iter().position(|s| s.stage == "pixel")?;
            let mut shaders = p.shaders.clone();
            shaders[ps] = shaders[ps].masked();
            let graphics = p.host.graphics.as_deref().map(|g| Box::new(g.clone()));
            Some(Arc::new(make::Pending::new(shaders, graphics)))
        })
        .as_ref()?;
    make::made_or_start(masked)
}

/// Whether one of the containers of the title pipeline `this` is one `f`
/// picks (false for none bound). Known at the call, before any host
/// pipeline is made.
#[cfg(windows)]
pub(crate) fn shaders_any(this: This, f: impl Fn(&Shader) -> bool) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| f(s))
}

/// `f` of the containers of the title pipeline `this` (none for null), for
/// counters that name the programs whose work was dropped
/// (`crate::dropstats`).
pub(crate) fn shaders_with<T>(this: This, f: impl FnOnce(&[Arc<Shader>]) -> T) -> T {
    if this.is_null() {
        return f(&[]);
    }
    f(&pipeline(this).shaders)
}

/// Why the title pipeline `this` has no host pipeline now, for the counters
/// (`crate::dropstats`): no pipeline, left out on purpose, being made, or
/// failed (a shader that does not translate, or the host refused it).
#[cfg(windows)]
pub(crate) fn absence(this: This) -> crate::dropstats::Reason {
    if this.is_null() {
        return crate::dropstats::Reason::NoPipeline;
    }
    make::absence(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches asked of pipelines left out on purpose since the last
/// call (ray-tracing passes without the structure builder).
#[cfg(windows)]
pub(crate) fn take_left_out() -> u64 {
    make::take_left_out()
}

/// The frame line of the waits for pipelines earlier runs used
/// (`VICTORY_PIPELINE_WAIT_KNOWN_MS`).
#[cfg(windows)]
pub(crate) fn known_line(frames: f64) {
    make::known_line(frames);
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    #[cfg(windows)]
    let walks = walks(&shaders);
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        masked: OnceLock::new(),
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        walks,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    crate::device::made_from_description(true);
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// A stream's subobjects as [`walk`] finds them.
#[derive(Debug, Default, PartialEq, Eq)]
struct Walk {
    /// Each subobject of a known type: its type and offset.
    parts: Vec<(u32, usize)>,
    /// Subobjects of no known size passed over (`VICTORY_STREAM_SKIP`):
    /// type, offset, and the size taken ([`Pass`]).
    passed: Vec<(u32, usize, usize)>,
    /// Where the stream was cut short: the type of no known size, its offset.
    cut: Option<(u32, usize)>,
}

fn kind_at(stream: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([stream[at], stream[at + 1], stream[at + 2], stream[at + 3]])
}

/// Whether subobjects of known types fill `stream` from `at` to its end
/// (less than a subobject's 8 bytes may be left, as [`walk`] leaves them),
/// none of a type in `seen` or twice: a stream holds a type at most once
/// (as D3D12 requires of PC streams).
fn fills(stream: &[u8], mut at: usize, seen: &[u32]) -> bool {
    let mut seen = seen.to_vec();
    while at + 8 <= stream.len() {
        let kind = kind_at(stream, at);
        let Some((size, _)) = subobject(kind) else {
            return false;
        };
        if seen.contains(&kind) {
            return false;
        }
        seen.push(kind);
        at += size;
    }
    at <= stream.len()
}

/// The sizes, in steps of 8 bytes, that a subobject of no known size at `at`
/// can have for the rest of `stream` to be subobjects of known types to its
/// end, with no type twice ([`fills`]; `seen`: the types before it), the
/// smallest first, at most four. Its true size is among them; so is every
/// subobject boundary after it, and a smaller one is possible where its data
/// reads as subobjects: the smallest is a guess, a table is not
/// ([`Pass::Table`]).
fn fits(stream: &[u8], at: usize, seen: &[u32]) -> Vec<usize> {
    let mut seen = seen.to_vec();
    seen.push(kind_at(stream, at));
    let mut sizes = Vec::new();
    let mut size = 8;
    while at + size <= stream.len() && sizes.len() < 4 {
        if fills(stream, at + size, &seen) {
            sizes.push(size);
        }
        size += 8;
    }
    sizes
}

/// What [`walk`] does at a subobject of no known size.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pass {
    /// The rest of the stream is not read (as always before EXP-0041).
    Cut,
    /// Passed over by the size the table gives for its type, when the rest
    /// then fits ([`fits`]); else cut.
    Table(Vec<(u32, usize)>),
    /// Passed over by the smallest size the rest fits, or the table's.
    Smallest(Vec<(u32, usize)>),
}

/// The subobjects of `stream`: each a type and its data, padded to 8 bytes,
/// as long as the types have known sizes ([`subobject`]). At one of no
/// known size, `pass` says whether the rest is read (EXP-0041).
fn walk(stream: &[u8], pass: &Pass) -> Walk {
    let mut w = Walk::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = kind_at(stream, at);
        if let Some((size, _)) = subobject(kind) {
            w.parts.push((kind, at));
            at += size;
            continue;
        }
        let seen: Vec<u32> = w.parts.iter().map(|p| p.0).chain(w.passed.iter().map(|p| p.0)).collect();
        let size = match pass {
            Pass::Cut => None,
            Pass::Table(table) | Pass::Smallest(table) => {
                let fit = fits(stream, at, &seen);
                let listed = table.iter().find(|t| t.0 == kind).map(|t| t.1);
                match (listed, pass) {
                    (Some(size), _) => fit.contains(&size).then_some(size),
                    (None, Pass::Smallest(_)) => fit.first().copied(),
                    _ => None,
                }
            }
        };
        if let Some(size) = size {
            w.passed.push((kind, at, size));
            at += size;
            continue;
        }
        w.cut = Some((kind, at));
        break;
    }
    w
}

/// `VICTORY_STREAM_SKIP` (EXP-0041), what [`walk`] does at a subobject of a
/// type of no known size: unset, cut the stream there (as before);
/// `type:bytes,..` (from the log line of a first run, [`tell_unknown`]):
/// pass over those types by those sizes; `smallest[,type:bytes,..]`: pass
/// over any by the smallest size the rest of its stream fits.
fn stream_pass() -> &'static Pass {
    static PASS: OnceLock<Pass> = OnceLock::new();
    PASS.get_or_init(|| {
        let value = std::env::var("VICTORY_STREAM_SKIP").unwrap_or_default();
        let table: Vec<(u32, usize)> = value
            .split(',')
            .filter_map(|t| {
                let (kind, size) = t.trim().split_once(':')?;
                let (kind, size) = (kind.trim().parse().ok()?, size.trim().parse::<usize>().ok()?);
                (size >= 8 && size % 8 == 0).then_some((kind, size))
            })
            .collect();
        let pass = if value.split(',').any(|t| t.trim() == "smallest") {
            Pass::Smallest(table)
        } else if table.is_empty() {
            Pass::Cut
        } else {
            Pass::Table(table)
        };
        if pass != Pass::Cut {
            tracing::info!(?pass, "VICTORY_STREAM_SKIP: pipeline subobjects of no known size passed over");
        }
        pass
    })
}

/// The first subobject of each type of no known size, logged with its
/// bytes and the sizes the rest of its stream fits: what a size table for the
/// console's own types is learned from.
fn tell_unknown(stream: &[u8], walk: &Walk, kind: u32, at: usize, how: &str) {
    static TOLD: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    {
        let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
        if told.contains(&kind) || told.len() >= 64 {
            return;
        }
        told.push(kind);
    }
    let bytes: Vec<String> = stream[at..stream.len().min(at + 128)].iter().map(|b| format!("{b:02x}")).collect();
    let before: Vec<u32> = walk.parts.iter().filter(|p| p.1 < at).map(|p| p.0).collect();
    let after: Vec<(u32, usize)> = walk.parts.iter().filter(|p| p.1 > at).copied().collect();
    tracing::warn!(
        kind,
        at,
        stream = stream.len(),
        ?before,
        ?after,
        fits = ?fits(stream, at, &before),
        bytes = bytes.join(""),
        "pipeline subobject of a type of no known size, first of its type ({how}; EXP-0041)"
    );
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    crate::device::made_from_description(false);
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    // SAFETY: the stream the title passes, `size` bytes.
    let stream = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    let walk = walk(stream, stream_pass());
    for &(kind, at) in &walk.parts {
        if let Some((_, Some(stage))) = subobject(kind) {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
    }
    for &(kind, at, size) in &walk.passed {
        crate::dropstats::stream_fitted(kind, size);
        tell_unknown(stream, &walk, kind, at, "passed over");
    }
    if let Some((kind, at)) = walk.cut {
        tracing::warn!(
            kind,
            at,
            "pipeline subobject of unknown size; the rest is ignored"
        );
        tell_unknown(stream, &walk, kind, at, "the rest of the stream ignored");
    }
    crate::dropstats::stream(walk.cut.map(|(kind, at)| (kind, desc.size - at)));
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
/// Host pipelines created so far, not loaded from the library (the KLBF bench's "pipelines made"
/// in a tree without the drop counters).
#[cfg(windows)]
pub(crate) fn made() -> u64 {
    library::MADE.load(std::sync::atomic::Ordering::Relaxed)
}
/// Host pipelines loaded from the library so far (the memory census, EXP-0127).
#[cfg(windows)]
pub(crate) fn loaded() -> u64 {
    library::LOADED.load(std::sync::atomic::Ordering::Relaxed)
}
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod samplers;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a
/// title's run: a library grown too large is rebuilt with the pipelines the
/// run used, `library::finish`).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::finish();
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
        // Every subobject of that layout is of a known size: nothing is cut.
        let w = walk(&stream, &Pass::Cut);
        assert_eq!((w.parts.len(), w.cut, w.passed.len()), (15, None, 0));
    }

    /// A stream of subobjects `(type, size)`, each its type then bytes of
    /// 0x77 (the data's words read as no known type).
    fn stream_of(parts: &[(u32, usize)]) -> Vec<u8> {
        let mut s = Vec::new();
        for &(kind, size) in parts {
            s.extend(kind.to_le_bytes());
            s.resize(s.len() + size - 4, 0x77);
        }
        s
    }

    #[test]
    fn walks_stop_at_a_type_of_no_known_size_unless_asked_to_pass_it() {
        // Root signature, rasterizer, a console type 26 of 72 bytes, sample
        // mask, topology, depth format.
        let s = stream_of(&[(0, 16), (10, 48), (26, 72), (9, 8), (14, 8), (16, 8)]);
        let w = walk(&s, &Pass::Cut);
        assert_eq!(w.parts, [(0, 0), (10, 16)]);
        assert_eq!(w.cut, Some((26, 64)));
        // 72 bytes let the rest be known subobjects to the end, and so does
        // every boundary after it.
        assert_eq!(fits(&s, 64, &[0, 10]), [72, 80, 88, 96]);
        for pass in [Pass::Smallest(vec![]), Pass::Table(vec![(26, 72)])] {
            let w = walk(&s, &pass);
            assert_eq!(w.cut, None);
            assert_eq!(w.passed, [(26, 64, 72)]);
            assert_eq!(w.parts.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 10, 9, 14, 16]);
        }
        // A table of other types, or of a size the stream does not fit, cuts.
        assert_eq!(walk(&s, &Pass::Table(vec![(25, 72)])).cut, Some((26, 64)));
        assert_eq!(walk(&s, &Pass::Table(vec![(26, 64)])).cut, Some((26, 64)));
    }

    #[test]
    fn the_smallest_fit_is_a_guess_the_table_is_not() {
        // A console type of 24 bytes whose data words read as sample masks
        // (type 9, 8 bytes).
        let mut s = stream_of(&[(0, 16), (25, 24), (16, 8)]);
        for at in [24, 32] {
            s[at..at + 8].copy_from_slice(&9u64.to_le_bytes());
        }
        // 8 bytes would make two sample masks, which no stream holds; 16
        // reads one out of its data.
        assert_eq!(fits(&s, 16, &[0]), [16, 24, 32]);
        assert_eq!(walk(&s, &Pass::Smallest(vec![])).passed, [(25, 16, 16)]);
        assert_eq!(walk(&s, &Pass::Smallest(vec![(25, 24)])).passed, [(25, 16, 24)]);
        assert_eq!(walk(&s, &Pass::Table(vec![(25, 24)])).parts.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 16]);
        // A type that is in the stream already is no fit either.
        let s = stream_of(&[(0, 16), (25, 8), (0, 16)]);
        assert_eq!(fits(&s, 16, &[0]), [24]);
        // The last subobject takes what is left.
        let s = stream_of(&[(0, 16), (8, 336), (27, 40)]);
        assert_eq!(fits(&s, 352, &[0, 8]), [40]);
        assert_eq!(walk(&s, &Pass::Smallest(vec![])).passed, [(27, 352, 40)]);
        // Two of no known size: the first is passed over only by a size that
        // lets the rest be known ones, which the second is not.
        let s = stream_of(&[(0, 16), (25, 24), (26, 32), (9, 8)]);
        assert_eq!(fits(&s, 16, &[0]), [56, 64]);
        assert_eq!(walk(&s, &Pass::Table(vec![(25, 24), (26, 32)])).cut, Some((25, 16)));
        // Less than a subobject left at the end is left, as before.
        let mut s = stream_of(&[(0, 16), (9, 8)]);
        s.extend([0u8; 4]);
        let w = walk(&s, &Pass::Cut);
        assert_eq!((w.parts.len(), w.cut), (2, None));
    }
}
