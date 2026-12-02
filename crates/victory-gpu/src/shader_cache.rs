//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The switches that pick the form of a translation, by name and value in its
/// key. Without them there, a run with `VICTORY_WAVE_WIDE=0` was served the
/// translations an earlier run of the same executable had cached with the
/// switch unset. Runs with `VICTORY_LOOPS_WAVE=0`, `VICTORY_LDS_FIRST_INIT=0`
/// (the water light's tests, #739), `VICTORY_LDS_INIT_HOIST=0`,
/// `VICTORY_HDR_CLAMP=0`, `VICTORY_SAMPLED_MARKS=1` or `VICTORY_DEFRAG=0` still
/// were. The other switches the translator reads are in the key another way or
/// change no translation: the tests check each of them.
const KEYED: [&str; 36] = [
    "VICTORY_QUAD_HELPERS",
    "VICTORY_WAVE_WIDE",
    "VICTORY_WATER_VOLUME_PORTALS",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_LDS_WRITE_ONLY_OK",
    "VICTORY_LDS_LAST_RESORT",
    "VICTORY_WAVE_WIDE_FALLBACK",
    "VICTORY_WAVE_WIDE_FALLBACK_SKIP",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_HELPER_OWN",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_BOUNDS",
    "VICTORY_NAN_SCRUB",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_MESH_LINK",
    "VICTORY_QUAD_DIVERGENT",
    "VICTORY_THREAD_TICKET",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LDS_BOUNDS_EXEMPT",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_LDS_INIT_HOIST",
    "VICTORY_HDR_CLAMP",
    "VICTORY_SAMPLED_MARKS",
    "VICTORY_DEFRAG",
    // EXP-0128: the console's float instructions in shorter host forms.
    "VICTORY_NV_FLOAT",
    "VICTORY_CODE_TABLE_LDS",
    // upstream #4003: a packed word stored to all four channels as an integer.
    "VICTORY_PACKED_STORE",
];

/// What keys a program that walks ray-tracing structures beside [`build`]:
/// the native ray-tracing rewrite's own files (`VICTORY_TRANSLATOR_HWRT`,
/// `build.rs`) and its sub-switches while `VICTORY_HWRT=1`, each only while
/// on. Programs without a node test do not take them: a change there
/// translates the walkers again and nothing else.
fn walker_key() -> &'static [u8] {
    static KEY: OnceLock<Vec<u8>> = OnceLock::new();
    KEY.get_or_init(|| {
        let mut bytes = env!("VICTORY_TRANSLATOR_HWRT").as_bytes().to_vec();
        if victory_shader::emit::hwrt() {
            // (its instance-step skip, RT-3)
            if victory_shader::emit::hwrt_skip() {
                bytes.extend_from_slice(b"VICTORY_HWRT_SKIP=1\0");
            }
            // (the opaque fast path, RT-4, and its traces culling back faces)
            if victory_shader::emit::hwrt_opaque() {
                bytes.extend_from_slice(b"VICTORY_HWRT_OPAQUE=1\0");
                if victory_shader::emit::hwrt_opaque_cull() {
                    bytes.extend_from_slice(b"VICTORY_HWRT_OPAQUE=2\0");
                }
            }
            // (eight contexts in place of four)
            if victory_shader::emit::hwrt_contexts() != victory_shader::emit::HWRT_CONTEXTS {
                bytes.extend_from_slice(b"VICTORY_HWRT_CONTEXTS=8\0");
            }
            // (the no-software-walk diagnostic)
            if victory_shader::emit::hwrt_no_emulate() {
                bytes.extend_from_slice(b"VICTORY_HWRT_NO_EMULATE=1\0");
            }
            // (the walks' counters)
            if victory_shader::emit::hwrt_count() {
                bytes.extend_from_slice(b"VICTORY_HWRT_COUNT=1\0");
            }
            // (the bound diagnostic: no candidate round trips)
            if victory_shader::emit::hwrt_bound() {
                bytes.extend_from_slice(b"VICTORY_HWRT_BOUND=");
                bytes.push(b'0' + victory_shader::emit::hwrt_bound_level());
                bytes.push(0);
            }
            // (the hardware's own opaque geometry)
            if victory_shader::emit::hwrt_geometry() {
                bytes.extend_from_slice(b"VICTORY_HWRT_GEOMETRY=1\0");
            }
            // (one ray query shared by a program's walks)
            if victory_shader::emit::hwrt_one_query() {
                bytes.extend_from_slice(b"VICTORY_HWRT_ONE_QUERY=1\0");
            }
        }
        bytes
    })
}

/// Whether the program in `container` has a ray-tracing node test
/// (`image_bvh*_intersect_ray`); one that cannot be read counts as having
/// one (it then takes [`walker_key`] too: never a stale translation).
fn walks_rays(container: &[u8]) -> bool {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else { return true };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return true };
    let Ok(programs) = victory_shader::native_programs(part.data) else { return true };
    programs.iter().any(|p| {
        victory_shader::gfx10::decode(&p.code).map_or(true, |code| {
            code.iter().any(|i| matches!(i.name(), Some("image_bvh_intersect_ray" | "image_bvh64_intersect_ray")))
        })
    })
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a translation ([`KEYED`]).
        for name in KEYED {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // And native ray tracing (`VICTORY_HWRT=1`, `native-rt.md`): walk loops driven by the
        // host's ray queries, only while it is on, as above.
        if victory_shader::emit::hwrt() {
            tracing::info!("VICTORY_HWRT=1: the title's 64-bit walk loops are driven by inline ray queries");
            bytes.extend_from_slice(b"VICTORY_HWRT=1");
            bytes.push(0);
            // (its rewrite's own files and sub-switches key the programs that walk ray-tracing
            // structures alone: [`walker_key`])
        }
        // And the NaN scrub (`VICTORY_NAN_SCRUB=1`), only while it is on, as above.
        if std::env::var_os("VICTORY_NAN_SCRUB").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(b"VICTORY_NAN_SCRUB=1");
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Ray-tracing node tests answering no hit (`VICTORY_BVH_NO_HIT=1`,
        // opt-in; off by default and never active with `VICTORY_BVH_BUILDER=1`).
        // Keyed only when active so default full-traversal caches stay valid.
        if victory_shader::emit::bvh_no_hit() {
            bytes.extend_from_slice(b"VICTORY_BVH_NO_HIT=1\0");
        }
        // Structure views picked from the heap read as addresses
        // (`VICTORY_HWRT_VIEWS=1`): only while on, as above.
        if victory_shader::emit::hwrt_views() {
            tracing::info!(
                "VICTORY_HWRT_VIEWS=1: a ray-tracing structure's view picked from the heap and read as data takes its address from the host's table by slot"
            );
            bytes.extend_from_slice(b"VICTORY_HWRT_VIEWS=1\0");
        }
        // Joins taking nothing from edges no lane takes (`VICTORY_MASK_DEAD_EDGES=1`,
        // EXP-0052): only while on, as above.
        if victory_shader::emit::mask_dead_edges() {
            tracing::info!(
                "VICTORY_MASK_DEAD_EDGES=1: a register's join takes nothing from an edge no lane takes (numbers joined with a dead saved EXEC stay numbers)"
            );
            bytes.extend_from_slice(b"VICTORY_MASK_DEAD_EDGES=1\0");
        }
        // Mask ballots, where the halves of console waves meet on their own, taken in the
        // writing block (`VICTORY_PAIR_MASK_BALLOTS=1`, EXP-0053): only while on, as above.
        if victory_shader::emit::pair_mask_ballots() {
            tracing::info!(
                "VICTORY_PAIR_MASK_BALLOTS=1: where console waves' host halves meet on their own, a mask a later block reads as data is balloted in the block that writes it"
            );
            bytes.extend_from_slice(b"VICTORY_PAIR_MASK_BALLOTS=1\0");
        }
        // Node tests answering a miss (`VICTORY_BVH_MISS=1`) by what the switch does: nothing while
        // the structure builder runs (`VICTORY_BVH_BUILDER=1`), so builder-on runs share a key
        // whatever it says; keyed only when active.
        if victory_shader::emit::bvh_miss() {
            bytes.extend_from_slice(b"VICTORY_BVH_MISS=1\0");
        }
        // The halves' shared dwords in device memory where LDS is full
        // (`VICTORY_GROUP_SCRATCH=1`, EXP-0055): only while on, as above.
        if victory_shader::emit::group_scratch() {
            tracing::info!(
                "VICTORY_GROUP_SCRATCH=1: wave64 programs whose own LDS leaves no room keep the dwords their host waves share in a device-memory slot per thread group"
            );
            bytes.extend_from_slice(b"VICTORY_GROUP_SCRATCH=1\0");
        }
        // The reflections' programs in the wave-wide fallback (`VICTORY_REFLECTIONS_WIDE=1`,
        // EXP-0057): only while on, as above.
        if victory_shader::emit::reflections_wide() {
            tracing::info!(
                "VICTORY_REFLECTIONS_WIDE=1: the SSR prepass and the temporal resolves take the wave-wide fallback instead of being left out of it"
            );
            bytes.extend_from_slice(b"VICTORY_REFLECTIONS_WIDE=1\0");
        }
        // The wave-wide form before the approximate local-wave forms (`VICTORY_WIDE_EXACT`,
        // EXP-0058): its value, only while set.
        if let Some(v) = victory_shader::emit::wide_exact() {
            tracing::info!(programs = %v, "VICTORY_WIDE_EXACT: wave64 programs that would take an approximate local-wave form try the wave-wide form first");
            bytes.extend_from_slice(b"VICTORY_WIDE_EXACT=");
            bytes.extend_from_slice(v.as_bytes());
            bytes.push(0);
        }
        // Compute programs that zero their own LDS first (`VICTORY_LDS_ZERO`, EXP-0057): its
        // value, only while set.
        if let Some(v) = victory_shader::emit::lds_zero() {
            tracing::info!(programs = %v, "VICTORY_LDS_ZERO: the named compute programs zero their own LDS before anything else");
            bytes.extend_from_slice(b"VICTORY_LDS_ZERO=");
            bytes.extend_from_slice(v.as_bytes());
            bytes.push(0);
        }
        // EXP-0056 (each only while on, as above): lane-branch LDS regions proven per thread by
        // the bits of their addresses, only the refused regions widened, and one meeting for a
        // run of LDS accesses that cannot touch one byte.
        if victory_shader::emit::lds_thread_bits() {
            tracing::info!(
                "VICTORY_LDS_THREAD_BITS=1: wave64 LDS regions whose addresses hold each thread's index in a bit field stay per lane"
            );
            bytes.extend_from_slice(b"VICTORY_LDS_THREAD_BITS=1\0");
        }
        if victory_shader::emit::lds_region_needs() {
            tracing::info!(
                "VICTORY_LDS_REGION_NEEDS=1: only the LDS regions the analysis refuses ask for the wave-wide form's branches"
            );
            bytes.extend_from_slice(b"VICTORY_LDS_REGION_NEEDS=1\0");
        }
        if victory_shader::emit::lds_runs() {
            tracing::info!(
                "VICTORY_LDS_RUNS=1: where console waves run as two host waves, LDS accesses that cannot touch one byte meet once"
            );
            bytes.extend_from_slice(b"VICTORY_LDS_RUNS=1\0");
        }
        // EXP-0110: the builder's device-memory fences at its own waits (only while on).
        if victory_shader::emit::bvh_wait_fences() {
            tracing::info!(
                "VICTORY_BVH_WAIT_FENCES=1: the structure builder's programs fence where the console waits for their writes"
            );
            bytes.extend_from_slice(b"VICTORY_BVH_WAIT_FENCES=1\0");
        }
        // EXP-0111: LDS atomics whose order does not count, in a run (only while on).
        if victory_shader::emit::lds_atomic_runs() {
            tracing::info!(
                "VICTORY_LDS_ATOMIC_RUNS=1: LDS atomics that return nothing and whose order does not count meet once a run"
            );
            bytes.extend_from_slice(b"VICTORY_LDS_ATOMIC_RUNS=1\0");
        }
        // EXP-0112: the builder's reads by address share their directory looks (only while on).
        if victory_shader::emit::bvh_memory_near() {
            tracing::info!(
                "VICTORY_BVH_MEMORY_NEAR=1: the structure builder's reads of title memory share their directory looks"
            );
            bytes.extend_from_slice(b"VICTORY_BVH_MEMORY_NEAR=1\0");
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    shader_variant(container, None)
}

pub(crate) enum MeshLink<'a> {
    Pixel,
    Mesh(Option<&'a [u8]>),
}

pub(crate) fn linked_shader(container: &[u8], link: MeshLink<'_>) -> Result<HostShader, String> {
    shader_variant(container, Some(link))
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`victory_shader::emit::with_pixel_mask`), cached
/// apart from its plain one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    shader_variant_as(container, None, true)
}

fn shader_variant(container: &[u8], link: Option<MeshLink<'_>>) -> Result<HostShader, String> {
    shader_variant_as(container, link, false)
}

fn shader_variant_as(container: &[u8], link: Option<MeshLink<'_>>, masked: bool) -> Result<HostShader, String> {
    use victory_shader::emit;
    // (The container's name as run logs give it, for the settings that name programs.)
    let translate = |c: &[u8]| {
        let hash = blake3::hash(c).to_hex();
        let run = || match &link {
            None => emit::translate(c),
            Some(MeshLink::Pixel) => emit::link_pixel(c),
            Some(MeshLink::Mesh(pixel)) => emit::link_mesh(c, *pixel),
        };
        let out = emit::with_program(&hash[..16], || if masked { emit::with_pixel_mask(run) } else { run() });
        // (on this thread, of the program just translated)
        let record = emit::take_quad_record();
        if out.is_ok() {
            quad_record::note(&hash[..16], c, &record);
        }
        out.map_err(|e| e.to_string())
    };
    let mut key = build();
    if walks_rays(container) {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        hasher.update(walker_key());
        key = *hasher.finalize().as_bytes();
    }
    if let Some(link) = &link {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        match link {
            MeshLink::Pixel => {
                hasher.update(b"linked pixel");
            }
            MeshLink::Mesh(pixel) => {
                hasher.update(b"linked mesh");
                if let Some(pixel) = pixel {
                    hasher.update(pixel);
                }
            }
        }
        key = *hasher.finalize().as_bytes();
    }
    if masked {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        hasher.update(b"pixel-mask");
        key = *hasher.finalize().as_bytes();
    }
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate),
        None => translate(container),
    }?;
    // (`VICTORY_HWRT_VIEWS=1`: which programs take structure addresses by heap slot, once each.)
    if shader.root_srvs.contains(&emit::SLOT_VIEW_ADDRESSES) {
        static NAMED: std::sync::Mutex<Vec<[u8; 8]>> = std::sync::Mutex::new(Vec::new());
        let hash = blake3::hash(container);
        let id: [u8; 8] = hash.as_bytes()[..8].try_into().unwrap_or_default();
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        if !named.contains(&id) {
            named.push(id);
            tracing::warn!(shader = %&hash.to_hex()[..16], "hwrt views: translated with structure addresses by view heap slot");
        }
    }
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

/// The summary of [`quad_record`] so far (`VICTORY_QUAD_RECORD=1`), or `None` when the
/// switch is off or no translated program had such a site.
pub fn quad_record_summary() -> Option<String> {
    quad_record::summary()
}

/// EXP-0050, `VICTORY_QUAD_RECORD=1` (off by default; changes no translation): one log line
/// per translated program where the translation does not keep the console's semantics
/// exactly — a quad read in pixel code not every lane runs (`VICTORY_QUAD_DIVERGENT`: a lane
/// whose source lane is elsewhere takes its own value, so that derivative is 0), an
/// implicit-derivative sample there, or an approximate form (the wave-wide fallback, local
/// waves) — with the program's hash, the name its container holds, and the counts, plus a
/// running summary. Only translations are seen: a run served from the shader cache logs
/// nothing (a new build, or `victory shaders` after one, translates every program once).
mod quad_record {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    use victory_shader::emit::QuadRecord;

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_QUAD_RECORD").is_some_and(|v| v == "1"))
    }

    /// Totals: programs with a record, guarded quad reads (sites, programs), programs given
    /// helper lanes, programs refused them, implicit derivatives in divergent code (sites,
    /// programs), of those hoisted, of those kept, gradient samples there, approximate forms,
    /// implicit derivatives in proven waterfall loops.
    static TOTALS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

    /// The shader's name as its container holds it (`PS_<name>_<hash>_Wrapped`, the SGD5
    /// record's name), without the hash and the suffix; the shader group (folder) is not in
    /// the container. Pure, for testing.
    pub(super) fn name_of(container: &[u8]) -> Option<String> {
        let mut first: Option<String> = None;
        for at in 0..container.len().saturating_sub(3) {
            let head = &container[at..at + 3];
            if !matches!(head, b"PS_" | b"VS_" | b"CS_" | b"MS_") {
                continue;
            }
            if at > 0 && (container[at - 1].is_ascii_alphanumeric() || container[at - 1] == b'_') {
                continue;
            }
            let len = container[at..]
                .iter()
                .take(128)
                .take_while(|&&b| b.is_ascii_alphanumeric() || b == b'_')
                .count();
            if len < 5 {
                continue;
            }
            let name = String::from_utf8_lossy(&container[at..at + len]).into_owned();
            if let Some(stem) = name.strip_suffix("_Wrapped") {
                // `_<8 hex digits>` before the suffix
                let stem = match stem.rsplit_once('_') {
                    Some((base, h)) if h.len() == 8 && h.bytes().all(|b| b.is_ascii_hexdigit()) => base,
                    _ => stem,
                };
                return Some(stem.to_owned());
            }
            first.get_or_insert(name);
        }
        first
    }

    /// One line of `record` for program `hash`.
    pub(super) fn line(hash: &str, name: Option<&str>, r: &QuadRecord) -> String {
        let helpers = if r.quad_helpers {
            " helper-lanes"
        } else if r.quad_helpers_refused {
            " helper-lanes-refused"
        } else {
            ""
        };
        format!(
            "QUAD-RECORD {hash} {} quad_guarded={}{helpers} implicit_divergent={} hoisted={} waterfall={} kept={} grad_divergent={} form={}",
            name.unwrap_or("?"),
            r.quad_guarded,
            r.implicit_divergent,
            r.implicit_hoisted,
            r.implicit_waterfall,
            r.implicit_kept,
            r.grad_divergent,
            r.form.unwrap_or("-"),
        )
    }

    pub(super) fn note(hash: &str, container: &[u8], r: &QuadRecord) {
        if !on() || !r.any() {
            return;
        }
        static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
        {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.get_or_insert_with(HashSet::new).insert(hash.to_owned()) {
                return;
            }
        }
        let add = |i: usize, n: u64| TOTALS[i].fetch_add(n, Ordering::Relaxed);
        let programs = add(0, 1) + 1;
        add(1, r.quad_guarded.into());
        add(2, u64::from(r.quad_guarded > 0));
        add(3, u64::from(r.quad_helpers));
        add(4, u64::from(r.quad_helpers_refused));
        add(5, r.implicit_divergent.into());
        add(6, u64::from(r.implicit_divergent > 0));
        add(7, r.implicit_hoisted.into());
        add(8, r.implicit_kept.into());
        add(9, r.grad_divergent.into());
        add(10, u64::from(r.form.is_some()));
        add(11, r.implicit_waterfall.into());
        tracing::info!("{}", line(hash, name_of(container).as_deref(), r));
        if programs.is_multiple_of(250) {
            if let Some(s) = summary() {
                tracing::info!("{s}");
            }
        }
    }

    pub(super) fn summary() -> Option<String> {
        let t = |i: usize| TOTALS[i].load(Ordering::Relaxed);
        (on() && t(0) > 0).then(|| {
            format!(
                "QUAD-RECORD summary: {} programs; quad reads in divergent pixel code {} in {} programs \
                 (helper lanes given {}, refused {}); implicit derivatives there {} in {} programs \
                 (hoisted {}, in proven waterfall loops {}, kept {}); gradient samples there {}; \
                 approximate forms {}",
                t(0),
                t(1),
                t(2),
                t(3),
                t(4),
                t(5),
                t(6),
                t(7),
                t(11),
                t(8),
                t(9),
                t(10)
            )
        })
    }
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // Native ray tracing's bindings (`VICTORY_HWRT=1`): a last word only when on, so the
    // entries of every other translation stay as they were.
    if s.hwrt {
        word(&mut out, 1);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let hwrt = if r.0.is_empty() { false } else { r.word()? == 1 };
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        hwrt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            hwrt: true,
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn quad_records_name_the_program_by_its_container() {
        let container = b"DXBC....\0\0x_PS_Nope\0..PS_TexturedDeferred_7095f810_Wrapped\0..";
        assert_eq!(quad_record::name_of(container).as_deref(), Some("PS_TexturedDeferred"));
        assert_eq!(quad_record::name_of(b"..CS_TraceShadowRays_Half\0").as_deref(), Some("CS_TraceShadowRays_Half"));
        assert_eq!(quad_record::name_of(b"no name here"), None);
        let rec = victory_shader::emit::QuadRecord {
            quad_guarded: 3,
            quad_helpers: true,
            implicit_divergent: 2,
            implicit_hoisted: 1,
            implicit_kept: 1,
            ..Default::default()
        };
        assert_eq!(
            quad_record::line("e964738995d0f0b0", Some("PS_TexturedDeferred"), &rec),
            "QUAD-RECORD e964738995d0f0b0 PS_TexturedDeferred quad_guarded=3 helper-lanes implicit_divergent=2 hoisted=1 waterfall=0 kept=1 grad_divergent=0 form=-"
        );
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// Toggling `VICTORY_BVH_NO_HIT` or `VICTORY_BVH_BUILDER` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key_with = |no_hit: Option<&str>, builder: Option<&str>, miss: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_BVH_NO_HIT")
            .env_remove("VICTORY_BVH_BUILDER")
            .env_remove("VICTORY_BVH_MISS");
            if let Some(v) = miss {
                cmd.env("VICTORY_BVH_MISS", v);
            }
            if let Some(v) = no_hit {
                cmd.env("VICTORY_BVH_NO_HIT", v);
            }
            if let Some(v) = builder {
                cmd.env("VICTORY_BVH_BUILDER", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let key = |no_hit, builder| key_with(no_hit, builder, None);
        let default_key = key(None, None);
        let disabled = key(Some("0"), None);
        let builder_on = key(None, Some("1"));
        let builder_overrides_no_hit = key(Some("1"), Some("1"));
        let opt_in_on = key(Some("1"), None);
        let opt_in_builder_off = key(Some("1"), Some("0"));
        assert_eq!(default_key, disabled, "default is off and matches VICTORY_BVH_NO_HIT=0");
        assert_eq!(default_key, builder_on, "default shares key with VICTORY_BVH_BUILDER=1");
        assert_eq!(
            default_key, builder_overrides_no_hit,
            "VICTORY_BVH_BUILDER=1 disables VICTORY_BVH_NO_HIT=1"
        );
        assert_eq!(opt_in_on, opt_in_builder_off, "opt-in no-hit shares one key");
        assert_ne!(default_key, opt_in_on, "VICTORY_BVH_NO_HIT=1 must use a distinct key");
        // VICTORY_BVH_MISS by its effect: nothing with the builder on.
        let miss_builder_on = key_with(None, Some("1"), Some("1"));
        let miss = key_with(None, None, Some("1"));
        assert_eq!(builder_on, miss_builder_on, "VICTORY_BVH_MISS=1 does nothing with the builder on");
        assert_eq!(default_key, key_with(None, None, Some("0")), "VICTORY_BVH_MISS=0 is the default");
        assert_ne!(default_key, miss, "VICTORY_BVH_MISS=1 must use a distinct key");
    }

    /// Every switch the translator reads (`victory_shader::emit::SWITCHES`,
    /// gathered from its sources at build time) is in the key by name
    /// ([`KEYED`]), in it another way, or changes no translation. A new one
    /// that is none of these fails here instead of being served translations
    /// made without it.
    #[test]
    fn every_switch_of_the_translator_is_in_the_key() {
        // `loop_limit`, `group_sync`, `early_depth`, `shader_opt`, `bvh_no_hit` (which reads
        // `VICTORY_BVH_BUILDER` too), `hwrt_views`, `mask_dead_edges`, and `host_settings`
        // (`host_rdna`).
        const ELSEWHERE: &[&str] = &[
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_GROUP_SYNC",
            "VICTORY_EARLY_DEPTH",
            "VICTORY_SHADER_OPT",
            "VICTORY_BVH_NO_HIT",
            "VICTORY_BVH_BUILDER",
            "VICTORY_HWRT_VIEWS",
            "VICTORY_MASK_DEAD_EDGES",
            "VICTORY_PAIR_MASK_BALLOTS",
            "VICTORY_BVH_MISS",
            "VICTORY_GROUP_SCRATCH",
            "VICTORY_REFLECTIONS_WIDE",
            "VICTORY_WIDE_EXACT",
            "VICTORY_LDS_ZERO",
            "VICTORY_LDS_THREAD_BITS",
            "VICTORY_LDS_REGION_NEEDS",
            "VICTORY_LDS_RUNS",
            "VICTORY_BVH_WAIT_FENCES",
            "VICTORY_LDS_ATOMIC_RUNS",
            "VICTORY_BVH_MEMORY_NEAR",
            "VICTORY_RDNA_FLOAT",
            "VICTORY_HWRT",
            "VICTORY_HWRT_SKIP",
            "VICTORY_HWRT_OPAQUE",
            "VICTORY_HWRT_CONTEXTS",
            "VICTORY_HWRT_NO_EMULATE",
            "VICTORY_HWRT_COUNT",
            "VICTORY_HWRT_GEOMETRY",
            "VICTORY_HWRT_BOUND",
            "VICTORY_HWRT_ONE_QUERY",
        ];
        // What it says or writes out beside a translation, the host it is told
        // of (`host_settings` holds what it learns of it), where its tools are,
        // and its tests'.
        const NOT_TRANSLATION: &[&str] = &[
            "VICTORY_WAVE_WHY",
            "VICTORY_DESC_WHY",
            "VICTORY_EMIT_DUMP",
            "VICTORY_SHADER_CENSUS",
            "VICTORY_ADAPTER",
            "VICTORY_WARP",
            "VICTORY_D3D12_DEBUG",
            "VICTORY_DXIL",
            "VICTORY_PC_DXC",
            "VICTORY_CONSOLE_DXC",
            "VICTORY_DIFF_ONLY",
            "VICTORY_PROBE",
            "VICTORY_REF_VS",
            "VICTORY_REF_PS",
            "VICTORY_SHADER_SOURCE_HASH",
            "VICTORY_SHADER_SWITCHES",
            "VICTORY_REQUIRE_HW_GPU",
            // (native ray tracing's offline tests: the shader book, a dump folder)
            "VICTORY_HWRT_BOOK",
            "VICTORY_HWRT_WHY",
            "VICTORY_HWRT_WHY_MASK",
            "VICTORY_HWRT_DUMP",
            // (the title-program test: `emit::title_tests`)
            "VICTORY_TITLE_PROGRAMS",
            "VICTORY_TITLE_FORMS",
            "VICTORY_TITLE_SEEDS",
            "VICTORY_TITLE_GROUPS",
            "VICTORY_TITLE_DUMP",
            "VICTORY_TITLE_STOP_IF",
            "VICTORY_TITLE_TIMES",
        ];
        let read: Vec<&str> = victory_shader::emit::SWITCHES.split(',').filter(|s| !s.is_empty()).collect();
        assert!(read.contains(&"VICTORY_WAVE_WIDE"), "the translator's switches are listed: {read:?}");
        let unkeyed: Vec<&str> = read
            .iter()
            .copied()
            .filter(|s| !KEYED.contains(s) && !ELSEWHERE.contains(s) && !NOT_TRANSLATION.contains(s))
            .collect();
        assert!(unkeyed.is_empty(), "switches the translator reads that the shader cache's key leaves out: {unkeyed:?}");
        // And no name above is one the translator no longer reads.
        for name in KEYED.iter().chain(ELSEWHERE).chain(NOT_TRANSLATION) {
            assert!(read.contains(name), "{name} is not read by the translator any more");
        }
    }
}
