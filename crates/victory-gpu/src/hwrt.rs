//! Native hardware ray tracing by candidate injection (`VICTORY_HWRT*`).
//!
//! The title traverses its own ray-tracing structures in compute code and
//! asks the hardware only for one node test at a time. The plan keeps the
//! title's own triangle, culling, alpha and hit code and replaces only the
//! walk with an inline ray query over host structures that mirror the
//! title's: every host candidate is handed to the title's code as the node
//! its walk would have reached. The emulated walk stays for every lane the
//! mirror cannot serve.
//!
//! - [`stats`] (`VICTORY_HWRT_STATS=1`, RT-0): what the title traces and
//!   builds, counted on the host. Changes nothing.
//! - [`mirror`] (RT-1): the mirror of the title's structures, as a CPU
//!   reference with unit tests; the card's decode pass is to match it.
//! - [`check`] (`VICTORY_HWRT_CHECK=1`, RT-1b): the model held against the
//!   title's own structures, read back from the card in real frames.

#[cfg(windows)]
pub(crate) mod check;
#[cfg(windows)]
pub(crate) mod compare;
#[cfg(windows)]
pub(crate) mod decode;
pub(crate) mod direct;
#[cfg(windows)]
pub(crate) mod put;
#[cfg(windows)]
pub(crate) mod probe;
#[cfg(windows)]
pub(crate) mod shapes;
#[cfg(windows)]
pub(crate) mod spans;
#[cfg(windows)]
pub(crate) mod host;
pub(crate) mod mirror;
#[cfg(windows)]
pub(crate) mod slots;
#[cfg(windows)]
pub(crate) mod census;
pub(crate) mod counts;
#[cfg(windows)]
pub(crate) mod leaves;
#[cfg(windows)]
pub(crate) mod load;
pub(crate) mod stats;
#[cfg(windows)]
pub(crate) mod timing;
#[cfg(all(test, windows))]
mod trace_tests;

/// `VICTORY_HWRT_LEAVES=1` (with `VICTORY_HWRT=1`; design 5a, v3): host
/// BLASes hold two primitives a node of the leaf run only (primitive `p` is
/// guest pointer `((first + p / 2) << 3) | (p & 1)`, `first` = the header's
/// dword 13 / 64), as many leaves as the build's triangles at most; the HWRT
/// table says version 3. Only with a shader that reads version 3.
pub(crate) fn leaves_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_HWRT_LEAVES"))
}

/// `VICTORY_HWRT_LAZY=1` (with `VICTORY_HWRT=1`): a refit of a dynamic
/// structure the host mirrors updates its host BLAS only when a top level
/// names it, at that top level's place (refits no top level names in between
/// are one update; ones never named, none).
pub(crate) fn lazy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_HWRT_LAZY"))
}

/// `VICTORY_HWRT_SLOTS=1` (with `VICTORY_HWRT=1`): each host instance's
/// `InstanceID` is the slot of a node of its description in the guest top
/// level the title's builder made ([`slots`]), not the description's index:
/// the builder orders and splits the instance nodes itself.
pub(crate) fn slots_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_HWRT_SLOTS"))
}

/// `VICTORY_HWRT=1`: host structures mirror the title's (RT-1b) and walker
/// translations use them (RT-2). Needs the title's builder
/// (`VICTORY_BVH_BUILDER=1`): without it there is nothing to mirror.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT"))
}

/// `VICTORY_HWRT_TRACE=1` (with `VICTORY_HWRT=1`): host structures built for
/// the walks: empty slots are zero-area triangles at real vertices (spread
/// like the geometry, not a knot at one corner); dynamic bottom levels stay
/// fast-build (B-0201: NaN slots and fast-trace refits were worse).
pub(crate) fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_HWRT_TRACE"))
}

/// `VICTORY_HWRT_NATIVE_BUILD=1` (full RT-4, EXP-0115; with
/// `VICTORY_HWRT_DIRECT=1`): the host writes the title's bottom levels from
/// their build inputs ([`load`]: lone leaves in input order) and the title's
/// builder leaves them out; the mirror decodes and builds them as before.
pub(crate) fn native_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| direct_on() && crate::switch::on("VICTORY_HWRT_NATIVE_BUILD"))
}

/// `VICTORY_HWRT_NATIVE_FLAT=1` (with `VICTORY_HWRT_NATIVE_BUILD`; an
/// experiment, EXP-0115): no box tree over the native leaves (the root the
/// first leaf, no header bounds, as before 9712b13). With every top level in
/// a context (`VICTORY_HWRT_CONTEXTS=8`) no walk should step the guest tree
/// in software; if the walks' time does not move without it, none does.
pub(crate) fn native_flat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_NATIVE_FLAT"))
}

/// `VICTORY_HWRT_DIRECT=1` (RT-4, EXP-0035; with `VICTORY_HWRT=1`): the
/// host writes the title's top levels from their instance descriptions
/// ([`direct`], [`put`]) and the title's builder leaves them out.
pub(crate) fn direct_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_HWRT_DIRECT"))
}

/// `VICTORY_HWRT_KEEP_VALID=1` (EXP-0115; off by default): a top level with
/// an instance whose bottom level is not mirrored (never built on the host,
/// or decoded with pages missing) keeps a valid context. Without it every ray
/// of that top level walks the title's structures in software (B-0236: about
/// half the top levels a frame, ~30,000 lanes of f22a76fc alone); with it
/// the instance is the placeholder under mask 0 (or its partial host BLAS),
/// so rays that would hit it miss it until it is mirrored (a few instances of
/// some 6,700 a frame).
pub(crate) fn keep_valid() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_KEEP_VALID"))
}

/// `VICTORY_HWRT_TRACE_BUILDS=1` (EXP-0115; off by default): the host BLASes of
/// the title's dynamic bottom levels are built `PREFER_FAST_TRACE` (with
/// `ALLOW_UPDATE`) in place of `PREFER_FAST_BUILD`: built fast-build first, then rebuilt
/// fast-trace once updated twice, [`trace_upgrades`] a frame (all at once at a scene's start
/// crashed the title twice, B-0263, B-0265), then updated with that. B-0256: with no candidate
/// round trip at all the hardware traversal alone took ~50 ms a frame; most
/// bottom levels are dynamic and fast-build.
pub(crate) fn trace_builds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_TRACE_BUILDS"))
}

/// Fast-trace rebuilds a frame at most (`VICTORY_HWRT_TRACE_UPGRADES`, 1-1000,
/// default 4): a dynamic host BLAS is built fast-build and rebuilt fast-trace
/// once it has been updated twice, this many a frame ([`trace_builds`]).
pub(crate) fn trace_upgrades() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_HWRT_TRACE_UPGRADES").ok().and_then(|v| v.trim().parse().ok()).filter(|n| (1..=1000).contains(n)).unwrap_or(4))
}

/// `VICTORY_HWRT_KEEP_REPLACED=1` (EXP-0115; off by default): a host BLAS
/// replaced by a rebuild into a new buffer (a fast-trace one is bigger than its
/// fast-build one, so with [`trace_builds`] that is common) lives on for a few
/// frames. A top level built before the replacement names the old address, and
/// the walks that trace it later in the frame read it: freed, that memory gave
/// them garbage (the suspect of B-0263, B-0265..B-0270, B-0279..B-0281: the
/// title's code writing to 0, only with fast-trace rebuilds).
pub(crate) fn keep_replaced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_KEEP_REPLACED"))
}

/// `VICTORY_HWRT_REFIT_BUILDS=1` (EXP-0115; off by default): a build of the
/// title's of a bottom level whose host BLAS has the same primitive count is a
/// host update (`PERFORM_UPDATE`) in place of a rebuild, up to
/// [`most_refits`] updates in a row. With `VICTORY_HWRT_TRACE_BUILDS` the
/// fast-trace quality is then paid at the first build and every
/// [`most_refits`] updates, not a frame (B-0261: fast-trace builds took the
/// mirror from 6.6 to 36.6 ms a frame). Exact: an update refits the BVH to the
/// new triangles (a host BLAS has no index buffer); only its quality can drop.
pub(crate) fn refit_builds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_REFIT_BUILDS"))
}

/// `VICTORY_HWRT_CLEAN_TRIS=1` (EXP-0115; off by default): the decode pass
/// collapses a leaf triangle that is not finite, has a vertex outside its
/// bottom level's header bounds, has no area, or has an edge longer than the
/// bounds' diagonal, to a zero-area point at one of its vertices inside (else
/// the bounds' centre). It stays a primitive, so primitive n is still the
/// title's record n. The shapes census (B-0322) found 21 % of the decoded leaf
/// triangles degenerate, 17 % with a vertex at the origin, 11 % outside their
/// bounds and 2 % with an edge over 100 m: world-sized boxes in the host
/// BLASes that every ray tests (a clean probe at ~30 Mrays/s) and hits
/// (garbage surfaces for the title's hit code).
///
/// `=2`, the tight rule: a vertex counts as outside only a quarter of the
/// bounds and 1 m beyond them, or at the origin while the origin lies outside
/// the bounds; no edge rule (B-0326's flickering shadows: triangles a little
/// outside their bounds after a refit were collapsed too). Not finite and no
/// area as with 1.
pub(crate) fn clean_tris() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_HWRT_CLEAN_TRIS").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Host updates of a bottom level in a row before the next is a rebuild:
/// `VICTORY_HWRT_MOST_REFITS` (1-1000), else [`host::MOST_REFITS`] (16).
pub(crate) fn most_refits() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_HWRT_MOST_REFITS").ok().and_then(|v| v.trim().parse().ok()).filter(|n| (1..=1000).contains(n)).unwrap_or(host::MOST_REFITS)
    })
}

/// `VICTORY_HWRT_CULL=1` (design 5a, the opaque fast path): host instances
/// carry the title's cull flags (`TRIANGLE_CULL_DISABLE`,
/// `TRIANGLE_FRONT_COUNTERCLOCKWISE`, its flag bits 0-1), so a ray with
/// `RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES` culls as
/// the title's walk does; contribution bit 0 says the facing the hardware
/// reports is swapped.
pub(crate) fn cull() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (and with VICTORY_HWRT_OPAQUE=2, whose opaque traces cull so)
    *ON.get_or_init(|| crate::switch::on("VICTORY_HWRT_CULL") || victory_shader::emit::hwrt_opaque_cull())
}
