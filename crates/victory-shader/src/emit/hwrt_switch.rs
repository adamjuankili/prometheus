//! The native ray-tracing rewrite's sub-switches (EXP-0115): kept apart from `mod.rs` so that
//! adding or changing one keys only the programs that walk ray-tracing structures again
//! (`VICTORY_TRANSLATOR_HWRT`, the build script's walker hash), not every translation.

use super::HWRT_CONTEXTS;

#[cfg(test)]
thread_local! {
    /// [`hwrt_opaque`] for the tests of one thread.
    pub(crate) static HWRT_OPAQUE_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_OPAQUE=1` (with [`hwrt`]; off by default, RT-4, EXP-0115): the opaque fast path.
/// A walk that narrows its extent and whose texture reads (if any) do not steer it traces with
/// `RAY_FLAG_FORCE_OPAQUE`: the hardware walks to its closest hit alone (no candidate goes back
/// to the title's code), and the title's code then sees that hit as one instance step and one
/// triangle step. The hardware's hits are a superset of the title's (its mask a superset, no
/// culling), so a hit the title takes is the title's closest; where the title turns the instance
/// or the triangle down, the walk starts over on the candidate path. Part of the translation:
/// the shader cache keys on it while it is on.
pub fn hwrt_opaque() -> bool {
    #[cfg(test)]
    if let Some(on) = HWRT_OPAQUE_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_OPAQUE").is_some_and(|v| v == "1" || v == "2"))
}

#[cfg(test)]
thread_local! {
    /// [`hwrt_opaque_cull`] for the tests of one thread.
    pub(crate) static HWRT_OPAQUE_CULL_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_OPAQUE=2`: [`hwrt_opaque`], and its opaque traces cull back faces
/// (`RAY_FLAG_CULL_BACK_FACING_TRIANGLES`) as the title's walk does, with the title's cull
/// mode in the host instances' flags (the host's `VICTORY_HWRT_CULL` follows it). Exact because
/// every 64-bit walk loop rejects by facing with the instance's own cull mode (EXP-0034's
/// census) and the host flags give the hardware that mode (`trace_tests::culling_on_the_card_is_the_titles`);
/// without it a closest back face (a ray from a shadowed side through its own object) is a hit the
/// title turns down, and the walk starts over on the candidate path.
pub fn hwrt_opaque_cull() -> bool {
    #[cfg(test)]
    if let Some(on) = HWRT_OPAQUE_CULL_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_OPAQUE").is_some_and(|v| v == "2"))
}

/// `VICTORY_HWRT_NO_EMULATE=1` (with [`hwrt`]; a diagnostic, off by default, EXP-0115; it
/// changes the picture): a rewritten 64-bit walk whose lane finds no context or no finite ray
/// starts in `MISS` in place of walking the title's structures in software. The walks' time with
/// and without it is what those software walks cost. Part of the translation: the shader cache
/// keys on it while on.
pub fn hwrt_no_emulate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_NO_EMULATE").is_some_and(|v| v == "1"))
}

/// `VICTORY_HWRT_BOUND=1` (with [`hwrt`]; a diagnostic that changes the picture, never a
/// default, EXP-0115): the bound of the walks without candidate round trips. Every rewritten
/// 64-bit walk that narrows takes the opaque path (`RAY_FLAG_FORCE_OPAQUE`, the committed hit
/// shown to the title's code once) with no start-over, whatever the title says of the hit; every
/// other trace (walks that do not narrow, the 32-bit wave walks) is `RAY_FLAG_FORCE_OPAQUE` too,
/// so it gets no candidate at all. `=2`: the same traces, then every lane misses (no hit shown:
/// the traversal and the title's code for a miss); `=3`: no trace at all, every lane misses (the
/// title's code for a miss alone). The three apart split the walks' time into the hit's code,
/// the traversal and the rest. Part of the translation (the walkers' key) while on.
pub fn hwrt_bound() -> bool {
    hwrt_bound_level() > 0
}

/// [`hwrt_bound`]'s level: 0 off, 1, 2 or 3.
pub fn hwrt_bound_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_HWRT_BOUND").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    /// [`hwrt_geometry`] for the tests of one thread.
    pub(crate) static HWRT_GEOMETRY_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_GEOMETRY=1` (with [`hwrt`]; off by default, EXP-0115): the hardware takes
/// opaque geometry itself. Host instances of bottom levels the title marked all opaque are
/// `FORCE_OPAQUE` (the host's part); a walk that narrows its extent and is not the opaque path's
/// traces without forcing, so its query returns only the other geometry's triangles as
/// candidates (the title's code runs on those as before: alpha tests) and commits opaque hits on
/// its own. When no candidate is left and the committed hit is closer than the title's extent
/// (one the title has not seen), the title's code is shown it as an instance step and a triangle
/// step; where it turns that hit down, the walk starts over with `RAY_FLAG_FORCE_NON_OPAQUE` (every
/// triangle a candidate, as without the switch) and shows nothing more after it. Every other
/// trace carries `RAY_FLAG_FORCE_NON_OPAQUE`, so nothing else changes. Part of the translation:
/// the shader cache keys on it while on.
pub fn hwrt_geometry() -> bool {
    #[cfg(test)]
    if let Some(on) = HWRT_GEOMETRY_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_GEOMETRY").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`hwrt_count`] for the tests of one thread.
    pub(crate) static HWRT_COUNT_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_COUNT=1` (with [`hwrt`]; a measurement, off by default, EXP-0115): the rewritten
/// 64-bit walks count, a wave at a time, into the root UAV [`SLOT_HWRT_COUNT`]: entries, those
/// with no context or no finite ray (they walk in software), entries in `MISS`, node tests by
/// mode (software steps, candidate steps, misses), the opaque path's start-overs, and
/// `Proceed`s. The picture does not change. Part of the translation: the shader cache keys on it
/// while on.
pub fn hwrt_count() -> bool {
    #[cfg(test)]
    if let Some(on) = HWRT_COUNT_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_COUNT").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`hwrt_contexts`] for the tests of one thread.
    pub(crate) static HWRT_CONTEXTS_FOR_TESTS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The contexts (host TLASes) a rewritten walker binds: [`HWRT_CONTEXTS`] (4), or 8 with
/// `VICTORY_HWRT_CONTEXTS=8` (off by default, EXP-0115): `t0`-`t<n-1>, space900` the TLASes,
/// `t<n>` the HWRT table. The title builds five top levels a frame (B-0208): with four contexts
/// the walks of the one let go of find no context and walk the title's structures in software.
/// Part of the translation and of the host's root signature: the shader cache keys on it while
/// on.
pub fn hwrt_contexts() -> u32 {
    #[cfg(test)]
    if let Some(n) = HWRT_CONTEXTS_FOR_TESTS.with(std::cell::Cell::get) {
        return n;
    }
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| if std::env::var_os("VICTORY_HWRT_CONTEXTS").is_some_and(|v| v == "8") { 8 } else { HWRT_CONTEXTS })
}

#[cfg(test)]
thread_local! {
    /// [`hwrt_one_query`] for the tests of one thread.
    pub(crate) static HWRT_ONE_QUERY_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_ONE_QUERY=1` (with [`hwrt`]; off by default, EXP-0115 / EXP-0124's (a)): the
/// rewritten walks of a program share one ray query when none of them lies inside another's
/// loop, in place of one query each allocated at the function's entry (a 12-walk program kept
/// 12 alive). The walks run one after the other, so the results are the same. Part of the
/// translation: the shader cache keys on it while on.
pub fn hwrt_one_query() -> bool {
    #[cfg(test)]
    if let Some(on) = HWRT_ONE_QUERY_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_ONE_QUERY").is_some_and(|v| v == "1"))
}
