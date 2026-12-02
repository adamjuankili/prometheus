//! Native ray tracing's rewrite of the title's 64-bit walk loops (`lower/rayquery.rs`):
//! synthetic walks in the title's forms ([`crate::hwrt::tests::walk_program`]) translate with
//! `VICTORY_HWRT=1` to DXIL that drives the walk with an inline ray query and passes the
//! validator (`dxil.dll`, when present); without the switch, or for shapes the recognition
//! refuses, the walk stays the emulated one.

use super::lower::rayquery::EMITTED;
use super::{lower, validator};
use crate::hwrt::tests::{Form, walk_program};
use crate::{io, ir, resource, structure};

/// Runs `f` with [`super::hwrt`] as `on` and [`super::hwrt_skip`] as `skip` on this thread.
fn with_hwrt<T>(on: bool, skip: bool, f: impl FnOnce() -> T) -> T {
    let before = super::HWRT_FOR_TESTS.with(|c| c.replace(Some(on)));
    let skip_before = super::HWRT_SKIP_FOR_TESTS.with(|c| c.replace(Some(skip)));
    let out = f();
    super::HWRT_FOR_TESTS.with(|c| c.set(before));
    super::HWRT_SKIP_FOR_TESTS.with(|c| c.set(skip_before));
    out
}

/// The form lowered; whether the rewrite took it, and the ray-query calls it emitted
/// (`TraceRayInline`, `Proceed`, `CommitNonOpaqueTriangleHit`, same-instance checks). Validated
/// when the validator is there.
fn lowered(form: Form, on: bool, skip: bool) -> (bool, [u32; 5]) {
    let native = walk_program(form);
    with_hwrt(on, skip, || {
        EMITTED.with(|e| e.set([0; 5]));
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .unwrap_or_else(|e| panic!("{form:?}: {e}"));
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = l.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("{form:?} (VICTORY_HWRT {on}, skip {skip}): DXIL validation failed: {e}"));
        }
        (l.hwrt, EMITTED.with(|e| e.get()))
    })
}

#[test]
fn the_walk_forms_are_driven_by_a_ray_query() {
    for form in [Form::Title, Form::Direct, Form::Fixed] {
        let (hwrt, [traces, proceeds, commits, checks, leaves]) = lowered(form, true, false);
        assert!(hwrt, "{form:?}");
        // The v3 leaves' first node, read where the table says version 3 (one place a walk).
        assert_eq!(leaves, 1, "{form:?}");
        // One trace a context (a root SRV each), the first Proceed on entry, the next at the
        // way out; a commit where the title narrows its extent.
        assert_eq!((traces, proceeds, checks), (4, 2, 0), "{form:?}");
        assert_eq!(commits, u32::from(form != Form::Fixed), "{form:?}");
    }
}

#[test]
fn the_skip_asks_the_next_candidate_s_instance() {
    for form in [Form::Title, Form::Direct, Form::Fixed] {
        let (hwrt, [traces, proceeds, _, checks, _]) = lowered(form, true, true);
        assert!(hwrt, "{form:?}");
        assert_eq!((traces, proceeds, checks), (4, 2, 1), "{form:?}");
    }
}

/// `VICTORY_HWRT_OPAQUE=1`: a walk that narrows its extent gets the opaque trace on entry (one
/// `Proceed`, the committed hit) and, at the way out, a start over on the candidate path where
/// the title turns the committed instance or triangle down: a second trace a context and its
/// `Proceed`. A walk that does not narrow stays as it was.
#[test]
fn the_opaque_path_traces_once_and_starts_over_where_the_title_says_no() {
    for (form, cull) in [Form::Title, Form::Direct, Form::Fixed].into_iter().flat_map(|f| [(f, false), (f, true)]) {
        let cull_before = super::HWRT_OPAQUE_CULL_FOR_TESTS.with(|c| c.replace(Some(cull)));
        let before = super::HWRT_OPAQUE_FOR_TESTS.with(|c| c.replace(Some(true)));
        let (hwrt, [traces, proceeds, commits, checks, leaves]) = lowered(form, true, false);
        super::HWRT_OPAQUE_FOR_TESTS.with(|c| c.set(before));
        super::HWRT_OPAQUE_CULL_FOR_TESTS.with(|c| c.set(cull_before));
        assert!(hwrt, "{form:?}");
        assert_eq!((checks, leaves), (0, 1), "{form:?}");
        if form == Form::Fixed {
            assert_eq!((traces, proceeds, commits), (4, 2, 0), "{form:?}");
        } else {
            assert_eq!((traces, proceeds, commits), (8, 3, 1), "{form:?}");
        }
    }
}

/// `VICTORY_HWRT_GEOMETRY=1`: a narrowing walk enters without forcing and starts over with
/// `RAY_FLAG_FORCE_NON_OPAQUE` (a second trace a context, its `Proceed`); the committed hit it
/// shows reads the query's state (no trace). A walk that does not narrow traces as before.
#[test]
fn the_hardware_takes_opaque_geometry() {
    for (form, count) in [Form::Title, Form::Direct, Form::Fixed].into_iter().flat_map(|f| [(f, false), (f, true)]) {
        let before = super::HWRT_GEOMETRY_FOR_TESTS.with(|c| c.replace(Some(true)));
        let count_before = super::HWRT_COUNT_FOR_TESTS.with(|c| c.replace(Some(count)));
        let (hwrt, [traces, proceeds, commits, ..]) = lowered(form, true, false);
        super::HWRT_COUNT_FOR_TESTS.with(|c| c.set(count_before));
        super::HWRT_GEOMETRY_FOR_TESTS.with(|c| c.set(before));
        assert!(hwrt, "{form:?}");
        if form == Form::Fixed {
            assert_eq!((traces, proceeds, commits), (4, 2, 0), "{form:?}");
        } else {
            assert_eq!((traces, proceeds, commits), (8, 3, 1), "{form:?}");
        }
    }
}

/// `VICTORY_HWRT_COUNT=1` (with the opaque path, so every counter is made): the counting code
/// validates and the walk is rewritten as without it.
#[test]
fn the_walks_count_on_the_card() {
    for form in [Form::Title, Form::Direct, Form::Fixed] {
        let count_before = super::HWRT_COUNT_FOR_TESTS.with(|c| c.replace(Some(true)));
        let before = super::HWRT_OPAQUE_FOR_TESTS.with(|c| c.replace(Some(true)));
        let (hwrt, [traces, proceeds, ..]) = lowered(form, true, false);
        super::HWRT_OPAQUE_FOR_TESTS.with(|c| c.set(before));
        super::HWRT_COUNT_FOR_TESTS.with(|c| c.set(count_before));
        assert!(hwrt, "{form:?}");
        let expect = if form == Form::Fixed { (4, 2) } else { (8, 3) };
        assert_eq!((traces, proceeds), expect, "{form:?}");
    }
}

/// `VICTORY_HWRT_CONTEXTS=8`: eight TLAS bindings and the table after them; a trace a context,
/// validated.
#[test]
fn eight_contexts_trace_a_branch_each() {
    for form in [Form::Title, Form::Fixed] {
        let before = super::HWRT_CONTEXTS_FOR_TESTS.with(|c| c.replace(Some(8)));
        let (hwrt, [traces, proceeds, ..]) = lowered(form, true, false);
        super::HWRT_CONTEXTS_FOR_TESTS.with(|c| c.set(before));
        assert!(hwrt, "{form:?}");
        assert_eq!((traces, proceeds), (8, 2), "{form:?}");
    }
}

#[test]
fn without_the_switch_or_the_shape_the_walk_is_emulated() {
    for form in [Form::Title, Form::Direct, Form::Fixed, Form::Twice, Form::Unshifted] {
        assert_eq!(lowered(form, false, true), (false, [0; 5]), "{form:?}");
    }
    for form in [Form::Twice, Form::Unshifted] {
        assert_eq!(lowered(form, true, true), (false, [0; 5]), "{form:?}");
    }
}

/// `VICTORY_HWRT_BOOK=<known-shaders.bin>`: every walker of the title translated with the
/// rewrite (as the game would with `VICTORY_HWRT=1`, and with `VICTORY_HWRT_SKIP=1`), as on a
/// 32-lane host, each translation validated, and the census line (offline; nothing of the
/// title's is kept).
#[test]
#[ignore]
fn the_book_s_walkers_translate_with_ray_queries() {
    let Some(path) = std::env::var_os("VICTORY_HWRT_BOOK") else { return };
    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let mut failed = Vec::new();
    // As on the test card (an RTX 5070 Ti): waves of 32 lanes at most.
    let was = super::lower::TEST_HOST_WAVE.replace(Some(32));
    let walkers = crate::hwrt::tests::walkers(std::path::Path::new(&path));
    for skip in [false, true] {
        let mut rewritten = 0;
        for (name, _native, container) in &walkers {
            super::lower::rayquery::SEEN.with(|s| s.borrow_mut().clear());
            let out = with_hwrt(true, skip, || super::translate(container));
            // (what each lowering of a wave64 program found, for a reader of the output)
            if !skip {
                let seen = super::lower::rayquery::SEEN.with(|s| s.take());
                println!("{name}: {} lowerings, the last: {:?}", seen.len(), seen.last());
            }
            match out {
                Ok(shader) => {
                    if let Some(v) = v.as_mut() {
                        let mut copy = shader.dxil.clone();
                        if let Err(e) = v.validate(&mut copy) {
                            failed.push(format!("{name} (skip {skip}): validation: {e}"));
                            continue;
                        }
                    }
                    rewritten += usize::from(shader.hwrt);
                    println!("{name} (skip {skip}): translates, rewritten {}", shader.hwrt);
                }
                Err(e) => println!("{name} (skip {skip}): does not translate: {e}"),
            }
        }
        println!("skip {skip}: {rewritten} programs rewritten");
    }
    super::lower::TEST_HOST_WAVE.set(was);
    assert!(failed.is_empty(), "{failed:#?}");
}

/// `VICTORY_HWRT_BOOK=<known-shaders.bin>` (and `VICTORY_HWRT_WHY=<hash prefixes,>`): each 64-bit
/// walk of the named walkers with whether it narrows and what makes a texture read steer it (the
/// opaque path's eligibility), offline.
#[test]
#[ignore]
fn the_book_s_walks_say_why_they_are_not_opaque() {
    let Some(path) = std::env::var_os("VICTORY_HWRT_BOOK") else { return };
    let names: Vec<String> = std::env::var("VICTORY_HWRT_WHY").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect();
    for (name, native, _) in crate::hwrt::tests::walkers(std::path::Path::new(&path)) {
        if !names.is_empty() && !names.iter().any(|n| name.starts_with(n.as_str())) {
            continue;
        }
        let Ok(p) = crate::spill::build(&native) else { continue };
        let loops = crate::hwrt::loops(&p);
        let found = crate::hwrt::find(&p);
        // Where each value is made: block and instruction name.
        let mut made = std::collections::HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                made.insert(phi.value, (b, "phi".to_string()));
            }
            for inst in &block.insts {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, inst.name().to_string()));
                }
            }
        }
        for (site, f) in &found {
            if let crate::hwrt::Found::Walk(w) = f {
                let header = &p.blocks[w.header];
                let inside = loops.iter().filter(|l| l.header != w.header && l.inside[w.header]).map(|l| l.header).collect::<Vec<_>>();
                let walks_around: Vec<usize> = found
                    .iter()
                    .filter_map(|(_, g)| match g {
                        crate::hwrt::Found::Walk(o) if o.header != w.header && inside.contains(&o.header) => Some(o.header),
                        _ => None,
                    })
                    .collect();
                let entries: Vec<String> = header.phis[w.base]
                    .args
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != w.back)
                    .map(|(_, v)| made.get(v).map_or("?".to_string(), |(b, n)| format!("B{b} {n}")))
                    .collect();
                println!(
                    "{name} {site:?}: header B{}, inside loops {:?} (walk loops among them {:?}), base on entry from {:?}, narrows {}, steer {:?}",
                    w.header, inside, walks_around, entries, w.narrows, w.steer
                );
                if std::env::var_os("VICTORY_HWRT_WHY_MASK").is_some() && let Some(l) = loops.iter().find(|l| l.header == w.header) {
                    for t in crate::hwrt::mask_tests(&p, l) {
                        println!("    mask: {t}");
                    }
                }
            }
        }
    }
}

/// `VICTORY_HWRT_ONE_QUERY=1`: the walks share one query where none lies inside another's
/// loop; a lone walk lowers, validates and drives its query as without it.
#[test]
fn walks_share_one_query() {
    for form in [Form::Title, Form::Direct, Form::Fixed] {
        let plain = lowered(form, true, false);
        let before = super::HWRT_ONE_QUERY_FOR_TESTS.with(|c| c.replace(Some(true)));
        let one = lowered(form, true, false);
        super::HWRT_ONE_QUERY_FOR_TESTS.with(|c| c.set(before));
        assert_eq!(one, plain, "{form:?}");
    }
}
