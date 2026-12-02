//! (Prometheus) What the KLBF bench (`klbf_bench.rs`, klbf-lab v26.11.15) reads of this tree beyond
//! klbf-lab's hooks: the drop counters (EXP-0040), the ray tracing in effect, what upscales the
//! picture and the frame generation. Sampled once a second during the measured run ([`sample`]),
//! summed up at its end ([`ours`]) for the card, the JSON and the text.
//!
//! [`drop_counts`] and [`hwrt_mirror`] are the two answers a tree with or without the drop
//! counters (`dropstats`) and the HWRT mirror (`hwrt`) gives differently; everything else reads what
//! every Prometheus tree has (switches, `pipeline`, `streamline`).

use std::sync::Mutex;

// ---------------------------------------------------------------------------------------------
// The two tree-dependent answers

/// Draws asked, host pipelines made, title pipelines skipped (left out) and denied, since the start
/// (EXP-0040's `dropstats::card()`); `None`: this tree does not count them (the card says "not
/// measured"). This tree has them.
pub(crate) fn drop_counts() -> Option<[u64; 4]> {
    Some(crate::dropstats::card())
}

/// What the HWRT mirror (`VICTORY_HWRT=1`, RT-1b) holds now (`hwrt::host::held`, read without
/// touching the mirror otherwise); `None`: this tree has no HWRT mirror, or `VICTORY_HWRT` is off.
/// This tree has the mirror (nothing held before its first use).
pub(crate) fn hwrt_mirror() -> Option<Held> {
    if !crate::hwrt::on() {
        return None;
    }
    let [blas, tlas, bytes, contexts, valid] = crate::hwrt::host::held().unwrap_or_default();
    Some(Held { blas, tlas, bytes, contexts, valid })
}

/// What the HWRT mirror holds: host BLASes and TLASes, their bytes, the contexts the walkers may
/// bind and how many of them are valid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) blas: u64,
    pub(crate) tlas: u64,
    pub(crate) bytes: u64,
    pub(crate) contexts: u64,
    pub(crate) valid: u64,
}

impl Held {
    /// "812 BLAS · 3 TLAS · 1.2 GB · contexts 2 valid of 4".
    pub(crate) fn line(&self) -> String {
        format!(
            "{} BLAS \u{b7} {} TLAS \u{b7} {:.1} GB \u{b7} contexts {} valid of {}",
            self.blas,
            self.tlas,
            self.bytes as f64 / (1u64 << 30) as f64,
            self.valid,
            self.contexts
        )
    }

    /// The larger of each figure.
    fn max(self, o: Held) -> Held {
        Held {
            blas: self.blas.max(o.blas),
            tlas: self.tlas.max(o.tlas),
            bytes: self.bytes.max(o.bytes),
            contexts: self.contexts.max(o.contexts),
            valid: self.valid.max(o.valid),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// What the run had

/// The ray tracing in effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rays {
    /// The title's structure builder off (no `VICTORY_BVH_BUILDER=1`) and rays not told to miss: its
    /// walkers read what lies in the structures' memory.
    #[default]
    NoBuilder,
    /// The builder off and `VICTORY_BVH_MISS=1` (or `VICTORY_BVH_NO_HIT=1`): every node test misses.
    Miss,
    /// `VICTORY_BVH_BUILDER=1`: the title's builder makes its structures and its walkers run translated.
    Emulated,
    /// `VICTORY_HWRT=1` with the builder, and the mirror held a valid context: host structures, the
    /// walkers' translations use them.
    Hardware,
}

impl Rays {
    /// Whether rays find anything (hardware or emulated).
    pub(crate) fn on(self) -> bool {
        matches!(self, Rays::Emulated | Rays::Hardware)
    }

    /// "hardware", "emulated (builder)", "off (rays miss)", "off (builder off)".
    pub(crate) fn mode(self) -> &'static str {
        match self {
            Rays::Hardware => "hardware",
            Rays::Emulated => "emulated (builder)",
            Rays::Miss => "off (rays miss)",
            Rays::NoBuilder => "off (builder off)",
        }
    }

    /// For the share line (short: it is at most 300 characters): "RT HW", "RT emu", "RT off".
    pub(crate) fn short(self) -> &'static str {
        match self {
            Rays::Hardware => "RT HW",
            Rays::Emulated => "RT emu",
            Rays::Miss | Rays::NoBuilder => "RT off",
        }
    }
}

/// The ray tracing from the switches and the run: `contexts` samples saw a valid HWRT context.
pub(crate) fn rays(builder: bool, miss: bool, hwrt: bool, contexts: u32) -> Rays {
    match () {
        _ if builder && hwrt && contexts > 0 => Rays::Hardware,
        _ if builder => Rays::Emulated,
        // `VICTORY_BVH_MISS` and `VICTORY_BVH_NO_HIT` act only with the builder off.
        _ if miss => Rays::Miss,
        _ => Rays::NoBuilder,
    }
}

/// What upscales the picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Up {
    /// The title's own upscaler, or none (native).
    #[default]
    None,
    /// AMD FSR: the title's own FidelityFX upscaling.
    Fsr,
    /// NVIDIA DLSS takes the title's FidelityFX upscales.
    Dlss,
}

impl Up {
    /// The JSON's and the card's "upscaler": "DLSS", "FSR", "none".
    pub(crate) fn name(self) -> &'static str {
        match self {
            Up::None => "none",
            Up::Fsr => "FSR",
            Up::Dlss => "DLSS",
        }
    }
}

/// DLSS when it is planned (`VICTORY_DLSS=1` and Streamline loaded: `streamline::upscaling`) and
/// upscaled during the run (`dlss_seen`); FSR when the title's FidelityFX upscaling runs instead: its
/// FidelityFX path is in (`fidelityfx`: `VICTORY_FSR_PATH=1`, or DLSS or frame generation planned,
/// which put it in) without DLSS upscaling, or a PC FSR DLL is given (`VICTORY_FSR_DLL`, klbf-lab's);
/// none otherwise.
pub(crate) fn upscaler(dlss_planned: bool, dlss_seen: bool, fidelityfx: bool, fsr_dll: bool) -> Up {
    match () {
        _ if dlss_planned && dlss_seen => Up::Dlss,
        _ if fidelityfx || fsr_dll || dlss_planned => Up::Fsr,
        _ => Up::None,
    }
}

/// "DLSS-G" or "FSR 3" for this tree's frame generation (`streamline::framegen_kind`'s "DLSS", "FSR 3").
fn fg_brand(kind: &str) -> &'static str {
    match kind {
        "DLSS" => "DLSS-G",
        "FSR 3" => "FSR 3",
        _ => "FG",
    }
}

/// The samples of the run so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Seen {
    pub(crate) samples: u32,
    /// Samples where [`hwrt_mirror`] answered (the tree has the mirror and `VICTORY_HWRT` is on).
    pub(crate) mirror: u32,
    /// Samples with a valid HWRT context.
    pub(crate) contexts: u32,
    /// What the mirror held at the last answer, and the most of each figure over the run.
    pub(crate) held: Held,
    pub(crate) peak: Held,
    /// Samples where DLSS had upscaled within the last 2 s, and its last scene and output sizes.
    pub(crate) dlss: u32,
    pub(crate) render: [u32; 2],
    pub(crate) upscaled: [u32; 2],
    /// Samples with frame generation showing frames of its own, whose, and the most frames shown per
    /// rendered one.
    pub(crate) fg: u32,
    pub(crate) fg_brand: &'static str,
    pub(crate) fg_x: u32,
}

impl Seen {
    /// One sample: what the HWRT mirror holds, DLSS's last upscale (scene, output), frame generation's
    /// kind and frames shown per rendered one.
    fn add(
        &mut self,
        mirror: Option<Held>,
        dlss: Option<([u32; 2], [u32; 2])>,
        fg: Option<(&str, u32)>,
    ) {
        self.samples += 1;
        if let Some(h) = mirror {
            self.mirror += 1;
            self.contexts += u32::from(h.valid > 0);
            (self.held, self.peak) = (h, self.peak.max(h));
        }
        if let Some((render, upscaled)) = dlss {
            (self.dlss, self.render, self.upscaled) = (self.dlss + 1, render, upscaled);
        }
        if let Some((kind, x)) = fg.filter(|f| f.1 >= 2) {
            (self.fg, self.fg_brand, self.fg_x) = (self.fg + 1, fg_brand(kind), self.fg_x.max(x));
        }
    }
}

static SEEN: Mutex<Seen> = Mutex::new(Seen {
    samples: 0,
    mirror: 0,
    contexts: 0,
    held: Held {
        blas: 0,
        tlas: 0,
        bytes: 0,
        contexts: 0,
        valid: 0,
    },
    peak: Held {
        blas: 0,
        tlas: 0,
        bytes: 0,
        contexts: 0,
        valid: 0,
    },
    dlss: 0,
    render: [0; 2],
    upscaled: [0; 2],
    fg: 0,
    fg_brand: "",
    fg_x: 0,
});

fn seen() -> std::sync::MutexGuard<'static, Seen> {
    SEEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// One sample of the run, once a second while it is measured (the bench's thread).
pub(crate) fn sample() {
    let context = hwrt_mirror();
    let dlss =
        crate::streamline::upscaled_lately().map(|(_, render, upscaled, _)| (render, upscaled));
    let fg =
        crate::streamline::framegen_kind().map(|kind| (kind, crate::streamline::shown_per_frame()));
    seen().add(context, dlss, fg);
}

/// The switches that say what the run had, read at its end.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Switches {
    /// `VICTORY_BVH_BUILDER=1`.
    pub(crate) builder: bool,
    /// `VICTORY_BVH_MISS=1` or `VICTORY_BVH_NO_HIT=1`.
    pub(crate) miss: bool,
    /// `VICTORY_HWRT` on.
    pub(crate) hwrt: bool,
    /// DLSS planned (`VICTORY_DLSS=1`, Streamline loaded).
    pub(crate) dlss: bool,
    /// The title's FidelityFX path is in ([`upscaler`]).
    pub(crate) fidelityfx: bool,
    /// `VICTORY_FSR_DLL` given.
    pub(crate) fsr_dll: bool,
    /// The `VICTORY_DLSS_MODE` scale (of the FidelityFX path's scene).
    pub(crate) scale: f32,
    /// `VICTORY_NATIVE_1440P=1` (the run's own, set again by `victory run` for 1080p too) and `VICTORY_RENDER_1080P=1`.
    pub(crate) native_1440p: bool,
    pub(crate) render_1080p: bool,
}

impl Switches {
    fn read() -> Switches {
        let one = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "1");
        Switches {
            builder: crate::pipeline::builder_allowed(),
            miss: one("VICTORY_BVH_MISS") || one("VICTORY_BVH_NO_HIT"),
            hwrt: crate::switch::on("VICTORY_HWRT"),
            dlss: crate::streamline::upscaling(),
            fidelityfx: crate::streamline::serving() || one("VICTORY_FSR_PATH"),
            fsr_dll: std::env::var_os("VICTORY_FSR_DLL").is_some_and(|v| !v.is_empty()),
            scale: crate::streamline::Asked::from_env().map_or(2.0 / 3.0, |a| a.mode.scale()),
            native_1440p: one("VICTORY_NATIVE_1440P"),
            render_1080p: one("VICTORY_RENDER_1080P"),
        }
    }
}

/// What the run had, for the card, the JSON and the text.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Ours {
    pub(crate) rays: Rays,
    /// `VICTORY_HWRT` asked.
    pub(crate) hwrt: bool,
    /// The tree has the HWRT mirror (it answered while `VICTORY_HWRT` was on).
    pub(crate) mirror: bool,
    /// Share of the run's samples with a valid HWRT context, percent; `None` without HWRT or its mirror.
    pub(crate) context_pct: Option<f64>,
    /// What the mirror held at the end of the run, and the most over it; `None` without HWRT or its mirror.
    pub(crate) held: Option<Held>,
    pub(crate) peak: Option<Held>,
    pub(crate) up: Up,
    /// DLSS planned, whether it upscaled or not.
    pub(crate) dlss_asked: bool,
    /// DLSS's last scene and output sizes (0: none seen).
    pub(crate) render: [u32; 2],
    pub(crate) upscaled: [u32; 2],
    pub(crate) scale: f32,
    pub(crate) native_1440p: bool,
    pub(crate) render_1080p: bool,
    /// "DLSS-G" or "FSR 3"; empty: frame generation off for the whole run.
    pub(crate) fg_brand: &'static str,
    /// The most frames shown per rendered one.
    pub(crate) fg_x: u32,
    /// Share of the run's samples with frame generation on, percent.
    pub(crate) fg_pct: f64,
}

/// The run's samples and switches summed up.
pub(crate) fn ours_of(s: &Seen, w: &Switches) -> Ours {
    let pct = |n: u32| {
        if s.samples > 0 {
            100.0 * f64::from(n) / f64::from(s.samples)
        } else {
            0.0
        }
    };
    Ours {
        rays: rays(w.builder, w.miss, w.hwrt, s.contexts),
        hwrt: w.hwrt,
        mirror: w.hwrt && s.mirror > 0,
        context_pct: (w.hwrt && s.mirror > 0).then(|| pct(s.contexts)),
        held: (w.hwrt && s.mirror > 0).then_some(s.held),
        peak: (w.hwrt && s.mirror > 0).then_some(s.peak),
        up: upscaler(w.dlss, s.dlss > 0, w.fidelityfx, w.fsr_dll),
        dlss_asked: w.dlss,
        render: s.render,
        upscaled: s.upscaled,
        scale: w.scale,
        native_1440p: w.native_1440p,
        render_1080p: w.render_1080p,
        fg_brand: if s.fg > 0 { s.fg_brand } else { "" },
        fg_x: if s.fg > 0 { s.fg_x } else { 0 },
        fg_pct: pct(s.fg),
    }
}

/// The run so far (one sample first if none was taken: a run ended within its first second).
pub(crate) fn ours() -> Ours {
    if seen().samples == 0 {
        sample();
    }
    let s = seen().clone();
    ours_of(&s, &Switches::read())
}

impl Ours {
    /// The card's lines, the text's and the settings line's: "DLSS on · FSR off · frame generation DLSS-G x2",
    /// "ray tracing: hardware", and with the HWRT mirror what it held at the end ([`Held::line`]).
    pub(crate) fn lines(&self) -> Vec<String> {
        let dlss = match (self.up, self.dlss_asked) {
            (Up::Dlss, _) => "DLSS on",
            (_, true) => "DLSS asked, not run",
            _ => "DLSS off",
        };
        let fsr = if self.up == Up::Fsr {
            "FSR on"
        } else {
            "FSR off"
        };
        let fg = if self.fg_brand.is_empty() {
            "frame generation off".into()
        } else {
            format!("frame generation {} x{}", self.fg_brand, self.fg_x.max(2))
        };
        let rays = match (self.rays, self.context_pct) {
            (Rays::Hardware, Some(p)) if p < 99.5 => {
                format!("ray tracing: hardware (valid context {p:.0} % of the run)")
            }
            (Rays::Hardware, _) => "ray tracing: hardware".into(),
            (r, _) if self.hwrt && self.mirror => {
                format!("ray tracing: {} \u{b7} HWRT: no valid context", r.mode())
            }
            (r, _) if self.hwrt => {
                format!("ray tracing: {} \u{b7} HWRT not in this build", r.mode())
            }
            (r, _) => format!("ray tracing: {}", r.mode()),
        };
        let mut v = vec![format!("{dlss} \u{b7} {fsr} \u{b7} {fg}"), rays];
        if let Some(h) = self.held {
            v.push(format!("HWRT mirror: {}", h.line()));
        }
        v
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What a mirror with walkers bound holds.
    pub(crate) fn sample_held() -> Held {
        Held {
            blas: 812,
            tlas: 3,
            bytes: 1229 << 20,
            contexts: 4,
            valid: 2,
        }
    }

    /// A run with HWRT on all through, DLSS Quality at 1440p and DLSS frame generation x2.
    pub(crate) fn sample_ours() -> Ours {
        let mut s = Seen::default();
        for _ in 0..300 {
            s.add(
                Some(sample_held()),
                Some(([1706, 960], [2560, 1440])),
                Some(("DLSS", 2)),
            );
        }
        let w = Switches {
            builder: true,
            hwrt: true,
            dlss: true,
            fidelityfx: true,
            scale: 2.0 / 3.0,
            native_1440p: true,
            ..Switches::default()
        };
        ours_of(&s, &w)
    }

    #[test]
    fn ray_tracing_modes() {
        // (builder, miss, hwrt, samples with a valid context)
        assert_eq!(rays(true, false, true, 12), Rays::Hardware);
        assert_eq!(
            rays(true, false, true, 0),
            Rays::Emulated,
            "HWRT asked, no valid context: the builder's"
        );
        assert_eq!(rays(true, false, false, 0), Rays::Emulated);
        assert_eq!(
            rays(true, true, false, 0),
            Rays::Emulated,
            "BVH_MISS does not act with the builder"
        );
        assert_eq!(rays(false, true, false, 0), Rays::Miss);
        assert_eq!(
            rays(false, true, true, 9),
            Rays::Miss,
            "no hardware without the builder"
        );
        assert_eq!(rays(false, false, false, 0), Rays::NoBuilder);
        assert!(
            Rays::Hardware.on() && Rays::Emulated.on() && !Rays::Miss.on() && !Rays::NoBuilder.on()
        );
        assert_eq!(
            [Rays::Hardware, Rays::Emulated, Rays::Miss, Rays::NoBuilder].map(Rays::mode),
            [
                "hardware",
                "emulated (builder)",
                "off (rays miss)",
                "off (builder off)"
            ]
        );
    }

    #[test]
    fn upscalers() {
        // (DLSS planned, DLSS seen, FidelityFX path, PC FSR DLL)
        assert_eq!(upscaler(true, true, true, false), Up::Dlss);
        assert_eq!(
            upscaler(true, false, true, false),
            Up::Fsr,
            "DLSS planned but never upscaled: the title's FidelityFX did"
        );
        assert_eq!(
            upscaler(false, false, true, false),
            Up::Fsr,
            "VICTORY_FSR_PATH, or frame generation alone"
        );
        assert_eq!(upscaler(false, false, false, true), Up::Fsr);
        assert_eq!(upscaler(false, false, false, false), Up::None);
        assert_eq!(
            [Up::Dlss, Up::Fsr, Up::None].map(Up::name),
            ["DLSS", "FSR", "none"]
        );
    }

    #[test]
    fn samples_summed_up() {
        let o = sample_ours();
        assert_eq!(
            (o.rays, o.context_pct, o.up, o.fg_brand, o.fg_x, o.fg_pct),
            (Rays::Hardware, Some(100.0), Up::Dlss, "DLSS-G", 2, 100.0)
        );
        assert_eq!((o.render, o.upscaled), ([1706, 960], [2560, 1440]));
        assert_eq!((o.held, o.peak), (Some(sample_held()), Some(sample_held())));
        assert_eq!(
            o.lines(),
            [
                "DLSS on \u{b7} FSR off \u{b7} frame generation DLSS-G x2".to_string(),
                "ray tracing: hardware".into(),
                "HWRT mirror: 812 BLAS \u{b7} 3 TLAS \u{b7} 1.2 GB \u{b7} contexts 2 valid of 4"
                    .into()
            ]
        );
        // Valid for part of the run; frame generation off at times (shown 1 per rendered: off).
        let mut s = Seen::default();
        for i in 0..100u64 {
            let held = Held {
                blas: 100 - i,
                contexts: 1,
                valid: u64::from(i < 60),
                ..Held::default()
            };
            s.add(
                Some(held),
                None,
                Some(("FSR 3", if i < 25 { 2 } else { 1 })),
            );
        }
        let w = Switches {
            builder: true,
            hwrt: true,
            fidelityfx: true,
            ..Switches::default()
        };
        let o = ours_of(&s, &w);
        assert_eq!(
            (o.rays, o.context_pct, o.up, o.fg_brand, o.fg_pct),
            (Rays::Hardware, Some(60.0), Up::Fsr, "FSR 3", 25.0)
        );
        assert_eq!(
            o.lines(),
            [
                "DLSS off \u{b7} FSR on \u{b7} frame generation FSR 3 x2".to_string(),
                "ray tracing: hardware (valid context 60 % of the run)".into(),
                "HWRT mirror: 1 BLAS \u{b7} 0 TLAS \u{b7} 0.0 GB \u{b7} contexts 0 valid of 1"
                    .into()
            ]
        );
        // The end's figures on the card; the most over the run beside them.
        assert_eq!(o.peak.map(|p| (p.blas, p.valid)), Some((100, 1)));
        // HWRT asked in a tree without the mirror (no answer): the builder's, said so.
        let mut s = Seen::default();
        s.add(None, None, None);
        let o = ours_of(
            &s,
            &Switches {
                builder: true,
                hwrt: true,
                ..Switches::default()
            },
        );
        assert_eq!(
            (o.rays, o.mirror, o.context_pct),
            (Rays::Emulated, false, None)
        );
        assert_eq!(
            o.lines()[1],
            "ray tracing: emulated (builder) \u{b7} HWRT not in this build"
        );
        let o = ours_of(
            &Seen {
                samples: 1,
                mirror: 1,
                ..Seen::default()
            },
            &Switches {
                builder: true,
                hwrt: true,
                ..Switches::default()
            },
        );
        assert_eq!(
            o.lines()[1],
            "ray tracing: emulated (builder) \u{b7} HWRT: no valid context"
        );
        // Rays told to miss, nothing scaled, no frame generation; DLSS planned but not run.
        let o = ours_of(
            &Seen {
                samples: 5,
                ..Seen::default()
            },
            &Switches {
                miss: true,
                dlss: true,
                ..Switches::default()
            },
        );
        assert_eq!(
            o.lines(),
            [
                "DLSS asked, not run \u{b7} FSR on \u{b7} frame generation off".to_string(),
                "ray tracing: off (rays miss)".into()
            ]
        );
        assert_eq!((o.fg_brand, o.fg_x, o.fg_pct), ("", 0, 0.0));
        // No samples at all: shares of 0.
        assert_eq!(ours_of(&Seen::default(), &Switches::default()).fg_pct, 0.0);
    }
}
