//! (ours, 28/11) Memory trend, for every player: once a minute a run.log line with the process's RAM, the card's
//! memory and the minute's fps, then every 10 minutes (and when the window closes) the growth over the last 10
//! minutes and a verdict: "steady", or "growing (possible leak)" past [`LEAK_MB_PER_MIN`]. Minutes with pipelines
//! being made (loading) are left out of the growth. The bench reads the same samples for its run
//! ([`since`]). The figures are the bench's own (`klbf_bench::ram_bytes`, `vram_now`, `shared_now`).
//!
//! (Prometheus) The klbf-lab v26.11.15 file (GPL-3.0-or-later). Here it runs with the bench only: the bench's
//! thread calls [`second`] while a run is measured (`KLBF_BENCH=bm-v1`), not the host's frame line.

use std::sync::Mutex;
use std::time::Instant;

/// MB a minute over the window past which RAM or VRAM is said to grow.
pub(crate) const LEAK_MB_PER_MIN: f64 = 50.0;
/// The window the growth is taken over, minutes.
const WINDOW_MIN: f64 = 10.0;
/// Samples kept (a minute each): 24 h.
const KEPT: usize = 1440;
const MB: f64 = 1024.0 * 1024.0;

#[derive(Clone, Copy)]
struct Sample {
    at: Instant,
    /// Minutes since the first second counted.
    min: f64,
    ram: f64,
    vram: f64,
    loading: bool,
}

struct Trend {
    born: Option<Instant>,
    minute: Option<Instant>,
    fps_sum: f64,
    secs: u32,
    loading: bool,
    samples: Vec<Sample>,
}

static TREND: Mutex<Trend> = Mutex::new(Trend { born: None, minute: None, fps_sum: 0.0, secs: 0, loading: false, samples: Vec::new() });

/// Called once a second with the last second's fps (`host.rs`, the frame line).
pub(crate) fn second(fps: f64) {
    let now = Instant::now();
    let mut t = TREND.lock().unwrap_or_else(|e| e.into_inner());
    let born = *t.born.get_or_insert(now);
    let start = *t.minute.get_or_insert(now);
    t.fps_sum += fps;
    t.secs += 1;
    t.loading |= crate::pipeline::making() > 0;
    if now.duration_since(start).as_secs() < 60 {
        return;
    }
    let (fps, loading) = (t.fps_sum / f64::from(t.secs), t.loading);
    (t.minute, t.fps_sum, t.secs, t.loading) = (Some(now), 0.0, 0, false);
    drop(t);
    let [ram, vram, shared] = crate::klbf_bench::memory_now().map(|b| b as f64 / MB);
    let min = now.duration_since(born).as_secs_f64() / 60.0;
    let mut t = TREND.lock().unwrap_or_else(|e| e.into_inner());
    if t.samples.len() >= KEPT {
        t.samples.remove(0);
    }
    t.samples.push(Sample { at: now, min, ram, vram, loading });
    let tenth = (min.round() as u64).is_multiple_of(10);
    drop(t);
    tracing::info!(
        "KLBF memory trend | t={min:.0}min | RAM process {ram:.0} MB | VRAM {vram:.0} MB | shared {shared:.0} MB | fps {fps:.1}{}",
        if loading { " | loading" } else { "" }
    );
    if tenth {
        report();
    }
}

/// The growth line over the last 10 minutes (every 10 minutes, and when the window closes).
pub(crate) fn report() {
    let g = {
        let t = TREND.lock().unwrap_or_else(|e| e.into_inner());
        let from = t.samples.last().map_or(0.0, |s| s.min - WINDOW_MIN);
        growth(t.samples.iter().filter(|s| s.min >= from - 1e-6))
    };
    let mbm = |v: Option<f64>| v.map_or("not known".into(), |v| format!("{v:+.1} MB/min"));
    tracing::info!(
        "KLBF memory trend | last {:.0} min | RAM {} | VRAM {} | {}",
        g.span,
        mbm(g.ram),
        mbm(g.vram),
        verdict(&g, WINDOW_MIN - 1.0)
    );
}

/// RAM and VRAM growth (MB/min) over the samples taken since `start` (the bench's run).
pub(crate) fn since(start: Instant) -> Growth {
    growth(TREND.lock().unwrap_or_else(|e| e.into_inner()).samples.iter().filter(|s| s.at >= start))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Growth {
    pub ram: Option<f64>,
    pub vram: Option<f64>,
    /// Minutes between the first and last sample counted.
    pub span: f64,
}

impl Growth {
    /// The faster of the two, MB/min (0: neither known).
    pub(crate) fn most(&self) -> f64 {
        self.ram.unwrap_or(0.0).max(self.vram.unwrap_or(0.0))
    }
}

fn growth<'a>(samples: impl Iterator<Item = &'a Sample>) -> Growth {
    let kept: Vec<&Sample> = samples.filter(|s| !s.loading).collect();
    let span = match (kept.first(), kept.last()) {
        (Some(a), Some(b)) => b.min - a.min,
        _ => 0.0,
    };
    let fit = |f: fn(&Sample) -> f64| slope(&kept.iter().map(|s| (s.min, f(s))).collect::<Vec<_>>());
    Growth { ram: fit(|s| s.ram), vram: fit(|s| s.vram), span }
}

/// Least-squares slope of (minute, MB) points, MB/min; `None` under 2 points or with no time between them.
pub(crate) fn slope(points: &[(f64, f64)]) -> Option<f64> {
    let n = points.len() as f64;
    let (mx, my) = (points.iter().map(|p| p.0).sum::<f64>() / n, points.iter().map(|p| p.1).sum::<f64>() / n);
    let var: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
    (points.len() >= 2 && var > 1e-9).then(|| points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / var)
}

/// "steady", "growing (possible leak)" when RAM or VRAM grows past [`LEAK_MB_PER_MIN`] over at least
/// `need_min` minutes, "not enough data" before.
pub(crate) fn verdict(g: &Growth, need_min: f64) -> &'static str {
    match (g.ram, g.vram) {
        _ if g.span < need_min => "not enough data",
        (None, None) => "not enough data",
        _ if g.most() > LEAK_MB_PER_MIN => "growing (possible leak)",
        _ => "steady",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_of_a_line_and_of_noise() {
        let line: Vec<_> = (0..11).map(|m| (f64::from(m), 1000.0 + 60.0 * f64::from(m))).collect();
        assert!((slope(&line).unwrap() - 60.0).abs() < 1e-9);
        let flat: Vec<_> = (0..11).map(|m| (f64::from(m), if m % 2 == 0 { 990.0 } else { 1010.0 })).collect();
        assert!(slope(&flat).unwrap().abs() < 5.0);
        assert_eq!(slope(&[(1.0, 5.0)]), None);
        assert_eq!(slope(&[(1.0, 5.0), (1.0, 9.0)]), None);
        assert_eq!(slope(&[]), None);
    }

    fn samples(ram_per_min: f64, loading_at: Option<usize>) -> Vec<Sample> {
        let at = Instant::now();
        (0..11)
            .map(|m| Sample { at, min: m as f64, ram: 4000.0 + ram_per_min * m as f64, vram: 8000.0, loading: Some(m) == loading_at })
            .collect()
    }

    #[test]
    fn verdicts() {
        let g = growth(samples(80.0, None).iter());
        assert!((g.ram.unwrap() - 80.0).abs() < 1e-9 && g.vram.unwrap().abs() < 1e-9 && g.span == 10.0);
        assert_eq!(verdict(&g, 9.0), "growing (possible leak)");
        assert_eq!(verdict(&growth(samples(10.0, None).iter()), 9.0), "steady");
        assert_eq!(verdict(&growth(samples(-80.0, None).iter()), 9.0), "steady");
        // Too short a window: no verdict yet.
        assert_eq!(verdict(&growth(samples(80.0, None)[..4].iter()), 9.0), "not enough data");
        // A loading minute is left out of the fit.
        let mut s = samples(0.0, Some(5));
        s[5].ram += 3000.0;
        assert_eq!(verdict(&growth(s.iter()), 9.0), "steady");
    }
}
