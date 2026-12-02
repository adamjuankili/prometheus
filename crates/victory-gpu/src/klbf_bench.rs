//! (ours) KLBF Lab Bench BM-v1. On with `KLBF_BENCH=bm-v1` only; nothing
//! changes otherwise.
//!
//! The player loads the fixed save and touches nothing: the measurement starts at the first world
//! frame (`crate::bench::world_frame() == 1`) and lasts 5:00. During it only frame times are kept
//! (one push per present). From world frame 1 + 5 s the game gets a neutral controller and no
//! keyboard ([`input_locked`]); presses are only counted. F10 or closing the window stops early
//! (PARTIAL). At the end the results go to `bench-results` next to the exe (`KLBF_BENCH_DIR`
//! overrides): JSON, text, and a PNG of the certificate. The certificate (the postcard template
//! `klbf_card.png`, made by `tools/klbf-card-template.py`, with the figures written over it)
//! then covers the whole client area, opaque, until a key or button is pressed or 60 s pass, and
//! the run ends. During the run the time (no figures) shows in the game window's title and in a
//! small label at the window's top-left corner.
//!
//! Hooks into the rest of the layer, and how to add the module to another VIctory-derived tree:
//! `docs/klbf/ADD-THE-BENCH.md`.
//!
//! The card is shown the way Neptune's overlay shows its panel: a premultiplied [`Bitmap`] in a
//! click-through, topmost layered window (`UpdateLayeredWindow`), GDI as the glyph rasteriser.
//!
//! (Prometheus) The klbf-lab v26.11.15 file (GPL-3.0-or-later), ported onto this tree with the same
//! hooks as the 9d3ddf4f8 port. Left out: the launcher's window caption outside a run and F8's
//! screenshot watermark (klbf-lab's `klbf_keys`, `framegen`, `xess`, `choice` and PC FSR DLL redirect,
//! which this tree does not have). What it reads of this tree is in "The tree" below and in
//! [`crate::klbf_tree`]: the upscaler (DLSS, FSR through the title's FidelityFX path, none), the
//! frame generation (DLSS-G, FSR 3), ray tracing (hardware, emulated by the title's builder, off),
//! the drop / skip / deny counts and the texture cap (none in this tree).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3};
use windows_sys::Win32::Foundation::{HWND, POINT, RECT, SIZE};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::SystemInformation::{GetLocalTime, GetPhysicallyInstalledSystemMemory, GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::pixels::{Bitmap, short_cpu, short_gpu};

#[cfg(test)]
const RUN: Duration = Duration::from_secs(300);
const GRACE: Duration = Duration::from_secs(5);
const CARD_FOR: Duration = Duration::from_secs(60);
const FREEZE_MS: f64 = 200.0;
const VK_F10: i32 = 0x79;
const VK_F12: i32 = 0x7B;
/// The certificate without its variable texts, 1280 x 820 RGBA for the sketch's 1000 x 640 units.
const TEMPLATE: &[u8] = include_bytes!("klbf_card.png");
/// Build-time project and commit (`build.rs`).
const PROJECT: &str = env!("KLBF_PROJECT");
const PROJECT_SOURCE: &str = env!("KLBF_PROJECT_SOURCE");
const SHA: &str = env!("KLBF_SHA");
const ID: &str = "BM-v1";

/// `KLBF_BENCH_LENGTH` (27/11): `short` 5 minutes (BM-v1, the default and the board's test), `medium` 15,
/// `long` 30, `marathon` 60. Same place, same rules; the longer ones say whether a build holds.
/// `test` 2 and `testN` N (1-30): short A/B runs of builds, never the board's test.
fn length() -> (&'static str, u64) {
    static L: LazyLock<(&'static str, u64)> = LazyLock::new(|| {
        match std::env::var("KLBF_BENCH_LENGTH").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Ok("medium") => ("Medium", 15),
            Ok("long") => ("Long", 30),
            Ok("marathon") => ("Marathon", 60),
            // (dev) 2 minutes, for A/B of builds on the developer's own PC; its card says
            // `BM-v1-Test`, so it is never taken for the board's 5-minute test.
            Ok("test") => ("Test", 2),
            Ok(t) if t.strip_prefix("test").and_then(|m| m.parse::<u64>().ok()).is_some_and(|m| (1..=30).contains(&m)) => {
                ("Test", t[4..].parse().unwrap_or(2))
            }
            _ => ("Short", 5),
        }
    });
    *L
}

/// How long the run lasts.
fn run_for() -> Duration {
    Duration::from_secs(length().1 * 60)
}

/// The test's name: `BM-v1` for the 5-minute run, `BM-v1-Marathon` and so on for the longer ones.
fn id() -> String {
    match length() {
        // (By name: `test5` lasts 5 minutes too, and is still `BM-v1-Test`.)
        ("Short", _) => ID.to_string(),
        (name, _) => format!("{ID}-{name}"),
    }
}

/// The run's target time, `5:00` .. `60:00`.
fn target() -> String {
    mmss(run_for())
}

/// Whether `KLBF_BENCH=bm-v1` is set.
pub fn active() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var("KLBF_BENCH").is_ok_and(|v| v.trim().eq_ignore_ascii_case("bm-v1")));
    *ON
}

/// When the first world frame was presented (the measurement's start).
static START: OnceLock<Instant> = OnceLock::new();

/// Whether the game gets a neutral controller and no keyboard now: from world frame 1 + 5 s on,
/// until the process ends (the card included).
pub fn input_locked() -> bool {
    active() && START.get().is_some_and(|t| t.elapsed() >= GRACE)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Waiting,
    Running,
    Done,
}

struct Run {
    phase: Phase,
    last: Option<Instant>,
    /// Frame times since the start, ms.
    ms: Vec<f64>,
    black: u64,
    /// (27/11, #124) Whether a frame that was not black has been presented in the run: black frames count only
    /// from then on, so the title's opening fade (seconds of black on slower cards) does not invalidate a run.
    lit: bool,
    /// (27/11, #124) Black frames of mid-run fades (see [`FADE_STEPS`]), not counted in `black`.
    fade: u64,
    /// The black stretch going on: when it began, its frames, and whether the frames before it faded out.
    dark: Option<(Instant, u64, bool)>,
    /// [`counters`] at the start.
    base: [u64; 4],
}

/// (27/11, #124) A black stretch after lit frames is a fade (a scene or camera cut), left
/// out of the black frames and shown on the card, when the `FADE_STEPS` probed levels before its first frame
/// each went darker and a lit frame comes back within `FADE_MAX`. A drop to black at once, a black that lasts
/// longer, or one still going at the end counts in full.
const FADE_STEPS: usize = 3;
const FADE_MAX: Duration = Duration::from_secs(20);

impl Run {
    /// One measured frame; `levels` (the brightest probed channel of the last frames, this one last) is read
    /// only when a black stretch begins.
    fn frame(&mut self, black: bool, now: Instant, levels: impl FnOnce() -> Vec<u8>) {
        if !black {
            self.lit = true;
            if let Some((began, n, faded)) = self.dark.take() {
                if faded && now.duration_since(began) <= FADE_MAX {
                    self.fade += n;
                } else {
                    self.black += n;
                }
            }
        } else if let Some(d) = &mut self.dark {
            d.1 += 1;
        } else if self.lit {
            self.dark = Some((now, 1, faded_out(&levels())));
        }
    }

    /// The black frames, a stretch still black at the end included.
    fn black_frames(&self) -> u64 {
        self.black + self.dark.map_or(0, |d| d.1)
    }
}

/// Whether the levels darkened step by step into the last one (each of the last `FADE_STEPS` + 1 below the one
/// before), as a fade does; a glitch drops at once.
fn faded_out(levels: &[u8]) -> bool {
    levels.len() > FADE_STEPS && levels[levels.len() - 1 - FADE_STEPS..].windows(2).all(|w| w[0] > w[1])
}

#[cfg(feature = "diagnostics")]
fn probed_levels() -> Vec<u8> {
    crate::capture::recent_levels()
}

/// Without the probe no frame is black.
#[cfg(not(feature = "diagnostics"))]
fn probed_levels() -> Vec<u8> {
    Vec::new()
}

static RUN_STATE: Mutex<Run> = Mutex::new(Run { phase: Phase::Waiting, last: None, ms: Vec::new(), black: 0, lit: false, fade: 0, dark: None, base: [0; 4] });
/// Presses the lock kept from the game.
static BLOCKED: AtomicU64 = AtomicU64::new(0);
static CARD: OnceLock<(Card, Instant)> = OnceLock::new();
static SYS: OnceLock<Sys> = OnceLock::new();
static ADAPTER: Mutex<Option<IDXGIAdapter3>> = Mutex::new(None);
static EXIT: OnceLock<fn()> = OnceLock::new();

fn run() -> std::sync::MutexGuard<'static, Run> {
    RUN_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------------------------
// The tree: everything the module reads from the rest of the layer, here and nowhere else (plus
// `crate::pixels`). A port to another VIctory-derived tree changes only these lines; a figure the
// tree does not have may return 0 (docs/klbf/ADD-THE-BENCH.md).

/// Shaders translated, pipelines made, draws run, draws asked for (run or dropped), so far.
/// (Prometheus) With the drop counters (EXP-0040, [`crate::klbf_tree::drop_counts`]) pipelines made and
/// draws asked come from them; without, host pipelines created ([`crate::pipeline::made`]) and no draws asked.
fn counters() -> [u64; 4] {
    let (made, asked) = match crate::klbf_tree::drop_counts() {
        Some([asked, made, _, _]) => (made, asked),
        None => (crate::pipeline::made(), 0),
    };
    [crate::shader_cache::counts().1, made, crate::draw::drawn(), asked]
}

/// "S" (Series S profile) or "X".
fn profile() -> &'static str {
    if crate::console::current() == crate::console::Console::SeriesS { "S" } else { "X" }
}

/// The texture size cap in effect, px (0: none); pipelines skipped; pipelines denied.
/// (Prometheus) No texture size cap in this tree, 0; skipped and denied from the drop counters (EXP-0040), 0
/// without them.
fn tree_settings() -> [u64; 3] {
    let [_, _, skipped, denied] = crate::klbf_tree::drop_counts().unwrap_or_default();
    [0, skipped, denied]
}

/// (27/11, #121) Whether this tree reports draws asked, pipelines skipped and denied and the texture cap.
/// (Prometheus) When it has the drop counters (EXP-0040); without them the card says "not measured".
fn tree_counts() -> bool {
    crate::klbf_tree::drop_counts().is_some()
}

/// The process's working set, bytes.
fn ram_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

/// The private part of the working set, bytes: what Task Manager's default memory column shows (the rest is
/// shared, mostly the title's memory mapped as sections).
fn ram_private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX2};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS_EX2 { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure (the EX2 layout, Windows 10 21H2 and later; zeros before).
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.PrivateWorkingSetSize as u64
}

/// Highest working set and highest card-memory use seen during the measured run (once a second), bytes.
static PEAK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (28/11) The process's working set, the card's memory in use and the card's memory in system RAM, bytes
/// (the memory trend's figures, [`crate::memtrend`]).
pub(crate) fn memory_now() -> [u64; 3] {
    [ram_bytes(), vram_now().0, shared_now()]
}

/// The card's memory in use and its budget now, bytes.
fn vram_now() -> (u64, u64) {
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let adapter = ADAPTER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // SAFETY: a plain query filling our struct.
    match adapter.map(|a| unsafe { a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }) {
        Some(Ok(())) => (info.CurrentUsage, info.Budget),
        _ => (0, 0),
    }
}

/// (27/11) A card's memory as it is sold, whole GB: a 16 GB card reports 15.9 GiB ("16"). The budget
/// DXGI gives (12.1 GB on a 16 GB card) read as the card's size to players: it is only in the JSON.
fn marketed_gb(bytes: f64) -> u64 {
    (bytes / (1024.0 * 1024.0 * 1024.0)).round() as u64
}

/// (27/11) The card's memory this process uses in system RAM (DXGI's non-local segment), bytes; 0: not known.
fn shared_now() -> u64 {
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let adapter = ADAPTER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // SAFETY: a plain query filling our struct.
    match adapter.map(|a| unsafe { a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut info) }) {
        Some(Ok(())) => info.CurrentUsage,
        _ => 0,
    }
}

// (27/11) What the frame is drawn at and shown on: the card's resolution line and the JSON's sizes.
// The window's size comes from the swap chain ([`start`]). (Prometheus) What scales the picture and the
// frame generation come from this tree ([`crate::klbf_tree`], sampled once a second during the run).

/// The swap chain's size (w << 32 | h, 0 before it is made), whether it is frame generation's, the
/// game window.
static OUTPUT: AtomicU64 = AtomicU64::new(0);
static FRAMEGEN: AtomicBool = AtomicBool::new(false);
static GAME: AtomicUsize = AtomicUsize::new(0);

fn pack([w, h]: [u32; 2]) -> u64 {
    (u64::from(w) << 32) | u64::from(h)
}

fn unpack(v: u64) -> [u32; 2] {
    [(v >> 32) as u32, v as u32]
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
enum Upscaler {
    #[default]
    Native,
    /// The title's own (Series X's temporal pass, or Series S's own upscaler).
    Title,
    /// AMD FSR. (Prometheus) The title's own FidelityFX upscaling: its FidelityFX path (`VICTORY_FSR_PATH=1`,
    /// or put in for DLSS or frame generation) without DLSS taking the upscales.
    Fsr,
    /// (Prometheus) NVIDIA DLSS takes the title's FidelityFX upscales (`VICTORY_DLSS=1`, Streamline loaded).
    Dlss,
}

#[derive(Clone, Default, Debug, PartialEq)]
struct Shown {
    /// 0 x 0: nothing presented yet.
    output: [u32; 2],
    /// 0 x 0: not known.
    render: [u32; 2],
    upscaler: Upscaler,
    /// The FSR version ("4.1.2"); empty: not known (this tree reads none: the title's FidelityFX is its own).
    fsr: String,
    fg: bool,
    /// (29/11) Frames shown per rendered one (0: not known, x2).
    fg_x: u32,
    /// (Prometheus) Whose frame generation runs: "DLSS-G" or "FSR 3" (empty: not known).
    fg_brand: &'static str,
    /// The desktop mode of the monitor the window is on; 0 x 0: not known.
    screen: [u32; 2],
}

/// AMD's preset names and per-axis ratios (OptiScaler's too).
const PRESETS: [(f32, &str); 5] = [(1.0, "Native AA"), (1.5, "Quality"), (1.7, "Balanced"), (2.0, "Performance"), (3.0, "Ultra Performance")];

/// The preset of an upscale from `render_h` to `output_h` rows, if it is one.
fn preset(render_h: u32, output_h: u32) -> Option<&'static str> {
    let r = output_h as f32 / render_h.max(1) as f32;
    PRESETS.iter().find(|(x, _)| (r - x).abs() < 0.05).map(|p| p.1)
}

/// "960p", "1440p", "4K".
fn rows(h: u32) -> String {
    if h == 2160 { "4K".into() } else { format!("{h}p") }
}

fn wxh([w, h]: [u32; 2]) -> String {
    format!("{w}x{h}")
}

impl Shown {
    /// "DLSS Quality 960p → 1440p", "DLAA 1440p", "FSR Quality 960p → 1440p", "Title upscaler 1440p → 4K",
    /// "Native 1440p"; empty before the first present.
    fn label(&self) -> String {
        if self.output[1] == 0 {
            return String::new();
        }
        let out = rows(self.output[1]);
        let from = |name: &str| match self.render[1] {
            0 => format!("{name} {out}"),
            r => format!("{name} {} \u{2192} {out}", rows(r)),
        };
        match self.upscaler {
            Upscaler::Native => format!("Native {out}"),
            Upscaler::Title => from("Title upscaler"),
            Upscaler::Fsr | Upscaler::Dlss => {
                // "FSR 4"; below 4, major.minor ("FSR 3.1"); "FSR" when the version is not known
                let mut parts = self.fsr.split('.');
                let name = match (parts.next(), parts.next()) {
                    _ if self.upscaler == Upscaler::Dlss => "DLSS".into(),
                    (Some("4") | Some("5"), _) => format!("FSR {}", &self.fsr[..1]),
                    (Some(major), Some(minor)) if !major.is_empty() => format!("FSR {major}.{minor}"),
                    (Some(major), None) if !major.is_empty() => format!("FSR {major}"),
                    _ => "FSR".into(),
                };
                match self.preset() {
                    Some("Native AA") if self.upscaler == Upscaler::Dlss => format!("DLAA {out}"),
                    Some("Native AA") => format!("{name} Native AA {out}"),
                    Some(p) => from(&format!("{name} {p}")),
                    None => from(&name),
                }
            }
        }
    }

    fn preset(&self) -> Option<&'static str> {
        (matches!(self.upscaler, Upscaler::Fsr | Upscaler::Dlss) && self.render[1] > 0).then(|| preset(self.render[1], self.output[1])).flatten()
    }

    /// "frame generation DLSS-G x2", "frame generation off" (28/11, the owner: the multiplier).
    fn fg_line(&self) -> String {
        match (self.fg, self.fg_brand) {
            (false, _) => "frame generation off".into(),
            (true, "") => format!("frame generation x{}", self.fg_x.max(2)),
            (true, brand) => format!("frame generation {brand} x{}", self.fg_x.max(2)),
        }
    }

    /// "frame generation x2 · screen 2560x1440".
    fn extras(&self) -> String {
        let fg = self.fg_line();
        if self.screen[1] == 0 { fg } else { format!("{fg} \u{b7} screen {}", wxh(self.screen)) }
    }
}

/// The desktop mode of the monitor `game` is on (asked again only when it changes monitor).
fn screen(game: usize) -> [u32; 2] {
    static LAST: Mutex<(usize, [u32; 2])> = Mutex::new((0, [0; 2]));
    if game == 0 {
        return [0; 2];
    }
    // SAFETY: a window handle (it may be gone: then no monitor) and our own structs.
    unsafe {
        let mon = MonitorFromWindow(game as HWND, MONITOR_DEFAULTTONEAREST);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if mon.is_null() || last.0 == mon as usize {
            return last.1;
        }
        let mut info = MONITORINFOEXW { monitorInfo: MONITORINFO { cbSize: size_of::<MONITORINFOEXW>() as u32, ..Default::default() }, ..Default::default() };
        let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
        let size = if GetMonitorInfoW(mon, (&raw mut info).cast()) != 0 && EnumDisplaySettingsW(info.szDevice.as_ptr(), ENUM_CURRENT_SETTINGS, &mut mode) != 0 {
            [mode.dmPelsWidth, mode.dmPelsHeight]
        } else {
            [0; 2]
        };
        *last = (mon as usize, size);
        size
    }
}

/// (Prometheus) What the frame was drawn at and shown on, from this tree's run ([`crate::klbf_tree::Ours`]) and
/// the swap chain.
fn shown_of(o: &crate::klbf_tree::Ours) -> Shown {
    let (upscaler, render, output) = scaled(o, unpack(OUTPUT.load(Ordering::Relaxed)), profile());
    Shown { output, render, upscaler, fsr: String::new(), fg: !o.fg_brand.is_empty(), fg_x: o.fg_x, fg_brand: o.fg_brand, screen: screen(GAME.load(Ordering::Relaxed)) }
}

/// (Prometheus) What scales the picture, the scene's size and the output's: DLSS at the sizes of its own upscales
/// (else the `VICTORY_DLSS_MODE` scale of the swap chain); FSR at that scale (the title's FidelityFX path's); without
/// either, native at 1440p (`VICTORY_NATIVE_1440P`), 1080p to 1440p (`VICTORY_RENDER_1080P`), or the title's own:
/// Series X's temporal pass from 2/3 of its output, Series S's from a size not known here.
fn scaled(o: &crate::klbf_tree::Ours, output: [u32; 2], profile: &str) -> (Upscaler, [u32; 2], [u32; 2]) {
    use crate::klbf_tree::Up;
    let at = |s: f32| output.map(|v| (v as f32 * s) as u32);
    match o.up {
        Up::Dlss => {
            let out = if o.upscaled[1] > 0 { o.upscaled } else { output };
            let render = if o.render[1] > 0 { o.render } else { at(o.scale) };
            (Upscaler::Dlss, render, out)
        }
        Up::Fsr => (Upscaler::Fsr, at(o.scale), output),
        Up::None if o.native_1440p && o.render_1080p => (Upscaler::Title, [1920, 1080], output),
        Up::None if o.native_1440p => (Upscaler::Native, output, output),
        Up::None if profile == "S" => (Upscaler::Title, [0; 2], output),
        Up::None => (Upscaler::Title, at(2.0 / 3.0), output),
    }
}

/// (28/11) Percent of `div` cores busy: `busy_us` of processor time over `wall_us` of wall clock (0 with no time).
fn cpu_pct(busy_us: u64, wall_us: u64, div: f64) -> f64 {
    if wall_us == 0 || div <= 0.0 { 0.0 } else { busy_us as f64 / wall_us as f64 * 100.0 / div }
}

/// Our threads' processor time so far (thread id, microseconds), one snapshot and one GetThreadTimes each.
fn thread_cpu() -> Vec<(u32, u64)> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetThreadTimes, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    let mut out = Vec::new();
    // SAFETY: a snapshot and thread handles opened and closed here; valid out pointers.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return out;
        }
        let pid = GetCurrentProcessId();
        let mut e: THREADENTRY32 = std::mem::zeroed();
        e.dwSize = size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut e) != 0;
        while ok {
            if e.th32OwnerProcessID == pid {
                let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, e.th32ThreadID);
                if !h.is_null() {
                    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                    let (mut c, mut x, mut k, mut u) = (z, z, z, z);
                    if GetThreadTimes(h, &mut c, &mut x, &mut k, &mut u) != 0 {
                        let ft = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) / 10;
                        out.push((e.th32ThreadID, ft(k) + ft(u)));
                    }
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &mut e) != 0;
        }
        CloseHandle(snap);
    }
    out
}

/// When, the process's processor time and each thread's ([`thread_cpu`]), microseconds.
type CpuSample = (Instant, u64, Vec<(u32, u64)>);

fn cpu_sample() -> CpuSample {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut x, mut k, mut u) = (z, z, z, z);
    // SAFETY: our own process and four valid out pointers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut x, &mut k, &mut u) };
    let ft = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) / 10;
    (Instant::now(), ft(k) + ft(u), thread_cpu())
}

/// The process's share of all logical cores and the busiest thread's share of one, from `prev` to `now`.
fn cpu_between(prev: &CpuSample, now: &CpuSample) -> [f64; 2] {
    static CORES: OnceLock<f64> = OnceLock::new();
    let wall = now.0.duration_since(prev.0).as_micros() as u64;
    let cores = *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1.0, |n| n.get() as f64));
    let busiest = now.2.iter().map(|(id, t)| t.saturating_sub(prev.2.iter().find(|p| p.0 == *id).map_or(0, |p| p.1))).max().unwrap_or(0);
    [cpu_pct(now.1.saturating_sub(prev.1), wall, cores), cpu_pct(busiest, wall, 1.0)]
}

/// (29/11) The CPU at the measured run's start, for the run's averages ([`cpu_between`]).
static RUN_CPU: Mutex<Option<CpuSample>> = Mutex::new(None);

/// The frames shown per second with frame generation on: `measured` (the swap chain's count, 0: not
/// known), else `fps` times `x`, the multiplier asked (DLSS x3-x6, XeSS x3-x4; 0: x2). 0 with it off, and while it makes no frames of its own yet (the swap
/// chain counts no more than 1.2 x the real ones: "30 FPS", never "30 FPS (base 30)").
fn fg_fps(fg: bool, fps: f64, measured: f64, x: u32) -> f64 {
    match (fg, measured > 0.0) {
        (false, _) => 0.0,
        (true, true) => if measured >= fps * 1.2 { measured } else { 0.0 },
        (true, false) => fps * f64::from(x.max(2)),
    }
}

/// (27/11) Live figures after the run's time in the window title, once a second: frames per second over the last
/// second, the process's RAM, the whole CPU's use and the card's busy share (input is locked, so they cannot sway
/// the run). Empty on the first call.
fn live_figures() -> String {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    static PREV: Mutex<Option<(Instant, usize, u64, u64, [u64; 2])>> = Mutex::new(None);
    static GPU: AtomicU64 = AtomicU64::new(u64::MAX);
    let ft = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    let (mut idle, mut kernel, mut user) = (FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }, FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }, FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 });
    // SAFETY: three FILETIMEs of ours.
    unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    let (idle, all) = (ft(idle), ft(kernel) + ft(user));
    let now = Instant::now();
    let frames = run().ms.len();
    let busy = [0, 1].map(|i| crate::host::CARD_BUSY_US[i].load(Ordering::Relaxed));
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let out = match *prev {
        Some((t, f, i0, a0, b0)) => {
            let secs = now.duration_since(t).as_secs_f64().max(0.001);
            let cpu = if all > a0 { 100.0 * (1.0 - idle.saturating_sub(i0) as f64 / (all - a0) as f64) } else { 0.0 };
            if busy[1] > b0[1] {
                GPU.store((100 * busy[0].saturating_sub(b0[0]) / (busy[1] - b0[1])).min(100), Ordering::Relaxed);
            }
            let gpu = GPU.load(Ordering::Relaxed);
            let (ram, private) = (ram_bytes(), ram_private_bytes());
            format!(
                " | {:.0} FPS{} | CPU usage {:.0} % | Memory usage {:.1} GB [private {:.1} GB, shared {:.1} GB] | VRAM usage {:.1} GB",
                frames.saturating_sub(f) as f64 / secs,
                if gpu == u64::MAX { String::new() } else { format!(" | GPU usage {gpu} %") },
                cpu.clamp(0.0, 100.0),
                ram as f64 / (1024.0 * 1024.0 * 1024.0),
                private as f64 / (1024.0 * 1024.0 * 1024.0),
                ram.saturating_sub(private) as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_now().0 as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        }
        None => String::new(),
    };
    let next = if busy[1] > prev.map_or(0, |p| p.4[1]) { busy } else { prev.map_or(busy, |p| p.4) };
    *prev = Some((now, frames, idle, all, next));
    out
}

/// One sample of RAM and card memory for the peaks, while the run is measured. (Prometheus) With it, once a
/// second: this tree's settings ([`crate::klbf_tree::sample`]) and the memory trend's second
/// ([`crate::memtrend::second`], the run's frames over the last second: klbf-lab feeds it from its caption).
fn sample_peaks() {
    static LAST: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    let (phase, frames) = {
        let r = run();
        (r.phase, r.ms.len())
    };
    if phase == Phase::Running {
        PEAK[0].fetch_max(ram_bytes(), Ordering::Relaxed);
        PEAK[1].fetch_max(vram_now().0, Ordering::Relaxed);
        crate::klbf_tree::sample();
        let now = Instant::now();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, before)) = *last {
            crate::memtrend::second(frames.saturating_sub(before) as f64 / now.duration_since(at).as_secs_f64().max(0.001));
        }
        *last = Some((now, frames));
    }
}

/// The card's busy share at the run's start ([busy, all] microseconds), for the card's "card busy".
static BUSY_BASE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn device_removed() -> bool {
    crate::descriptor::host::device_removed().is_some()
}

/// The fps of the slowest `pct` of the frames (ms, sorted ascending).
pub(crate) fn low_pct_fps(sorted_asc: &[f64], pct: f64) -> f64 {
    if sorted_asc.is_empty() {
        return 0.0;
    }
    let count = ((sorted_asc.len() as f64 * pct).ceil() as usize).clamp(1, sorted_asc.len());
    let tail = &sorted_asc[sorted_asc.len() - count..];
    let avg_ms = tail.iter().sum::<f64>() / count as f64;
    if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 }
}

/// Refuses a results folder inside a source checkout (an ancestor with `.victory-root`, as
/// victory-core's `ensure_outside_repo`, which this crate does not depend on).
fn outside_repo(dir: &std::path::Path) -> Result<(), String> {
    let dir = std::path::absolute(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    match dir.ancestors().find(|a| a.join(".victory-root").is_file()) {
        Some(root) => Err(format!("refusing to write benchmark output {} inside repository {}", dir.display(), root.display())),
        None => Ok(()),
    }
}

fn encode_png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        png.extend((data.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend(kind);
        png.extend(data);
        let mut crc = !0u32;
        for &b in &png[start..] {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
            }
        }
        png.extend((!crc).to_be_bytes());
    }
    let raw = crate::pixels::filter_image(rgb, w as usize * 3, 3);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    let mut packed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut packed, &raw, zlib_rs::DeflateConfig::new(6));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

// ---------------------------------------------------------------------------------------------

/// How the run ends after the card (the title's own end: suspend, save the pipeline cache, exit).
pub fn on_exit(f: fn()) {
    let _ = EXIT.set(f);
}

/// The window is being closed: the results are written (PARTIAL before 5:00); the close goes on.
pub fn window_closed() {
    if active() {
        // (Prometheus) The memory trend runs with the bench only.
        crate::memtrend::report();
        finish(Some("window closed"));
    }
}

/// Called from `queue.rs` (`present`) for every presented frame.
pub(crate) fn on_present(black: bool, world_frame: u64) {
    if !active() {
        return;
    }
    let now = Instant::now();
    let mut r = run();
    let phase = r.phase;
    match phase {
        Phase::Done => return,
        Phase::Waiting => {
            if world_frame >= 1 {
                let _ = START.set(now);
                for i in 0..2 {
                    BUSY_BASE[i].store(crate::host::CARD_BUSY_US[i].load(Ordering::Relaxed), Ordering::Relaxed);
                }
                *RUN_CPU.lock().unwrap_or_else(|e| e.into_inner()) = Some(cpu_sample());
                r.phase = Phase::Running;
                r.last = Some(now);
                r.base = counters();
                tracing::info!("KLBF Lab Bench {}: measuring {} from the first world frame", id(), target());
            }
            return;
        }
        Phase::Running => {}
    }
    if let Some(last) = r.last {
        r.ms.push(now.duration_since(last).as_secs_f64() * 1000.0);
    }
    r.last = Some(now);
    r.frame(black, now, probed_levels);
    drop(r);
    if START.get().is_some_and(|s| now.duration_since(*s) >= run_for()) {
        finish(None);
    }
}

// ---------------------------------------------------------------------------------------------
// Figures

#[derive(Clone, Copy, Default, Debug)]
struct Summary {
    frames: usize,
    avg: f64,
    median: f64,
    low1: f64,
    low5: f64,
    min: f64,
    max: f64,
    pct12: f64,
    freezes: usize,
    longest_ms: f64,
}

/// The frame rate of each run of consecutive frames lasting at least 1 s (frames / their time), in
/// order; the trailing run shorter than 1 s is left out.
fn window_fps(ms: &[f64]) -> Vec<f64> {
    let (mut out, mut sum, mut n) = (Vec::new(), 0.0, 0usize);
    for &m in ms {
        sum += m;
        n += 1;
        if sum >= 1000.0 {
            out.push(n as f64 * 1000.0 / sum);
            (sum, n) = (0.0, 0);
        }
    }
    out
}

/// `ms` in order. Min and max are the lowest and highest 1-second window ([`window_fps`]; the
/// average when the run is shorter); the lows are per frame.
fn summarize(ms: &[f64]) -> Summary {
    if ms.is_empty() {
        return Summary::default();
    }
    let windows = window_fps(ms);
    let mut sorted = ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let total: f64 = sorted.iter().sum();
    let fps = |m: f64| if m > 0.0 { 1000.0 / m } else { 0.0 };
    let median = if n.is_multiple_of(2) { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) } else { sorted[n / 2] };
    let fast: f64 = sorted.iter().filter(|&&m| m <= 1000.0 / 12.0).sum();
    Summary {
        frames: n,
        avg: fps(total / n as f64),
        median: fps(median),
        low1: low_pct_fps(&sorted, 0.01),
        low5: low_pct_fps(&sorted, 0.05),
        min: windows.iter().copied().reduce(f64::min).unwrap_or_else(|| fps(total / n as f64)),
        max: windows.iter().copied().reduce(f64::max).unwrap_or_else(|| fps(total / n as f64)),
        pct12: if total > 0.0 { fast * 100.0 / total } else { 0.0 },
        freezes: sorted.iter().filter(|&&m| m > FREEZE_MS).count(),
        longest_ms: sorted[n - 1],
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stamp {
    Certified,
    Partial,
    Invalid,
}

impl Stamp {
    fn word(self) -> &'static str {
        match self {
            Stamp::Certified => "CERTIFIED",
            Stamp::Partial => "PARTIAL",
            Stamp::Invalid => "INVALID",
        }
    }
    fn colour(self) -> [u8; 3] {
        match self {
            Stamp::Certified => RED,
            Stamp::Partial => [199, 119, 0],
            Stamp::Invalid => [90, 61, 102],
        }
    }
}

fn mmss(d: Duration) -> String {
    let s = d.as_secs();
    format!("{}:{:02}", s / 60, s % 60)
}

/// CERTIFIED: 5:00 reached and consistent (device kept, black frames at most 1 %, no stall of
/// 10 s or more, at least 300 frames). PARTIAL: stopped early. INVALID: not consistent.
/// Input cannot change the run: it is kept from the game.
fn verdict(early: bool, elapsed: Duration, s: &Summary, black: u64, removed: bool) -> (Stamp, String) {
    if removed {
        return (Stamp::Invalid, "device removed".into());
    }
    if early {
        return (Stamp::Partial, format!("PARTIAL {} / {} \u{2013} not comparable", mmss(elapsed), target()));
    }
    if s.frames < 300 {
        return (Stamp::Invalid, "too few frames".into());
    }
    if black * 100 > s.frames as u64 {
        return (Stamp::Invalid, "black frames over 1 %".into());
    }
    if s.longest_ms >= 10_000.0 {
        return (Stamp::Invalid, "a stall of 10 s or more".into());
    }
    (Stamp::Certified, format!("{} complete \u{b7} no input", target()))
}

/// The machine, read once when the window is up.
#[derive(Clone, Default)]
struct Sys {
    gpu: String,
    vram_gb: f64,
    cpu: String,
    ram_gb: f64,
    os: String,
}

impl Sys {
    fn line(&self) -> String {
        format!(
            "{} {:.0} GB \u{b7} {} \u{b7} {:.0} GB \u{b7} {}",
            short_gpu(&self.gpu),
            self.vram_gb,
            short_cpu(&self.cpu),
            self.ram_gb,
            self.os
        )
    }
}

/// The settings the run was measured with, from the counters the runtime keeps.
#[derive(Clone, Default, Debug)]
struct Settings {
    /// "S" or "X".
    profile: &'static str,
    /// (Prometheus) "DLSS", "FSR" or "none" ([`crate::klbf_tree::Up`]).
    upscaler: &'static str,
    /// The texture size cap in effect, px; 0: no cap (this tree has none).
    texture_max_dim: u64,
    /// Title pipelines left out on purpose (EXP-0040).
    skipped: u64,
    /// Title pipelines whose host pipeline could not be made (EXP-0040).
    denied: u64,
    draws_per_frame: f64,
    /// Draws and mesh dispatches asked for during the run and not run on the host.
    dropped_pct: f64,
    /// (Prometheus) Whether draws asked, pipelines skipped and denied are counted ([`tree_counts`]).
    counted: bool,
    /// (27/11) Sizes, upscaler, frame generation and screen at the end of the run.
    shown: Shown,
    /// Frames shown per real one with frame generation since the start (0: not known, as in this tree): the
    /// card's shown figure. Not in the result's JSON (its serial and checker stay as they are).
    fg_ratio: f64,
    /// (29/11) The frame generation that ran, brand and frames shown per real one ([`fg_name`]); empty: off.
    fg_name: String,
    /// (Prometheus) This tree's run: ray tracing, upscaler and frame generation as sampled during it. `None` for
    /// results made without it (the checker's fixture), which keep klbf-lab's lines and bytes.
    ours: Option<crate::klbf_tree::Ours>,
}

/// (29/11) "DLSS-G x2", "FSR 3 x2"; empty when none runs. (Prometheus) `brand` from this tree
/// ([`crate::klbf_tree::Ours::fg_brand`]); `x`: the frames shown per rendered one (x2 when not known).
fn fg_name(brand: &str, x: u32) -> String {
    if brand.is_empty() { String::new() } else { format!("{brand} x{}", x.max(2)) }
}

impl Settings {
    /// `drawn` and `asked`: draws run and asked for during the run's `frames`.
    fn read(frames: usize, drawn: u64, asked: u64) -> Settings {
        let [texture_max_dim, skipped, denied] = tree_settings();
        let ours = crate::klbf_tree::ours();
        Settings {
            profile: profile(),
            upscaler: ours.up.name(),
            texture_max_dim,
            skipped,
            denied,
            draws_per_frame: if frames > 0 { drawn as f64 / frames as f64 } else { 0.0 },
            dropped_pct: if asked > 0 { asked.saturating_sub(drawn) as f64 * 100.0 / asked as f64 } else { 0.0 },
            counted: tree_counts(),
            shown: shown_of(&ours),
            fg_ratio: 0.0,
            fg_name: fg_name(ours.fg_brand, ours.fg_x),
            ours: Some(ours),
        }
    }

    /// The frames shown per second with frame generation for a real `fps` (0: off).
    fn fg_fps(&self, fps: f64) -> f64 {
        fg_fps(self.shown.fg, fps, fps * self.fg_ratio, self.shown.fg_x)
    }

    /// "Profile X · DLSS Quality 960p → 1440p" (the upscaler alone before anything was presented).
    fn display(&self) -> String {
        let label = self.shown.label();
        let series = if self.profile == "S" { "Profile S" } else { "Profile X" };
        format!("{series} \u{b7} {}", if label.is_empty() { self.upscaler } else { &label })
    }

    fn textures(&self) -> String {
        match (self.texture_max_dim, &self.ours) {
            (0, Some(_)) => "texture cap: none".into(),
            (0, None) => "textures uncapped".into(),
            (px, _) => format!("textures \u{2264} {px} px"),
        }
    }

    /// The card's short block. (Prometheus) With this tree's run: the upscalers and frame generation, then
    /// ray tracing, after the resolution line ([`crate::klbf_tree::Ours::lines`]).
    fn lines(&self) -> Vec<String> {
        let mut v = vec![self.display()];
        let ours = self.ours.as_ref();
        if let Some(o) = ours {
            v.extend(o.lines());
        }
        if !self.counted {
            if ours.is_none() {
                v.push(self.shown.extras());
            }
            v.push(format!("{:.0} draws/frame \u{b7} dropped: not measured", self.draws_per_frame));
            v.push(if ours.is_some() { "texture cap: none \u{b7} skipped / denied: not measured" } else { "texture cap, pipelines skipped / denied: not measured" }.into());
            return v;
        }
        v.push(if ours.is_some() { self.textures() } else { format!("{} \u{b7} {}", self.textures(), self.shown.extras()) });
        v.push(format!("{:.0} draws/frame \u{b7} {:.1} % dropped", self.draws_per_frame, self.dropped_pct));
        v.push(format!("pipelines: {} skipped \u{b7} {} denied", self.skipped, self.denied));
        v
    }

    fn line(&self) -> String {
        let Some(o) = &self.ours else { return self.line_base() };
        let counts = if self.counted {
            format!("{:.0} draws/frame \u{b7} {:.1} % dropped \u{b7} {} skipped \u{b7} {} denied", self.draws_per_frame, self.dropped_pct, self.skipped, self.denied)
        } else {
            format!("{:.0} draws/frame \u{b7} dropped, skipped and denied not measured by this build", self.draws_per_frame)
        };
        format!("{} \u{b7} {} \u{b7} {} \u{b7} {counts}", self.display(), o.lines().join(" \u{b7} "), self.textures())
    }

    fn line_base(&self) -> String {
        if !self.counted {
            return format!(
                "{} \u{b7} {} \u{b7} {:.0} draws/frame \u{b7} dropped, skipped, denied and texture cap not measured by this build",
                self.display(),
                self.shown.extras(),
                self.draws_per_frame
            );
        }
        format!(
            "{} \u{b7} {} \u{b7} {} \u{b7} {:.0} draws/frame \u{b7} {:.1} % dropped \u{b7} {} skipped \u{b7} {} denied",
            self.display(),
            self.shown.extras(),
            self.textures(),
            self.draws_per_frame,
            self.dropped_pct,
            self.skipped,
            self.denied
        )
    }
}

struct Card {
    stamp: Stamp,
    reason: String,
    serial: String,
    /// "26 Nov 2026", "26.11.26", "2026-11-26T21:04:05".
    date: String,
    date_short: String,
    date_iso: String,
    elapsed: Duration,
    s: Summary,
    sys: Sys,
    set: Settings,
    from: String,
    player: String,
    /// (27/11) The save the run loaded, as the launcher numbers it ("#2", "Autosave"), never its in-game
    /// name (the card is public); empty when not given (`KLBF_BENCH_SAVE`).
    save: String,
    /// (v26.11.4) The player's own note of where the run took place ("city driving"), at most 40
    /// characters; empty when not given (`KLBF_BENCH_WHERE`). Players bench wherever they want.
    place: String,
    /// (v26.11.4) "Save ID": the first 8 hex digits of the SHA-256 of the save's data file, from the
    /// launcher (`KLBF_BENCH_SAVE_ID`). Same ID, same starting point; never a file name or a path.
    save_id: String,
    blocked: u64,
    /// "RAM peak 20.8 GB · VRAM 10.0 / 16 GB · card busy 57 %".
    used: String,
    /// (28/11) "Memory: steady" / "Memory: growing +X MB/min" (empty: not measured).
    memory: String,
    /// (29/11) The release ("v26.11.11", `KLBF_BENCH_VERSION` from the launcher); empty: a source build.
    version: String,
    /// (29/11) The run's CPU use ([`cpu_between`]: the process over all cores, the busiest thread) and the
    /// card's busy share, percent; `None`: not measured.
    cpu: Option<[f64; 2]>,
    gpu_busy: Option<f64>,
    share: String,
    /// "KLBF-Bench-BM-v1-YYYYMMDD-HHMM-<serial>": the PNG, JSON and text files' name.
    file_stem: String,
    png_name: String,
}

/// "avg 16.0 fps, 1% low 5.4"; with frame generation the frames shown, as the card's big figure:
/// "avg 30.2 FPS (base 16.0), 1% low 10.8 (base 5.4)".
fn share_fps(set: &Settings, s: &Summary) -> String {
    if set.fg_fps(s.avg) > 0.0 {
        format!("avg {:.1} FPS (base {:.1}), 1% low {:.1} (base {:.1})", set.fg_fps(s.avg), s.avg, set.fg_fps(s.low1), s.low1)
    } else {
        format!("avg {:.1} fps, 1% low {:.1}", s.avg, s.low1)
    }
}

/// `KLBF_BENCH_SAVE`: the save the launcher isolated for the run, by number only.
fn bench_save() -> String {
    save_number(&std::env::var("KLBF_BENCH_SAVE").unwrap_or_default())
}

/// "#N" or "Autosave" from the launcher's label; anything after it (an in-game name, from an older
/// launcher) is dropped, and anything else gives nothing.
fn save_number(label: &str) -> String {
    let first = label.split_whitespace().next().unwrap_or("");
    let numbered = first.strip_prefix('#').is_some_and(|n| !n.is_empty() && n.len() <= 4 && n.bytes().all(|b| b.is_ascii_digit()));
    if numbered || first == "Autosave" { first.into() } else { String::new() }
}

/// `KLBF_BENCH_WHERE`: the player's note of where the run took place, one line of at most 40 characters
/// ("|" dropped: it separates the share line's fields).
fn bench_where() -> String {
    place_note(&std::env::var("KLBF_BENCH_WHERE").unwrap_or_default())
}

/// `KLBF_BENCH_SAVE_ID`: 8 hex digits, else nothing.
fn bench_save_id() -> String {
    save_id_of(&std::env::var("KLBF_BENCH_SAVE_ID").unwrap_or_default())
}

fn save_id_of(raw: &str) -> String {
    let v = raw.trim().to_ascii_lowercase();
    if v.len() == 8 && v.bytes().all(|b| b.is_ascii_hexdigit()) { v } else { String::new() }
}

/// `KLBF_BENCH_VERSION`: "v26.11.11" (a release's VERSION file), at most 32 plain characters, else nothing.
fn bench_version() -> String {
    version_of(&std::env::var("KLBF_BENCH_VERSION").unwrap_or_default())
}

fn version_of(raw: &str) -> String {
    let v = raw.trim();
    let plain = v.len() <= 32 && v.starts_with(|c: char| c == 'v' || c.is_ascii_digit()) && v.chars().all(|c| c.is_ascii_alphanumeric() || ".-".contains(c));
    if plain { v.into() } else { String::new() }
}

/// (29/11, owner) At most this many characters in the share line: it is posted in chats.
const SHARE_MAX: usize = 300;

/// (29/11, owner) The share line, settings included so two runs compare: "[KLBF Lab Bench BM-v1] v26.11.11
/// owner/repo@sha | GPU | CPU | Profile X, FSR 4 Performance 1080p → 4K, FG FSR 4 x2 | avg … | CPU thread 61%,
/// GPU 97% | CERTIFIED | serial[ | where: …][ | save ID …]". `from`: "owner/repo@sha". The end is what the
/// results checker reads (tools/bench-check.py).
fn share_line(c: &Card, from: &str) -> String {
    let version = if c.version.is_empty() { String::new() } else { format!("{} ", c.version) };
    let mut set = vec![if c.set.profile == "S" { "Profile S".to_owned() } else { "Profile X".to_owned() }, c.set.shown.label()];
    set.push(if c.set.fg_name.is_empty() { "FG off".into() } else { format!("FG {}", c.set.fg_name) });
    // (Prometheus) "RT HW", "RT emu", "RT off".
    if let Some(o) = &c.set.ours {
        set.push(o.rays.short().into());
    }
    set.retain(|s| !s.is_empty());
    let mut v = vec![format!("[KLBF Lab Bench {}] {version}{from}", id()), short_gpu(&c.sys.gpu), short_cpu(&c.sys.cpu), set.join(", "), share_fps(&c.set, &c.s)];
    let used: Vec<String> = [c.cpu.map(|[_, thread]| format!("CPU thread {thread:.0}%")), c.gpu_busy.map(|g| format!("GPU {g:.0}%"))].into_iter().flatten().collect();
    if !used.is_empty() {
        v.push(used.join(", "));
    }
    v.extend([c.stamp.word().to_owned(), c.serial.clone()]);
    if !c.place.is_empty() {
        v.push(format!("where: {}", c.place));
    }
    if !c.save_id.is_empty() {
        v.push(format!("save ID {}", c.save_id));
    }
    v.join(" | ")
}

/// The place note cut so [`share_line`] stays within [`SHARE_MAX`] (the note is the only free text in it).
fn fit_place(c: &Card, from: &str) -> String {
    let fixed = share_line(c, from).chars().count() - c.place.chars().count();
    let p: String = c.place.chars().take(SHARE_MAX.saturating_sub(fixed)).collect();
    p.trim_end().into()
}

fn place_note(raw: &str) -> String {
    let p: String = raw.chars().filter(|c| !c.is_control() && *c != '|').take(40).collect();
    p.trim().into()
}

fn player() -> String {
    let p: String = std::env::var("KLBF_BENCH_PLAYER").unwrap_or_default().chars().filter(|c| !c.is_control()).take(32).collect();
    let p = p.trim();
    if p.is_empty() { "anonymous".into() } else { p.into() }
}

/// Freezes the measurement once, writes the results and puts the card up.
fn finish(early: Option<&'static str>) {
    let mut r = run();
    if r.phase == Phase::Done {
        return;
    }
    let now = counters();
    // Closing during warmup leaves the measured interval empty.
    let base = if r.phase == Phase::Running { r.base } else { now };
    r.phase = Phase::Done;
    let ms = std::mem::take(&mut r.ms);
    let (black, fade) = (r.black_frames(), r.fade);
    drop(r);
    let elapsed = START.get().map_or(Duration::ZERO, Instant::elapsed);
    let early = early.filter(|_| elapsed < run_for());
    let removed = device_removed();
    let s = summarize(&ms);
    let (stamp, mut reason) = verdict(early.is_some(), elapsed.min(run_for()), &s, black, removed);
    if fade > 0 {
        reason += &format!(" \u{b7} fade {fade} frames");
    }
    let set = Settings::read(s.frames, now[2].saturating_sub(base[2]), now[3].saturating_sub(base[3]));
    let t = local_time();
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let month = MONTHS[usize::from(t.wMonth.clamp(1, 12)) - 1];
    let declared = if PROJECT_SOURCE == "declared" { " (declared)" } else { "" };
    let mut card = Card {
        stamp,
        reason,
        serial: String::new(),
        date: format!("{} {month} {} {:02}:{:02}", t.wDay, t.wYear, t.wHour, t.wMinute),
        date_short: format!("{:02}.{:02}.{:02}", t.wDay, t.wMonth, t.wYear % 100),
        date_iso: format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond),
        elapsed: elapsed.min(run_for()),
        s,
        sys: SYS.get().cloned().unwrap_or_default(),
        set,
        from: format!("{PROJECT} @ {SHA}{declared}"),
        player: player(),
        save: bench_save(),
        place: bench_where(),
        save_id: bench_save_id(),
        blocked: BLOCKED.load(Ordering::Relaxed),
        used: String::new(),
        memory: String::new(),
        version: bench_version(),
        cpu: RUN_CPU.lock().unwrap_or_else(|e| e.into_inner()).take().map(|base| cpu_between(&base, &cpu_sample())),
        gpu_busy: None,
        share: String::new(),
        file_stem: String::new(),
        png_name: String::new(),
    };
    // Memory at the end, and the peaks sampled once a second during the measured run.
    let vram = vram_now();
    let peak_ram = PEAK[0].load(Ordering::Relaxed).max(ram_bytes());
    let peak_vram = PEAK[1].load(Ordering::Relaxed).max(vram.0);
    let growth = START.get().map(|&at| crate::memtrend::since(at));
    card.memory = match growth.map(|g| (crate::memtrend::verdict(&g, 3.0), g)) {
        Some(("steady", _)) => "Memory: steady".into(),
        Some(("growing (possible leak)", g)) => format!("Memory: growing +{:.0} MB/min", g.most()),
        _ => String::new(),
    };
    let extra = Extra {
        growth,
        first_last: first_last_minute_fps(&ms),
        black,
        fade,
        removed,
        compiled: [now[0].saturating_sub(base[0]), now[1].saturating_sub(base[1])],
        vram,
        ram: ram_bytes(),
        peaks: (peak_ram, peak_vram),
        why: early.unwrap_or("the full time reached"),
    };
    let busy = [0, 1].map(|i| crate::host::CARD_BUSY_US[i].load(Ordering::Relaxed).saturating_sub(BUSY_BASE[i].load(Ordering::Relaxed)));
    card.gpu_busy = (busy[1] > 0).then(|| 100.0 * busy[0] as f64 / busy[1] as f64);
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    card.used = format!(
        "peak RAM {:.1} GB \u{b7} peak VRAM {:.1} / {} GB{}",
        peak_ram as f64 / GB,
        peak_vram as f64 / GB,
        marketed_gb(card.sys.vram_gb * GB),
        if busy[1] > 0 { format!(" \u{b7} card busy {:.0} %", 100.0 * busy[0] as f64 / busy[1] as f64) } else { String::new() }
    );
    let from = format!("{PROJECT}@{SHA}");
    // The serial's width held for it: the place note cut to fit the share line, before the JSON has it
    card.serial = "0".repeat(8);
    card.place = fit_place(&card, &from);
    let mut doc = result_json(&card, &extra, &window_fps(&ms));
    card.serial = serial(&doc);
    card.share = share_line(&card, &from);
    // Local date and time first, so the results sort and never overwrite each other.
    card.file_stem = format!("KLBF-Bench-{}-{:04}{:02}{:02}-{:02}{:02}-{}", id(), t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, card.serial);
    card.png_name = format!("bench-results\\{}.png", card.file_stem);
    if let J::O(m) = &mut doc {
        m.insert("serial", J::S(card.serial.clone()));
        m.insert("share", J::S(card.share.clone()));
    }
    write_results(&card, &extra, &doc.canonical());
    let _ = CARD.set((card, Instant::now()));
}

struct Extra {
    black: u64,
    /// Written as "fade_frames" only when there was one, so earlier results keep their form.
    fade: u64,
    removed: bool,
    compiled: [u64; 2],
    vram: (u64, u64),
    ram: u64,
    /// Highest working set and card memory during the measured run.
    peaks: (u64, u64),
    why: &'static str,
    /// (28/11) RAM and VRAM growth over the run ([`crate::memtrend::since`]); written only when known.
    growth: Option<crate::memtrend::Growth>,
    /// (28/11) The fps of the run's first and last minute; written only when known.
    first_last: Option<(f64, f64)>,
}

/// (28/11) The fps of the first and of the last 60 s of frame times (ms, in order); `None` under 2 minutes.
fn first_last_minute_fps(ms: &[f64]) -> Option<(f64, f64)> {
    fn minute<'a>(it: impl Iterator<Item = &'a f64>) -> f64 {
        let (mut n, mut t) = (0u32, 0.0);
        for &m in it {
            if t >= 60_000.0 {
                break;
            }
            (n, t) = (n + 1, t + m);
        }
        f64::from(n) * 1000.0 / t
    }
    (ms.iter().sum::<f64>() >= 120_000.0).then(|| (minute(ms.iter()), minute(ms.iter().rev())))
}

fn local_time() -> windows_sys::Win32::Foundation::SYSTEMTIME {
    // SAFETY: a plain struct filled by the call.
    unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        t
    }
}

fn results_dir() -> Option<PathBuf> {
    std::env::var_os("KLBF_BENCH_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_exe().ok()?.parent().map(|p| p.join("bench-results")))
}

const MB: f64 = 1024.0 * 1024.0;

/// A JSON value, written in canonical form ([`J::canonical`]).
enum J {
    Null,
    B(bool),
    I(u64),
    /// Written rounded to 2 decimals.
    F(f64),
    S(String),
    A(Vec<J>),
    O(BTreeMap<&'static str, J>),
}

impl J {
    fn obj<const N: usize>(fields: [(&'static str, J); N]) -> J {
        J::O(fields.into_iter().collect())
    }

    /// The text Python's `json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=False)`
    /// gives for this value read back with `json.loads`: keys sorted, no spaces, non-ASCII as is,
    /// the same escapes, floats in shortest round-trip form (`{:?}` and Python's `repr` agree on
    /// 2-decimal values from 0.01 up to 1e16).
    fn canonical(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            J::Null => out.push_str("null"),
            J::B(b) => out.push_str(if *b { "true" } else { "false" }),
            J::I(n) => out.push_str(&n.to_string()),
            J::F(x) => {
                let r = if x.is_finite() { (x * 100.0).round() / 100.0 } else { 0.0 };
                // `+ 0.0` turns -0.0 into 0.0.
                out.push_str(&format!("{:?}", r + 0.0));
            }
            J::S(s) => {
                out.push('"');
                for c in s.chars() {
                    match c {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        '\u{8}' => out.push_str("\\b"),
                        '\u{c}' => out.push_str("\\f"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            J::A(v) => {
                out.push('[');
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    x.write(out);
                }
                out.push(']');
            }
            J::O(m) => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    J::S((*k).to_string()).write(out);
                    out.push(':');
                    x.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// The serial (schema 1): the first 8 hex characters of SHA-256 over the UTF-8 bytes of the result
/// JSON in canonical form ([`J::canonical`]) without its "serial" and "share" fields (the share
/// line carries the serial). The check, in Python:
/// `d.pop('serial'); d.pop('share'); hashlib.sha256(json.dumps(d, sort_keys=True,
/// separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()[:8]`.
fn serial(doc: &J) -> String {
    sha256(doc.canonical().as_bytes()).iter().take(4).map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 (FIPS 180-4): the checker has Python's standard library only, so not blake3.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for (k, wi) in K.iter().zip(w) {
            let [a, b, c, d, e, f, g, hh] = v;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = hh.wrapping_add(s1).wrapping_add((e & f) ^ (!e & g)).wrapping_add(*k).wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            v = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (x, y) in h.iter_mut().zip(v) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (o, x) in out.chunks_exact_mut(4).zip(h) {
        o.copy_from_slice(&x.to_be_bytes());
    }
    out
}

/// The result without "serial" and "share" (schema 1).
fn result_json(c: &Card, x: &Extra, per_second: &[f64]) -> J {
    let s = &c.s;
    let t = &c.set;
    let mut doc = J::obj([
        ("bench", J::S("KLBF Lab Bench".into())),
        ("test", J::S(format!("KLBF Lab Bench {}", id()))),
        ("test_id", J::S(id())),
        ("schema", J::I(1)),
        ("stamp", J::S(c.stamp.word().into())),
        ("reason", J::S(c.reason.clone())),
        ("stop", J::S(x.why.into())),
        ("date", J::S(c.date_iso.clone())),
        ("project", J::S(PROJECT.into())),
        ("project_source", J::S(PROJECT_SOURCE.into())),
        ("sha", J::S(SHA.into())),
        ("player", J::S(c.player.clone())),
        ("gpu", J::S(c.sys.gpu.clone())),
        ("gpu_vram_gb", J::F(c.sys.vram_gb)),
        ("cpu", J::S(c.sys.cpu.clone())),
        ("ram_gb", J::F(c.sys.ram_gb)),
        ("os", J::S(c.sys.os.clone())),
        // (27/11) The desktop mode of the monitor the game window was on.
        ("display_native", size_or_null(t.shown.screen)),
        ("duration_s", J::F(c.elapsed.as_secs_f64())),
        ("target_s", J::I(run_for().as_secs())),
        ("frames", J::I(s.frames as u64)),
        (
            "fps",
            J::obj([
                ("avg", J::F(s.avg)),
                ("median", J::F(s.median)),
                ("low_1pct", J::F(s.low1)),
                ("low_5pct", J::F(s.low5)),
                ("min", J::F(s.min)),
                ("max", J::F(s.max)),
            ]),
        ),
        // The frame rate of each 1-second window, in order: what min and max are taken from.
        ("fps_per_second", J::A(per_second.iter().map(|&f| J::F(f)).collect())),
        ("pct_time_ge_12fps", J::F(s.pct12)),
        ("freezes_over_200ms", J::I(s.freezes as u64)),
        ("longest_frame_ms", J::F(s.longest_ms)),
        ("black_frames", J::I(x.black)),
        ("device_removed", J::B(x.removed)),
        ("inputs_blocked", J::I(c.blocked)),
        ("shaders_translated", J::I(x.compiled[0])),
        ("pipelines_compiled", J::I(x.compiled[1])),
        ("vram_end_mb", J::F(x.vram.0 as f64 / MB)),
        ("ram_peak_mb", J::F(x.peaks.0 as f64 / MB)),
        ("vram_peak_mb", J::F(x.peaks.1 as f64 / MB)),
        ("vram_budget_mb", J::F(x.vram.1 as f64 / MB)),
        ("ram_end_mb", J::F(x.ram as f64 / MB)),
        (
            "settings",
            J::obj([
                ("profile", J::S(t.profile.into())),
                ("upscaler", J::S(t.upscaler.into())),
                // A size in px, not MB: the runtime caps textures by their largest side (null: no cap).
                ("texture_max_dim", if t.texture_max_dim > 0 { J::I(t.texture_max_dim) } else { J::Null }),
                ("pipelines_skipped", J::I(t.skipped)),
                ("pipelines_denied", J::I(t.denied)),
                ("draws_per_frame", J::F(t.draws_per_frame)),
                ("dropped_draws_pct", J::F(t.dropped_pct)),
                // (27/11) What the frame was drawn at and shown on.
                ("output_size", size_or_null(t.shown.output)),
                ("render_size", size_or_null(t.shown.render)),
                (
                    "upscaler_kind",
                    J::S(match t.shown.upscaler { Upscaler::Native => "native", Upscaler::Title => "title", Upscaler::Fsr => "fsr", Upscaler::Dlss => "dlss" }.into()),
                ),
                ("upscaler_preset", t.shown.preset().map_or(J::Null, |p| J::S(p.into()))),
                ("upscaler_version", if t.shown.fsr.is_empty() { J::Null } else { J::S(t.shown.fsr.clone()) }),
                ("resolution", J::S(t.shown.label())),
                ("frame_generation", J::B(t.shown.fg)),
            ]),
        ),
    ]);
    // (Prometheus, in place of klbf-lab's launcher settings) This tree's run, and with frame generation the frames
    // shown: only in results that have it, so the checker's fixture keeps its bytes and serial.
    if let (J::O(m), Some(o)) = (&mut doc, &t.ours) {
        if let Some(J::O(st)) = m.get_mut("settings") {
            use crate::klbf_tree::Up;
            st.insert("ray_tracing", J::B(o.rays.on()));
            st.insert("ray_tracing_mode", J::S(o.rays.mode().into()));
            st.insert("hwrt_asked", J::B(o.hwrt));
            st.insert("hwrt_context_pct", o.context_pct.map_or(J::Null, J::F));
            // What the HWRT mirror held at the end and the most over the run (null: no HWRT or no mirror).
            let held = |h: crate::klbf_tree::Held| {
                J::obj([
                    ("blas", J::I(h.blas)),
                    ("tlas", J::I(h.tlas)),
                    ("mb", J::I(h.bytes >> 20)),
                    ("contexts", J::I(h.contexts)),
                    ("contexts_valid", J::I(h.valid)),
                ])
            };
            st.insert("hwrt_mirror_end", o.held.map_or(J::Null, held));
            st.insert("hwrt_mirror_peak", o.peak.map_or(J::Null, held));
            st.insert("dlss", J::B(o.up == Up::Dlss));
            st.insert("dlss_asked", J::B(o.dlss_asked));
            st.insert("fsr", J::B(o.up == Up::Fsr));
            st.insert("frame_generation_kind", if o.fg_brand.is_empty() { J::Null } else { J::S(o.fg_brand.into()) });
            st.insert("frame_generation_on_pct", J::F(o.fg_pct));
            // Whether draws asked, pipelines skipped and denied are counted (EXP-0040): 0 above otherwise.
            st.insert("tree_counts", J::B(t.counted));
        }
        if t.fg_fps(s.avg) > 0.0 {
            let f = |v: f64| J::F(t.fg_fps(v));
            m.insert(
                "fps_shown",
                J::obj([("avg", f(s.avg)), ("median", f(s.median)), ("low_1pct", f(s.low1)), ("low_5pct", f(s.low5)), ("min", f(s.min)), ("max", f(s.max))]),
            );
        }
    }
    if let (J::O(m), true) = (&mut doc, x.fade > 0) {
        m.insert("fade_frames", J::I(x.fade));
    }
    // (28/11) The memory trend, only when known: earlier results keep their bytes and serial.
    if let J::O(m) = &mut doc {
        if let Some(v) = x.growth.and_then(|g| g.ram) {
            m.insert("ram_growth_mb_per_min", J::F(v));
        }
        if let Some(v) = x.growth.and_then(|g| g.vram) {
            m.insert("vram_growth_mb_per_min", J::F(v));
        }
        if let Some((first, last)) = x.first_last {
            m.insert("fps_first_minute_vs_last_minute", J::obj([("first", J::F(first)), ("last", J::F(last))]));
        }
    }
    // (27/11) Only when the launcher named the save: results without it keep their bytes and serial.
    if let (J::O(m), false) = (&mut doc, c.save.is_empty()) {
        m.insert("bench_save", J::S(c.save.clone()));
    }
    // (v26.11.4) Likewise the player's note of where the run took place.
    if let (J::O(m), false) = (&mut doc, c.place.is_empty()) {
        m.insert("where", J::S(c.place.clone()));
    }
    if let (J::O(m), false) = (&mut doc, c.save_id.is_empty()) {
        m.insert("save_id", J::S(c.save_id.clone()));
    }
    // (29/11, owner) The release, the frame generation that ran and the run's CPU and card use: only when known,
    // so earlier results keep their bytes and serial.
    if let J::O(m) = &mut doc {
        let pct = |v: f64| J::F(v.min(100.0));
        if !c.version.is_empty() {
            m.insert("version", J::S(c.version.clone()));
        }
        if let Some([process, thread]) = c.cpu {
            m.insert("cpu_process_pct", pct(process));
            m.insert("cpu_busiest_thread_pct", pct(thread));
        }
        if let Some(g) = c.gpu_busy {
            m.insert("gpu_busy_pct", pct(g));
        }
        if let (false, Some(J::O(st))) = (t.fg_name.is_empty(), m.get_mut("settings")) {
            st.insert("frame_generation_name", J::S(t.fg_name.clone()));
        }
    }
    doc
}

/// "2560x1440", or null when not known.
fn size_or_null(s: [u32; 2]) -> J {
    if s[1] == 0 { J::Null } else { J::S(wxh(s)) }
}

fn write_results(c: &Card, x: &Extra, json: &str) {
    let s = &c.s;
    let mut text = vec![
        format!("KLBF Lab Bench {}", id()),
        format!("Result:     {} \u{2013} {}", c.stamp.word(), c.reason),
        format!("Serial:     {}", c.serial),
        format!("Date:       {}", c.date_iso),
        format!("From:       {} \u{b7} player: {}{}", c.from, c.player, if c.save.is_empty() { String::new() } else { format!(" \u{b7} save {}", c.save) }),
        format!("Machine:    {}", c.sys.line()),
        format!("Settings:   {}", c.set.line()),
        format!("Duration:   {} / {} ({})", mmss(c.elapsed), target(), x.why),
        format!(
            "FPS:        {}avg {:.1} \u{b7} median {:.1} \u{b7} 1% low {:.1} \u{b7} 5% low {:.1} \u{b7} min {:.1} \u{b7} max {:.1} (1 s windows){}",
            if c.set.fg_fps(s.avg) > 0.0 { "base (real frames): " } else { "" },
            s.avg, s.median, s.low1, s.low5, s.min, s.max,
            match c.set.fg_fps(s.avg) {
                fg if fg > 0.0 => {
                    let f = |v: f64| c.set.fg_fps(v);
                    format!(
                        "\r\nFPS shown:  avg {fg:.1} \u{b7} median {:.1} \u{b7} 1% low {:.1} \u{b7} 5% low {:.1} \u{b7} min {:.1} \u{b7} max {:.1} (frame generation, as on the card)",
                        f(s.median), f(s.low1), f(s.low5), f(s.min), f(s.max)
                    )
                }
                _ => String::new(),
            }
        ),
        format!("Time >= 12 fps: {:.1} %", s.pct12),
        format!("Freezes (>200 ms): {} (longest frame {:.0} ms)", s.freezes, s.longest_ms),
        format!("Black frames: {} (fades left out: {}) \u{b7} device removed: {}", x.black, x.fade, if x.removed { "yes" } else { "no" }),
        format!("Inputs blocked: {}", c.blocked),
        format!("Compiled during the run: {} shaders, {} pipelines", x.compiled[0], x.compiled[1]),
        format!("At the end: VRAM {:.0} MB of {} GB \u{b7} RAM {:.0} MB", x.vram.0 as f64 / MB, marketed_gb(c.sys.vram_gb * 1024.0 * MB), x.ram as f64 / MB),
        format!("Peaks during the run: RAM {:.0} MB \u{b7} VRAM {:.0} MB", x.peaks.0 as f64 / MB, x.peaks.1 as f64 / MB),
        String::new(),
        "Share:".into(),
        c.share.clone(),
        String::new(),
    ];
    // (Prometheus) This tree's run on lines of its own, after the settings.
    if let Some(o) = &c.set.ours {
        let l = o.lines();
        let mut ours = vec![format!("Upscaling:  {}", l[0]), format!("Rays:       {}", l[1])];
        if let (Some(h), Some(p)) = (o.held, o.peak) {
            ours.push(format!(
                "Mirror:     {} at the end \u{b7} most during the run: {} BLAS, {} TLAS, {:.1} GB, {} valid contexts",
                h.line(),
                p.blas,
                p.tlas,
                p.bytes as f64 / (1u64 << 30) as f64,
                p.valid
            ));
        }
        text.splice(7..7, ours);
    }
    let text = text.join("\r\n");
    let Some(dir) = results_dir() else {
        tracing::warn!("KLBF Lab Bench: no folder for the results");
        return;
    };
    if let Err(e) = outside_repo(&dir) {
        tracing::warn!(error = %e, "KLBF Lab Bench: results not written");
        return;
    }
    let stem = dir.join(&c.file_stem);
    let png = render_png(c);
    let written = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(stem.with_extension("json"), json))
        .and_then(|()| std::fs::write(stem.with_extension("txt"), text))
        .and_then(|()| std::fs::write(stem.with_extension("png"), png));
    match written {
        Ok(()) => {
            let path = stem.with_extension("png");
            tracing::info!(path = %path.display(), share = %c.share, "KLBF Lab Bench: results saved");
            println!("KLBF Lab Bench {} saved: {}\n{}", id(), path.display(), c.share);
        }
        Err(e) => tracing::warn!(error = %e, dir = %dir.display(), "KLBF Lab Bench: results not written"),
    }
}

/// The card alone at the template's size, as an RGB PNG.
fn render_png(c: &Card) -> Vec<u8> {
    let bm = render_card(c, 1280, 820, false);
    let rgb: Vec<u8> = bm.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    encode_png(bm.w as u32, bm.h as u32, &rgb)
}

// ---------------------------------------------------------------------------------------------
// PNG decoding (8-bit RGB or RGBA, not interlaced), for the template

/// Straight RGBA pixels of `png`.
fn decode_png(png: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    if png.get(..8)? != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (mut at, mut w, mut h, mut bpp, mut idat) = (8, 0usize, 0usize, 0usize, Vec::new());
    while at + 8 <= png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().ok()?) as usize;
        let kind = &png[at + 4..at + 8];
        let data = png.get(at + 8..at + 8 + len)?;
        match kind {
            b"IHDR" => {
                w = u32::from_be_bytes(data[0..4].try_into().ok()?) as usize;
                h = u32::from_be_bytes(data[4..8].try_into().ok()?) as usize;
                bpp = match (data[8], data[9], data[12]) {
                    (8, 2, 0) => 3,
                    (8, 6, 0) => 4,
                    _ => return None,
                };
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    let stride = w * bpp;
    let mut raw = vec![0u8; h * (stride + 1)];
    let (out, rc) = zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
    if rc != zlib_rs::ReturnCode::Ok || out.len() != h * (stride + 1) || bpp == 0 {
        return None;
    }
    let mut px = vec![0u8; h * stride];
    for y in 0..h {
        let kind = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (done, row) = px.split_at_mut(y * stride);
        let prev = if y > 0 { &done[(y - 1) * stride..] } else { &[][..] };
        let row = &mut row[..stride];
        for i in 0..stride {
            let a = if i >= bpp { row[i - bpp] } else { 0 };
            let b = prev.get(i).copied().unwrap_or(0);
            let c = if i >= bpp { prev.get(i - bpp).copied().unwrap_or(0) } else { 0 };
            let pred = match kind {
                1 => a,
                2 => b,
                3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                4 => crate::pixels::paeth(a, b, c),
                _ => 0,
            };
            row[i] = src[i].wrapping_add(pred);
        }
    }
    if bpp == 3 {
        px = px.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    }
    Some((w, h, px))
}

// ---------------------------------------------------------------------------------------------
// The thread and its window (idle until the card)

/// A swap chain of `size` for the game window `hwnd` (through frame generation's if `framegen`) was made:
/// kept for the resolution line and the caption's card memory. Starts our thread (the first call only;
/// with `KLBF_BENCH=bm-v1`).
pub(crate) fn start(hwnd: windows::Win32::Foundation::HWND, adapter: Option<IDXGIAdapter3>, size: [u32; 2], framegen: bool) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let game = hwnd.0 as usize;
    OUTPUT.store(pack(size), Ordering::Relaxed);
    FRAMEGEN.store(framegen, Ordering::Relaxed);
    GAME.store(game, Ordering::Relaxed);
    let mut kept = ADAPTER.lock().unwrap_or_else(|e| e.into_inner());
    if kept.is_none() {
        kept.clone_from(&adapter);
    }
    drop(kept);
    if !active() {
        return;
    }
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new().name("klbf-bench".into()).spawn(move || thread(game as HWND, adapter));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "KLBF Lab Bench thread not started");
        }
    });
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn reg(path: &str, name: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let (key, value) = (wide(path), wide(name));
    let mut buf = [0u16; 256];
    let mut bytes = std::mem::size_of_val(&buf) as u32;
    // SAFETY: a buffer of the size passed.
    let rc = unsafe {
        RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr().cast(), &mut bytes)
    };
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    (rc == 0).then(|| String::from_utf16_lossy(&buf[..len]).trim().to_string())
}

fn read_sys(adapter: Option<&IDXGIAdapter3>) -> Sys {
    // SAFETY: a plain query.
    let desc = adapter.and_then(|a| unsafe { a.GetDesc().ok() });
    let gpu = desc
        .as_ref()
        .map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').trim().to_string())
        .unwrap_or_else(|| "GPU".into());
    let vram_gb = desc.map_or(0.0, |d| d.DedicatedVideoMemory as f64 / (1024.0 * MB));
    // SAFETY: a plain struct filled by the call.
    let ram_gb = unsafe {
        let mut ms = std::mem::zeroed::<MEMORYSTATUSEX>();
        ms.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut ms);
        // (27/11, the owner) The memory installed ("32 GB"), not what Windows leaves usable (31.4).
        let mut kb = 0u64;
        if GetPhysicallyInstalledSystemMemory(&mut kb) != 0 && kb > 0 { kb as f64 * 1024.0 / (1024.0 * MB) } else { ms.ullTotalPhys as f64 / (1024.0 * MB) }
    };
    let nt = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion";
    let build: u32 = reg(nt, "CurrentBuild").and_then(|b| b.parse().ok()).unwrap_or(0);
    let mut product = reg(nt, "ProductName").unwrap_or_else(|| "Windows".into());
    // ProductName still says Windows 10 on 11.
    if build >= 22000 {
        product = product.replace("Windows 10", "Windows 11");
    }
    let os = format!("{} {}", product.replace("Windows", "Win"), reg(nt, "DisplayVersion").unwrap_or_default()).trim().to_string();
    Sys {
        gpu,
        vram_gb,
        cpu: reg(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString").unwrap_or_else(|| "CPU".into()),
        ram_gb,
        os,
    }
}

fn ours_in_front() -> bool {
    let mut pid = 0u32;
    // SAFETY: plain queries.
    unsafe {
        let front = GetForegroundWindow();
        GetWindowThreadProcessId(front, &mut pid);
        !front.is_null() && pid == GetCurrentProcessId()
    }
}

/// XInput slots found empty, looked at again after a second (asking an empty slot is slow).
struct Pads([Option<Instant>; 4]);

impl Pads {
    fn any(&mut self) -> bool {
        let now = Instant::now();
        (0..4).any(|slot| {
            if self.0[slot].is_some_and(|t| now < t) {
                return false;
            }
            let mut st = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut st) } != 0 {
                self.0[slot] = Some(now + Duration::from_secs(1));
                return false;
            }
            let g = st.Gamepad;
            g.wButtons != 0
                || g.bLeftTrigger > 30
                || g.bRightTrigger > 30
                || [g.sThumbLX, g.sThumbLY, g.sThumbRX, g.sThumbRY].iter().any(|v| v.unsigned_abs() > 8000)
        })
    }
}

/// Any key held (while a window of ours is in front) or pad input; F10 and F12 left out when
/// `skip_ours`.
fn any_input(pads: &mut Pads, skip_ours: bool) -> bool {
    let keys = ours_in_front()
        && (0x08..=0xFE)
            .filter(|&vk| !(skip_ours && (vk == VK_F10 || vk == VK_F12)))
            // SAFETY: plain queries.
            .any(|vk| unsafe { GetAsyncKeyState(vk) } < 0);
    keys || pads.any()
}

fn exit_now() {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if ONCE.swap(true, Ordering::SeqCst) {
        return;
    }
    tracing::info!("KLBF Lab Bench: card closed, ending the run");
    match EXIT.get() {
        Some(f) => f(),
        None => std::process::exit(0),
    }
}

/// Sets the layered window's picture and position in one go (as Neptune's overlay does).
///
/// # Safety
/// `window` is a live layered window of this thread.
unsafe fn present(window: HWND, bm: &Bitmap, at: POINT) {
    // SAFETY: a 32-bit top-down DIB the size of the bitmap, filled with its premultiplied pixels
    // as BGRA, handed to UpdateLayeredWindow, then freed.
    unsafe {
        let screen = GetDC(std::ptr::null_mut());
        let dc = CreateCompatibleDC(screen);
        let info = dib_info(bm.w as i32, bm.h as i32);
        let mut bits = std::ptr::null_mut();
        let dib = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        if !dib.is_null() && !bits.is_null() {
            let dst = std::slice::from_raw_parts_mut(bits.cast::<u8>(), bm.px.len());
            for (d, s) in dst.chunks_exact_mut(4).zip(bm.px.chunks_exact(4)) {
                d.copy_from_slice(&[s[2], s[1], s[0], s[3]]);
            }
            let old = SelectObject(dc, dib);
            let size = SIZE { cx: bm.w as i32, cy: bm.h as i32 };
            let from = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION { BlendOp: AC_SRC_OVER as u8, BlendFlags: 0, SourceConstantAlpha: 255, AlphaFormat: AC_SRC_ALPHA as u8 };
            UpdateLayeredWindow(window, screen, &at, &size, dc, &from, 0, &blend, ULW_ALPHA);
            SelectObject(dc, old);
            DeleteObject(dib);
        }
        DeleteDC(dc);
        ReleaseDC(std::ptr::null_mut(), screen);
    }
}

fn dib_info(w: i32, h: i32) -> BITMAPINFO {
    BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [RGBQUAD { rgbBlue: 0, rgbGreen: 0, rgbRed: 0, rgbReserved: 0 }],
    }
}

unsafe extern "system" fn proc(hwnd: HWND, msg: u32, wp: usize, lp: isize) -> isize {
    // SAFETY: the standard handlers; the picture is set by `present`, not by painting.
    unsafe {
        match msg {
            WM_NCHITTEST => HTTRANSPARENT as isize,
            WM_MOUSEACTIVATE => MA_NOACTIVATE as isize,
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }
}

/// The corner label during the run: text only, no figures, so it cannot sway the run.
fn label_text(started: Option<Duration>) -> String {
    match started {
        None => "KLBF Lab Bench \u{b7} waiting for the world".into(),
        Some(d) => format!("KLBF Lab Bench \u{b7} in progress {} / {}", mmss(d.min(run_for())), target()),
    }
}

/// The game window's title during the run (the label may sit on another screen or behind a window;
/// the title shows in the taskbar and on the window's own frame).
fn title_text(started: Option<Duration>) -> String {
    match started {
        None => "KLBF Lab Bench | waiting for the world".into(),
        Some(d) => format!("KLBF Lab Bench | Time {} / {}", mmss(d.min(run_for())), target()),
    }
}

/// Whether the bench owns the game window's title (from the start until the results): a caption
/// with figures (FPS) stays off meanwhile.
pub fn holds_title() -> bool {
    active() && run().phase != Phase::Done
}

/// Sets `game`'s title without waiting on its thread for more than 200 ms (a title thread may not
/// pump for a while). `buf` keeps the text alive until the next call.
///
/// # Safety
/// `game` is a window handle (it may be gone).
unsafe fn set_title(game: HWND, buf: &mut Vec<u16>, s: &str) {
    *buf = wide(s);
    let mut out = 0usize;
    // SAFETY: a NUL-terminated text kept in `buf`.
    unsafe { SendMessageTimeoutW(game, WM_SETTEXT, 0, buf.as_ptr() as isize, SMTO_ABORTIFHUNG, 200, &mut out) };
}

/// `s`, small, light on a semi-transparent dark pill.
fn label(s: &str) -> Bitmap {
    let m = text(UI, 13.0, 0.0, s);
    let (w, h) = (m.w + 16, m.h + 8);
    let mut bm = Bitmap::new(w, h);
    bm.fill_round((0, 0, w, h), 6.0, [16, 12, 20], 110);
    paint(&mut bm, &m, 8, 4, 190, [230, 225, 235]);
    bm
}

fn thread(game: HWND, adapter: Option<IDXGIAdapter3>) {
    let _ = SYS.set(read_sys(adapter.as_ref()));
    *ADAPTER.lock().unwrap_or_else(|e| e.into_inner()) = adapter;
    let class = wide("KlbfLabBench");
    const KEYS: usize = 1;
    // SAFETY: window class and window made and used on this thread only.
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null());
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: instance,
            hIcon: std::ptr::null_mut(),
            hCursor: std::ptr::null_mut(),
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: class.as_ptr(),
        };
        RegisterClassW(&wc);
        let window = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            class.as_ptr(),
            class.as_ptr(),
            WS_POPUP,
            0,
            0,
            10,
            10,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        );
        if window.is_null() {
            tracing::warn!("KLBF Lab Bench window not created");
            return;
        }
        tracing::info!("KLBF Lab Bench BM-v1 on (F10 stops the run)");
        SetTimer(window, KEYS, 40, None);
        let mut pads = Pads([None; 4]);
        let (mut f10, mut pressed, mut armed) = (false, false, false);
        let mut shown_secs = u64::MAX;
        let (born, mut label_tick) = (Instant::now(), u64::MAX);
        // The game's own title, read without a message (its thread may be busy), put back after.
        let mut normal = [0u16; 256];
        let n = InternalGetWindowText(game, normal.as_mut_ptr(), normal.len() as i32).max(0) as usize;
        let normal = String::from_utf16_lossy(&normal[..n]);
        let (mut title_buf, mut title_back) = (Vec::new(), false);
        // The card at the client size, drawn once per size.
        let mut cache: Option<Bitmap> = None;
        let mut copied = false;
        let mut msg = std::mem::zeroed::<MSG>();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            if !(msg.message == WM_TIMER && msg.hwnd == window) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
                continue;
            }
            if let Some((card, at)) = CARD.get() {
                if !title_back {
                    title_back = true;
                    set_title(game, &mut title_buf, &normal);
                    copied = copy_to_clipboard(window, &card.share);
                    if !copied {
                        tracing::warn!("KLBF Lab Bench: share line not copied to the clipboard");
                    }
                }
                // Released first, then any press (or 60 s) closes.
                let now = any_input(&mut pads, false);
                if !armed {
                    armed = !now;
                } else if now {
                    exit_now();
                }
                if at.elapsed() >= CARD_FOR {
                    exit_now();
                }
                // Redrawn once a second (the countdown) or when the window's size changes.
                let left = CARD_FOR.saturating_sub(at.elapsed()).as_secs();
                let mut client = std::mem::zeroed::<RECT>();
                let mut origin = POINT { x: 0, y: 0 };
                let there = IsWindow(game) != 0
                    && IsIconic(game) == 0
                    && GetClientRect(game, &mut client) != 0
                    && ClientToScreen(game, &mut origin) != 0;
                if !there {
                    ShowWindow(window, SW_HIDE);
                    continue;
                }
                let (cw, ch) = (client.right.max(1) as usize, client.bottom.max(1) as usize);
                let resized = cache.as_ref().is_none_or(|b| (b.w, b.h) != (cw, ch));
                if resized {
                    cache = Some(render_card(card, cw, ch, true));
                } else if left == shown_secs {
                    continue;
                }
                shown_secs = left;
                let Some(base) = cache.as_ref() else { continue };
                let mut bm = Bitmap { w: base.w, h: base.h, px: base.px.clone() };
                footer(&mut bm, &format!("Any key or button closes \u{b7} {left} s"), copied);
                present(window, &bm, origin);
                SetWindowPos(window, HWND_TOPMOST, origin.x, origin.y, bm.w as i32, bm.h as i32, SWP_NOACTIVATE | SWP_SHOWWINDOW);
                continue;
            }
            let d10 = GetAsyncKeyState(VK_F10) < 0;
            if d10 && !f10 && ours_in_front() {
                finish(Some("F10"));
            }
            f10 = d10;
            if input_locked() {
                let now = any_input(&mut pads, true);
                if now && !pressed {
                    BLOCKED.fetch_add(1, Ordering::Relaxed);
                }
                pressed = now;
            }
            // A game that stops presenting still ends at the run's time.
            if START.get().is_some_and(|s| s.elapsed() >= run_for()) {
                finish(None);
            }
            // The title and the corner label, once a second at most.
            let tick = born.elapsed().as_secs();
            if tick != label_tick {
                label_tick = tick;
                sample_peaks();
                let started = START.get().map(Instant::elapsed);
                // Set every second (a caption thread of the host may have put its own back).
                if holds_title() && IsWindow(game) != 0 {
                    // "· compiling N shaders" after it while pipelines are being made (none at 0).
                    let live = if started.is_some() { live_figures() } else { String::new() };
                    let text = crate::shell::compiling(title_text(started) + &live, " | ", crate::pipeline::making());
                    set_title(game, &mut title_buf, &text);
                }
                // Placed from the game window's own rectangle, read every time (it may sit on
                // any screen, and move): its top-left, below the frame when the client starts
                // inside it.
                let mut rect = std::mem::zeroed::<RECT>();
                let mut origin = POINT { x: 0, y: 0 };
                if IsWindow(game) != 0 && IsIconic(game) == 0 && ours_in_front() && GetWindowRect(game, &mut rect) != 0 {
                    let inside = ClientToScreen(game, &mut origin) != 0
                        && (rect.left..rect.right).contains(&origin.x)
                        && (rect.top..rect.bottom).contains(&origin.y);
                    let corner = if inside { origin } else { POINT { x: rect.left, y: rect.top } };
                    let bm = label(&label_text(started));
                    let at = POINT { x: corner.x + 12, y: corner.y + 12 };
                    present(window, &bm, at);
                    SetWindowPos(window, HWND_TOPMOST, at.x, at.y, bm.w as i32, bm.h as i32, SWP_NOACTIVATE | SWP_SHOWWINDOW);
                } else {
                    ShowWindow(window, SW_HIDE);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Drawing the variable parts: coverage masks, GDI text

/// A coverage mask (0..=255), `w` x `h`; `ascent`/`adv` for text.
struct Mask {
    w: usize,
    h: usize,
    v: Vec<u8>,
    ascent: f32,
    adv: f32,
}

impl Mask {
    fn new(w: usize, h: usize) -> Mask {
        Mask { w, h, v: vec![0; w * h], ascent: 0.0, adv: 0.0 }
    }

    fn max(&mut self, x: i32, y: i32, c: u8) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let p = &mut self.v[y as usize * self.w + x as usize];
            *p = (*p).max(c);
        }
    }

    fn get(&self, x: i32, y: i32) -> f32 {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h { f32::from(self.v[y as usize * self.w + x as usize]) } else { 0.0 }
    }

    fn sample(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (xi, yi) = (x0 as i32, y0 as i32);
        let top = self.get(xi, yi) * (1.0 - fx) + self.get(xi + 1, yi) * fx;
        let bottom = self.get(xi, yi + 1) * (1.0 - fx) + self.get(xi + 1, yi + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }

    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        for y in y0.round() as i32..y1.round() as i32 {
            for x in x0.round() as i32..x1.round() as i32 {
                self.max(x, y, 255);
            }
        }
    }

    fn blit(&mut self, m: &Mask, x: i32, y: i32) {
        for j in 0..m.h {
            for i in 0..m.w {
                self.max(x + i as i32, y + j as i32, m.v[j * m.w + i]);
            }
        }
    }

    /// `m` turned by `a` radians (clockwise on screen) about its centre, centred at (cx, cy).
    fn blit_rotated(&mut self, m: &Mask, cx: f32, cy: f32, a: f32) {
        let r = ((m.w * m.w + m.h * m.h) as f32).sqrt() / 2.0 + 1.0;
        let (sin, cos) = a.sin_cos();
        let (hw, hh) = (m.w as f32 / 2.0, m.h as f32 / 2.0);
        for y in (cy - r).floor() as i32..=(cy + r).ceil() as i32 {
            for x in (cx - r).floor() as i32..=(cx + r).ceil() as i32 {
                let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                let (sx, sy) = (dx * cos + dy * sin + hw, -dx * sin + dy * cos + hh);
                let c = m.sample(sx - 0.5, sy - 0.5);
                if c > 0.5 {
                    self.max(x, y, c.min(255.0) as u8);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Font(&'static str, i32);
const IMPACT: Font = Font("Impact", 400);
const ARIAL: Font = Font("Arial", 400);
const ARIAL_BOLD: Font = Font("Arial", 700);
const ARIAL_BLACK: Font = Font("Arial Black", 900);
const GEORGIA: Font = Font("Georgia", 400);
const GEORGIA_BOLD: Font = Font("Georgia", 700);
const UI: Font = Font("Segoe UI", 400);

/// GDI as a glyph rasteriser only (as Neptune's overlay): `s` drawn white on black into a scratch
/// DIB; its grey level is the coverage. `extra`: pixels added after each character.
fn text(font: Font, px: f32, extra: f32, s: &str) -> Mask {
    let t: Vec<u16> = s.encode_utf16().collect();
    let face = wide(font.0);
    let mut out = Mask::new(0, 0);
    if t.is_empty() {
        return out;
    }
    // SAFETY: a memory DC, a font and a DIB section made, used and freed here; the DIB is read
    // after GdiFlush within its w x h x 4 bytes.
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        if dc.is_null() {
            return out;
        }
        let f = CreateFontW(-(px.round() as i32).max(1), 0, 0, 0, font.1, 0, 0, 0, 1, 0, 0, ANTIALIASED_QUALITY as u32, 0, face.as_ptr());
        if !f.is_null() {
            let old_font = SelectObject(dc, f);
            SetTextCharacterExtra(dc, extra.round() as i32);
            let mut size = SIZE { cx: 0, cy: 0 };
            GetTextExtentPoint32W(dc, t.as_ptr(), t.len() as i32, &mut size);
            let mut tm = std::mem::zeroed::<TEXTMETRICW>();
            GetTextMetricsW(dc, &mut tm);
            let (w, h) = (size.cx + (px * 0.2) as i32 + 2, size.cy.max(1));
            let info = dib_info(w, h);
            let mut bits = std::ptr::null_mut();
            let dib = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
            if !dib.is_null() && !bits.is_null() && w > 0 {
                let old = SelectObject(dc, dib);
                SetBkMode(dc, TRANSPARENT as i32);
                SetTextColor(dc, 0x00ff_ffff);
                TextOutW(dc, 1, 0, t.as_ptr(), t.len() as i32);
                GdiFlush();
                let grey = std::slice::from_raw_parts(bits.cast::<u8>(), (w * h) as usize * 4);
                out = Mask::new(w as usize, h as usize);
                for (o, p) in out.v.iter_mut().zip(grey.chunks_exact(4)) {
                    *o = p[1];
                }
                out.ascent = tm.tmAscent as f32;
                out.adv = size.cx as f32;
                SelectObject(dc, old);
                DeleteObject(dib);
            }
            SelectObject(dc, old_font);
            DeleteObject(f);
        }
        DeleteDC(dc);
    }
    out
}

fn put(bm: &mut Bitmap, x: i32, y: i32, rgb: [u8; 3], a: u32) {
    if x >= 0 && y >= 0 {
        bm.over(x as usize, y as usize, rgb, a.min(255));
    }
}

/// `m` laid on `bm` with its corner at (x, y), in `rgb` at opacity `a`.
fn paint(bm: &mut Bitmap, m: &Mask, x: i32, y: i32, a: u32, rgb: [u8; 3]) {
    for j in 0..m.h {
        for i in 0..m.w {
            let c = u32::from(m.v[j * m.w + i]);
            if c > 0 {
                put(bm, x + i as i32, y + j as i32, rgb, (c * a + 127) / 255);
            }
        }
    }
}

fn hex(c: u32) -> [u8; 3] {
    [(c >> 16) as u8, (c >> 8) as u8, c as u8]
}

const INK: u32 = 0x3b2240;
const SOFT: u32 = 0x6b4a5a;
const RED: [u8; 3] = [0xd6, 0x26, 0x4f];
const BACKDROP: [u8; 3] = [0x1d, 0x14, 0x24];

/// Card units (the sketch's 1000 x 640) to pixels.
struct Pen<'a> {
    bm: &'a mut Bitmap,
    ox: f32,
    oy: f32,
    k: f32,
    /// The pixel box (x0, y0, x1, y1, exclusive) of every text drawn, for the layout test.
    boxes: Vec<[i32; 4]>,
}

impl Pen<'_> {
    fn x(&self, u: f32) -> f32 {
        self.ox + u * self.k
    }
    fn y(&self, v: f32) -> f32 {
        self.oy + v * self.k
    }

    /// Text with its baseline at (x, base), left-aligned or centred, shrunk to fit `max_w`.
    /// Returns the width drawn, in units.
    #[allow(clippy::too_many_arguments)]
    fn text(&mut self, font: Font, size: f32, s: &str, x: f32, base: f32, centre: bool, max_w: f32, rgb: [u8; 3]) -> f32 {
        // Shrunk until its inked width fits (font sizes round, so one scaling may not do).
        let (mut px, mut m) = (size * self.k, text(font, size * self.k, 0.0, s));
        for _ in 0..8 {
            let w = ink_width(&m) / self.k;
            if w <= max_w || w <= 0.0 {
                break;
            }
            px *= max_w / w * 0.98;
            m = text(font, px, 0.0, s);
        }
        let w = m.adv / self.k;
        let left = if centre { x - w / 2.0 } else { x };
        let (x0, y0) = (self.x(left).round() as i32 - 1, (self.y(base) - m.ascent).round() as i32);
        paint(self.bm, &m, x0, y0, 255, rgb);
        if let Some([a, b, c, d]) = ink_box(&m) {
            self.boxes.push([x0 + a, y0 + b, x0 + c, y0 + d]);
        }
        w
    }

    fn width(&self, font: Font, size: f32, s: &str) -> f32 {
        text(font, size * self.k, 0.0, s).adv / self.k
    }
}

/// The box (x0, y0, x1, y1, exclusive) of a mask's inked pixels.
fn ink_box(m: &Mask) -> Option<[i32; 4]> {
    let mut b: Option<[i32; 4]> = None;
    for y in 0..m.h {
        for x in 0..m.w {
            if m.v[y * m.w + x] > 0 {
                let (x, y) = (x as i32, y as i32);
                let r = b.get_or_insert([x, y, x + 1, y + 1]);
                *r = [r[0].min(x), r[1].min(y), r[2].max(x + 1), r[3].max(y + 1)];
            }
        }
    }
    b
}

/// From the pen position to the last inked pixel, in px (at least the advance).
fn ink_width(m: &Mask) -> f32 {
    ink_box(m).map_or(m.adv, |b| m.adv.max(b[2] as f32 - 1.0))
}

/// `s` split at `sep` into lines no wider than `max_w` units at `size`; a part too wide alone is
/// split word by word (after a space or a `/`).
fn wrap(pen: &Pen, font: Font, size: f32, s: &str, sep: &str, max_w: f32) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for part in s.split(sep) {
        if let Some(last) = lines.last_mut() {
            let joined = format!("{last}{sep}{part}");
            if pen.width(font, size, &joined) <= max_w {
                *last = joined;
                continue;
            }
        }
        if pen.width(font, size, part) <= max_w {
            lines.push(part.to_string());
            continue;
        }
        let mut fresh = true;
        for word in part.split_inclusive([' ', '/']) {
            match lines.last_mut() {
                Some(last) if !fresh && pen.width(font, size, format!("{last}{word}").trim_end()) <= max_w => last.push_str(word),
                _ => lines.push(word.to_string()),
            }
            fresh = false;
        }
        for line in lines.iter_mut() {
            line.truncate(line.trim_end().len());
        }
    }
    lines
}

/// `s` wrapped into at most `most` lines: at `size`, else at up to 20 % smaller, else the last
/// line keeps the rest (and is shrunk when drawn). Returns the lines and the size.
#[allow(clippy::too_many_arguments)]
fn fit(pen: &Pen, font: Font, size: f32, s: &str, sep: &str, max_w: f32, most: usize) -> (Vec<String>, f32) {
    let mut lines = Vec::new();
    for step in 0..5 {
        let at = size * (1.0 - 0.05 * step as f32);
        lines = wrap(pen, font, at, s, sep, max_w);
        if lines.len() <= most {
            return (lines, at);
        }
    }
    let rest = lines.split_off(most - 1).join(" ");
    lines.push(rest);
    (lines, size * 0.8)
}

fn card_scale(w: usize, h: usize) -> f32 {
    (w as f32 / 1060.0).min(h as f32 / 700.0)
}

/// The footer line under the card, and "Share line copied" under it when `copied`.
fn footer(bm: &mut Bitmap, s: &str, copied: bool) {
    let k = card_scale(bm.w, bm.h);
    let m = text(UI, 14.0 * k, 0.0, s);
    let lines = if copied { 2.0 } else { 1.0 };
    let y = (bm.h as f32 / 2.0 + 330.0 * k).min(bm.h as f32 - lines * m.h as f32 - 2.0);
    paint(bm, &m, ((bm.w as f32 - m.adv) / 2.0) as i32, y as i32, 255, [200, 186, 210]);
    if copied {
        let c = text(UI, 14.0 * k, 0.0, "Share line copied \u{2014} paste it with your card");
        paint(bm, &c, ((bm.w as f32 - c.adv) / 2.0) as i32, (y + m.h as f32) as i32, 255, [200, 186, 210]);
    }
}

/// Puts `s` on the Windows clipboard as CF_UNICODETEXT; false when any step fails.
unsafe fn copy_to_clipboard(owner: HWND, s: &str) -> bool {
    use windows_sys::Win32::Foundation::GlobalFree;
    use windows_sys::Win32::System::DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData};
    use windows_sys::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
    // In Win32_System_Ole; not worth that feature for one constant.
    const CF_UNICODETEXT: u32 = 13;
    let wide: Vec<u16> = s.encode_utf16().chain(Some(0)).collect();
    unsafe {
        let mem = GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2);
        if mem.is_null() {
            return false;
        }
        let p = GlobalLock(mem).cast::<u16>();
        if p.is_null() {
            GlobalFree(mem);
            return false;
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), p, wide.len());
        GlobalUnlock(mem);
        if OpenClipboard(owner) == 0 {
            GlobalFree(mem);
            return false;
        }
        // The clipboard owns the memory once SetClipboardData succeeds.
        let ok = EmptyClipboard() != 0 && !SetClipboardData(CF_UNICODETEXT, mem).is_null();
        CloseClipboard();
        if !ok {
            GlobalFree(mem);
        }
        ok
    }
}

static TEMPLATE_PX: LazyLock<Option<(usize, usize, Vec<u8>)>> = LazyLock::new(|| decode_png(TEMPLATE));

/// The certificate, opaque, `w` x `h` px: the template (scaled to fit, centred on a dark backdrop
/// when `framed`, else filling the bitmap) with the variable texts written over it.
fn render_card(c: &Card, w: usize, h: usize, framed: bool) -> Bitmap {
    render_card_boxes(c, w, h, framed).0
}

/// [`render_card`], with the pixel box of every text drawn.
fn render_card_boxes(c: &Card, w: usize, h: usize, framed: bool) -> (Bitmap, Vec<[i32; 4]>) {
    let mut bm = Bitmap::new(w, h);
    for p in bm.px.chunks_exact_mut(4) {
        p.copy_from_slice(&[BACKDROP[0], BACKDROP[1], BACKDROP[2], 255]);
    }
    let (k, ox, oy) = if framed {
        let k = card_scale(w, h);
        (k, (w as f32 - 1000.0 * k) / 2.0, (h as f32 - 640.0 * k) / 2.0 - 10.0 * k)
    } else {
        ((w as f32 / 1000.0).min(h as f32 / 640.0), 0.0, 0.0)
    };
    // The template, bilinear.
    if let Some((tw, th, px)) = TEMPLATE_PX.as_ref() {
        let (tw, th) = (*tw, *th);
        let (dw, dh) = ((1000.0 * k).round() as i32, (640.0 * k).round() as i32);
        let (sx, sy) = (tw as f32 / dw as f32, th as f32 / dh as f32);
        let texel = |x: i32, y: i32| -> [f32; 4] {
            let (x, y) = (x.clamp(0, tw as i32 - 1) as usize, y.clamp(0, th as i32 - 1) as usize);
            let p = &px[(y * tw + x) * 4..][..4];
            let a = f32::from(p[3]) / 255.0;
            [f32::from(p[0]) * a, f32::from(p[1]) * a, f32::from(p[2]) * a, f32::from(p[3])]
        };
        for j in 0..dh {
            for i in 0..dw {
                let (fx, fy) = ((i as f32 + 0.5) * sx - 0.5, (j as f32 + 0.5) * sy - 0.5);
                let (x0, y0) = (fx.floor(), fy.floor());
                let (ax, ay) = (fx - x0, fy - y0);
                let (xi, yi) = (x0 as i32, y0 as i32);
                let (p00, p10, p01, p11) = (texel(xi, yi), texel(xi + 1, yi), texel(xi, yi + 1), texel(xi + 1, yi + 1));
                let v: [f32; 4] = std::array::from_fn(|n| (p00[n] * (1.0 - ax) + p10[n] * ax) * (1.0 - ay) + (p01[n] * (1.0 - ax) + p11[n] * ax) * ay);
                if v[3] < 0.5 {
                    continue;
                }
                let rgb = [0, 1, 2].map(|n| (v[n] * 255.0 / v[3]).clamp(0.0, 255.0) as u8);
                put(&mut bm, ox.round() as i32 + i, oy.round() as i32 + j, rgb, v[3] as u32);
            }
        }
        // (v26.11.4) The template's fixed scene name (y 256..287) and "5 minutes at ..." line (318..344)
        // are covered with the background: the player's save may be anywhere. Each band takes its colours
        // from one row with no text (below the lower one: the palm's leaf crosses the rows above it).
        for (sample, rows) in [(254.0, 256.0..287.0), (344.0, 318.0..344.0)] {
            let ys = (sample * k * sy) as i32;
            for i in (90.0 * k) as i32..(420.0 * k) as i32 {
                let p = texel(((i as f32 + 0.5) * sx) as i32, ys);
                let rgb = [0, 1, 2].map(|n| (p[n] * 255.0 / p[3].max(1.0)).clamp(0.0, 255.0) as u8);
                for j in (rows.start * k) as i32..(rows.end * k) as i32 {
                    put(&mut bm, ox.round() as i32 + i, oy.round() as i32 + j, rgb, 255);
                }
            }
        }
    }
    let mut pen = Pen { bm: &mut bm, ox, oy, k, boxes: Vec::new() };
    let ink = hex(INK);
    // The player's note of where, else the bench's name: never a fixed scene name.
    let title = if c.place.is_empty() { format!("KLBF Lab Bench {}", id()) } else { c.place.clone() };
    pen.text(GEORGIA_BOLD, 26.0, &title, 255.0, 279.0, true, 370.0, ink);
    let save = if c.save.is_empty() { String::new() } else { format!("save {} \u{b7} ", c.save) };
    let save = if c.save_id.is_empty() { save } else { format!("{save}Save ID {} \u{b7} ", c.save_id) };
    pen.text(GEORGIA, 18.0, &format!("{save}{} in the world", target()), 255.0, 336.0, true, 370.0, ink);
    // Left: the date and how it ended.
    pen.text(GEORGIA, 18.0, &format!("{} \u{b7} {}", c.date, c.reason), 255.0, 394.0, true, 370.0, ink);
    // Postmark: serial and date at the bottom, inside the ring.
    pen.text(ARIAL, 11.0, &format!("{} \u{b7} {}", c.serial, c.date_short), 880.0, 176.0, true, 96.0, RED);
    // The band across the postmark's centre, -14 degrees, see-through.
    let kk = pen.k;
    let (bw, bh) = (196.0 * kk, 38.0 * kk);
    let mut word = text(ARIAL_BLACK, 22.0 * kk, 3.0 * kk, c.stamp.word());
    if word.adv > bw - 16.0 * kk {
        word = text(ARIAL_BLACK, 22.0 * kk * (bw - 16.0 * kk) / word.adv, 0.0, c.stamp.word());
    }
    let mut fill = Mask::new(bw as usize, bh as usize);
    fill.rect(0.0, 0.0, bw, bh);
    let mut edge = Mask::new(bw as usize, bh as usize);
    let t = 3.0 * kk;
    edge.rect(0.0, 0.0, bw, t);
    edge.rect(0.0, bh - t, bw, bh);
    edge.rect(0.0, 0.0, t, bh);
    edge.rect(bw - t, 0.0, bw, bh);
    let mut letters = Mask::new(bw as usize, bh as usize);
    letters.blit(&word, ((bw - word.adv) / 2.0) as i32 - 1, ((bh - word.h as f32) / 2.0) as i32);
    let side = (230.0 * kk) as usize;
    let (bx, by) = (pen.x(880.0) - side as f32 / 2.0, pen.y(120.0) - side as f32 / 2.0);
    for (m, rgb, alpha) in [(&fill, hex(0xfff6ee), 115), (&edge, c.stamp.colour(), 255), (&letters, c.stamp.colour(), 230)] {
        let mut turned = Mask::new(side, side);
        turned.blit_rotated(m, side as f32 / 2.0, side as f32 / 2.0, -14f32.to_radians());
        paint(pen.bm, &turned, bx as i32, by as i32, alpha, rgb);
    }
    // From: project and player.
    // From: project (up to 2 lines) and player, between the postmark and the big average.
    let (from, size) = fit(&pen, ARIAL_BOLD, 18.0, &c.from, " ", 360.0, 2);
    let top = if from.len() > 1 { 259.0 } else { 275.0 };
    for (i, line) in from.iter().enumerate() {
        pen.text(ARIAL_BOLD, size, line, 600.0, top + 17.0 * i as f32, false, 360.0, ink);
    }
    // The player stays above the rule under it (at 312).
    let save = if c.save.is_empty() { String::new() } else { format!(" \u{b7} save {}", c.save) };
    pen.text(ARIAL, 15.0, &format!("player: {}{save}", c.player), 600.0, 300.0, false, 360.0, ink);
    // The settings: a small block in the left panel, right of the stamp.
    // (27/11) Bottom-anchored (the peaks' line at 572), up to 2 lines for the experimental switches.
    let mut block: Vec<(String, f32)> = Vec::new();
    for line in c.set.lines() {
        let (parts, size) = if line.starts_with("exp: ") { fit(&pen, ARIAL, 13.0, &line, ", ", 290.0, 2) } else { (vec![line], 13.0) };
        let n = parts.len();
        block.extend(parts.into_iter().enumerate().map(|(i, p)| (if i + 1 < n { p + "," } else { p }, size)));
    }
    // (28/11) The memory trend's line last, above the peaks'.
    if !c.memory.is_empty() {
        block.push((c.memory.clone(), 13.0));
    }
    let top = 572.0 - 17.0 * block.len() as f32;
    for (i, (line, size)) in block.iter().enumerate() {
        pen.text(ARIAL, *size, line, 180.0, top + 17.0 * i as f32, false, 290.0, ink);
    }
    pen.text(ARIAL, 13.0, &c.used, 180.0, 572.0, false, 290.0, ink);
    // The average, big, and the four tiles.
    // (27/11) With frame generation the big figure is the frames shown, the real ones after "FPS
    // average": "34 FPS (base 17)". The tiles and the JSON stay the real ones.
    let fg = c.set.fg_fps(c.s.avg);
    pen.text(IMPACT, 64.0, &format!("{:.1}", if fg > 0.0 { fg } else { c.s.avg }), 535.0, 380.0, false, 135.0, ink);
    if fg > 0.0 {
        // (27/11, the owner) On the template's "average" baseline (at 377.3), at its size.
        pen.text(ARIAL, 15.0, &format!("(base {:.1})", c.s.avg), 748.0, 377.3, false, 200.0, ink);
    }
    // (27/11, the owner) With frame generation the tiles are the frames shown too, the real ones small under
    // them ("base 8.6"); the time at 12 fps or more stays real frames.
    let tiles = [c.s.median, c.s.low1, c.s.max];
    for (i, &real) in tiles.iter().enumerate() {
        let cx = 535.0 + 108.0 * i as f32 + 50.0;
        if fg > 0.0 {
            pen.text(IMPACT, 24.0, &format!("{:.1}", c.set.fg_fps(real)), cx, 425.0, true, 92.0, ink);
            pen.text(ARIAL, 11.0, &format!("base {real:.1}"), cx, 439.0, true, 92.0, hex(SOFT));
        } else {
            pen.text(IMPACT, 28.0, &format!("{real:.1}"), cx, 434.0, true, 92.0, ink);
        }
    }
    let cx = 535.0 + 108.0 * 3.0 + 50.0;
    if fg > 0.0 {
        pen.text(IMPACT, 24.0, &format!("{:.0} %", c.s.pct12), cx, 425.0, true, 92.0, ink);
        pen.text(ARIAL, 11.0, "real frames", cx, 439.0, true, 92.0, hex(SOFT));
    } else {
        pen.text(IMPACT, 28.0, &format!("{:.0} %", c.s.pct12), cx, 434.0, true, 92.0, ink);
    }
    // Freezes and duration; the machine in bold (wrapped, then shrunk, to fit); the share line.
    let blocked = if c.blocked > 0 { format!(" \u{b7} {} inputs blocked", c.blocked) } else { String::new() };
    pen.text(ARIAL, 14.0, &format!("freezes {} \u{b7} {} in the world{blocked}", c.s.freezes, mmss(c.elapsed)), 535.0, 484.0, false, 425.0, ink);
    let mut y = 484.0;
    let (machine, size) = fit(&pen, ARIAL_BOLD, 14.0, &c.sys.line(), " \u{b7} ", 425.0, 3);
    for line in &machine {
        y += 19.0;
        pen.text(ARIAL_BOLD, size, line, 535.0, y, false, 425.0, ink);
    }
    y += 14.0;
    let mut x = 535.0;
    while x < 960.0 {
        let (x0, y0, x1, y1) = (pen.x(x), pen.y(y - 0.5), pen.x((x + 3.0).min(960.0)), pen.y(y + 0.5).max(pen.y(y - 0.5) + 1.0));
        for py in y0.round() as i32..y1.round() as i32 {
            for px in x0.round() as i32..x1.round() as i32 {
                put(pen.bm, px, py, hex(0x7a5a6a), 255);
            }
        }
        x += 7.0;
    }
    y += 6.0;
    // The share line in what is left above the "Saved" line (3 lines when the machine took 2).
    let room = (((604.0 - y) / 15.0) as usize).clamp(1, 3);
    let (share, size) = fit(&pen, ARIAL, 12.0, &c.share, " | ", 425.0, room);
    for line in &share {
        y += 15.0;
        pen.text(ARIAL, size, line, 535.0, y, false, 425.0, hex(SOFT));
    }
    // Where the PNG went.
    pen.text(ARIAL, 11.0, &format!("Saved: {}", c.png_name), 500.0, 621.0, true, 940.0, hex(SOFT));
    let boxes = std::mem::take(&mut pen.boxes);
    (bm, boxes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_stay_out_of_the_source_tree() {
        assert!(outside_repo(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench-results")).is_err());
        assert!(outside_repo(&std::env::temp_dir().join("bench-results")).is_ok());
    }

    #[test]
    fn title_during_the_run() {
        assert_eq!(title_text(None), "KLBF Lab Bench | waiting for the world");
        assert_eq!(title_text(Some(Duration::from_secs(133))), "KLBF Lab Bench | Time 2:13 / 5:00");
        assert_eq!(title_text(Some(Duration::from_secs(400))), "KLBF Lab Bench | Time 5:00 / 5:00");
    }

    #[test]
    fn figures_and_verdict() {
        // 290 s at 60 fps with one 250 ms freeze in the middle.
        let mut ms = vec![1000.0 / 60.0; 17_400];
        ms.insert(8_700, 250.0);
        let s = summarize(&ms);
        assert_eq!(s.frames, 17_401);
        assert_eq!(s.freezes, 1);
        assert!((s.median - 60.0).abs() < 0.01);
        // Min and max: the slowest and fastest 1-second windows, not single frames.
        assert!(s.min > 40.0 && s.min < 50.0, "min {}", s.min);
        assert!((s.max - 60.0).abs() < 0.01, "max {}", s.max);
        // A run shorter than a window: both are the average.
        let short = summarize(&[10.0, 30.0]);
        assert!((short.max - 50.0).abs() < 0.01 && (short.min - 50.0).abs() < 0.01);
        // A 2 s stall is a window of its own at 0.5 fps.
        assert_eq!(window_fps(&[2000.0, 500.0]), vec![0.5]);
        assert!(s.pct12 > 99.0 && s.pct12 < 100.0);
        assert!(s.low1 < s.low5 && s.low5 <= s.avg);
        let full = Duration::from_secs(300);
        assert_eq!(verdict(false, full, &s, 0, false).0, Stamp::Certified);
        assert_eq!(verdict(true, Duration::from_secs(83), &s, 0, false).1, "PARTIAL 1:23 / 5:00 \u{2013} not comparable");
        assert_eq!(verdict(false, full, &s, 1000, false).0, Stamp::Invalid);
        assert_eq!(verdict(false, full, &s, 0, true).0, Stamp::Invalid);
        assert_eq!(summarize(&[]).frames, 0);
    }

    /// The canonical form and serial match Python's (`json.dumps(d, sort_keys=True,
    /// separators=(',', ':'), ensure_ascii=False)`, `hashlib.sha256`), worked out there.
    #[test]
    fn canonical_json_and_serial() {
        assert_eq!(
            sha256(b"abc").iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let doc = J::obj([
            ("b", J::S("\u{e9}\"\\\n\u{1}\u{8}".into())),
            ("a", J::A(vec![J::I(1), J::F(2.5), J::F(30.0), J::Null, J::B(true), J::F(0.1), J::F(1_234_567.891)])),
            ("c", J::obj([("z", J::F(-0.0)), ("y", J::F(16_000.0))])),
        ]);
        assert_eq!(doc.canonical(), r#"{"a":[1,2.5,30.0,null,true,0.1,1234567.89],"b":"é\"\\\n\u0001\b","c":{"y":16000.0,"z":0.0}}"#);
        assert_eq!(serial(&doc), "6797e740");
    }

    /// Series X's FSR 4.1.2 in quality at 2560x1440, with frame generation, on a 2560x1440 screen.
    fn sample_shown() -> Shown {
        Shown { output: [2560, 1440], render: [1706, 960], upscaler: Upscaler::Fsr, fsr: "4.1.2".into(), fg: true, screen: [2560, 1440], ..Default::default() }
    }

    /// (Prometheus) DLSS Quality at 2560x1440 with DLSS frame generation x2, as [`crate::klbf_tree::tests::sample_ours`].
    fn dlss_shown() -> Shown {
        Shown { upscaler: Upscaler::Dlss, fsr: String::new(), fg_x: 2, fg_brand: "DLSS-G", ..sample_shown() }
    }

    #[test]
    fn resolution_labels() {
        let fsr = sample_shown();
        assert_eq!(fsr.label(), "FSR 4 Quality 960p \u{2192} 1440p");
        assert_eq!(fsr.preset(), Some("Quality"));
        let at = |render: [u32; 2], output: [u32; 2]| Shown { render, output, ..sample_shown() }.label();
        assert_eq!(at([2560, 1440], [2560, 1440]), "FSR 4 Native AA 1440p");
        assert_eq!(at([1505, 847], [2560, 1440]), "FSR 4 Balanced 847p \u{2192} 1440p");
        assert_eq!(at([1920, 1080], [3840, 2160]), "FSR 4 Performance 1080p \u{2192} 4K");
        assert_eq!(at([1280, 720], [3840, 2160]), "FSR 4 Ultra Performance 720p \u{2192} 4K");
        assert_eq!(at([2000, 1000], [3840, 2160]), "FSR 4 1000p \u{2192} 4K", "no preset at 2.16x");
        // Outside RDNA 4 the DLL picks FSR 3.1 (its provider version, 27/11)
        assert_eq!(Shown { fsr: "3.1.6".into(), ..sample_shown() }.label(), "FSR 3.1 Quality 960p \u{2192} 1440p");
        assert_eq!(Shown { fsr: String::new(), render: [0; 2], ..sample_shown() }.label(), "FSR 1440p");
        // (Prometheus) The title's FidelityFX, no version known; DLSS and DLAA.
        assert_eq!(Shown { fsr: String::new(), ..sample_shown() }.label(), "FSR Quality 960p \u{2192} 1440p");
        assert_eq!(dlss_shown().label(), "DLSS Quality 960p \u{2192} 1440p");
        assert_eq!(dlss_shown().preset(), Some("Quality"));
        assert_eq!(Shown { render: [2560, 1440], ..dlss_shown() }.label(), "DLAA 1440p");
        assert_eq!(Shown { render: [1280, 720], output: [3840, 2160], ..dlss_shown() }.label(), "DLSS Ultra Performance 720p \u{2192} 4K");
        assert_eq!(Shown { upscaler: Upscaler::Title, render: [2560, 1440], output: [3840, 2160], ..sample_shown() }.label(), "Title upscaler 1440p \u{2192} 4K");
        assert_eq!(Shown { upscaler: Upscaler::Title, render: [0; 2], output: [3840, 2160], ..sample_shown() }.label(), "Title upscaler 4K");
        assert_eq!(Shown { upscaler: Upscaler::Native, ..sample_shown() }.label(), "Native 1440p");
        assert_eq!(Shown { upscaler: Upscaler::Native, ..sample_shown() }.preset(), None);
        assert_eq!(Shown::default().label(), "", "nothing presented yet");
        assert_eq!(fsr.extras(), "frame generation x2 \u{b7} screen 2560x1440");
        assert_eq!(Shown::default().extras(), "frame generation off");
        assert_eq!(sample_shown().extras(), "frame generation x2 \u{b7} screen 2560x1440");
        assert_eq!(Shown { screen: [0; 2], ..sample_shown() }.extras(), "frame generation x2");
        assert_eq!(Shown { fg_x: 3, ..dlss_shown() }.fg_line(), "frame generation DLSS-G x3");
    }

    /// (Prometheus) What scales the picture and from what size, for each way this tree runs.
    #[test]
    fn scaled_sizes() {
        use crate::klbf_tree::{Ours, Up};
        let dlss = crate::klbf_tree::tests::sample_ours();
        let (x4, q) = ([3840, 2160], [2560, 1440]);
        assert_eq!(scaled(&dlss, q, "X"), (Upscaler::Dlss, [1706, 960], q), "DLSS's own sizes");
        assert_eq!(scaled(&Ours { render: [0; 2], upscaled: [0; 2], ..dlss.clone() }, q, "X"), (Upscaler::Dlss, [1706, 960], q), "no upscale seen: the mode's scale");
        let fsr = Ours { up: Up::Fsr, scale: 0.5, ..Ours::default() };
        assert_eq!(scaled(&fsr, x4, "X"), (Upscaler::Fsr, [1920, 1080], x4));
        let none = Ours::default();
        assert_eq!(scaled(&Ours { native_1440p: true, ..none.clone() }, q, "X"), (Upscaler::Native, q, q));
        assert_eq!(scaled(&Ours { native_1440p: true, render_1080p: true, ..none.clone() }, q, "X"), (Upscaler::Title, [1920, 1080], q));
        assert_eq!(scaled(&none, x4, "X"), (Upscaler::Title, [2560, 1440], x4), "Series X stock: the temporal pass from 1440p");
        assert_eq!(scaled(&none, x4, "S"), (Upscaler::Title, [0; 2], x4));
    }

    #[test]
    fn card_settings_lines() {
        let mut set = sample_card().set;
        set.profile = "X";
        let lines = set.lines();
        assert_eq!(lines[0], "Profile X \u{b7} FSR 4 Quality 960p \u{2192} 1440p");
        assert_eq!(lines[1], "frame generation x2 \u{b7} screen 2560x1440");
        set.shown = Shown::default();
        assert_eq!(set.lines()[0], "Profile X \u{b7} FSR", "before the first present: the upscaler alone");
        assert!(sample_card().set.line().starts_with("Profile S \u{b7} FSR 4 Quality 960p \u{2192} 1440p \u{b7} frame generation x2 \u{b7} screen 2560x1440 \u{b7} "));
    }

    #[test]
    fn card_memory_as_sold() {
        const GB: f64 = 1024.0 * 1024.0 * 1024.0;
        assert_eq!(marketed_gb(15.92 * GB), 16);
        assert_eq!(marketed_gb(11.98 * GB), 12);
        assert_eq!(marketed_gb(7.98 * GB), 8);
        assert_eq!(marketed_gb(0.0), 0);
    }

    #[test]
    fn cpu_shares() {
        // 4 s of processor time over 2 s of wall clock on 8 cores = 25 %; a thread busy 1.8 s of 2 s = 90 % of one core.
        assert_eq!(cpu_pct(4_000_000, 2_000_000, 8.0), 25.0);
        assert_eq!(cpu_pct(1_800_000, 2_000_000, 1.0), 90.0);
        assert_eq!(cpu_pct(5, 0, 8.0), 0.0);
    }

    #[test]
    fn frames_shown_with_frame_generation() {
        assert_eq!(fg_fps(false, 30.0, 61.0, 0), 0.0);
        assert_eq!(fg_fps(true, 30.0, 30.0, 0), 0.0, "no generated frames yet: no (base N)");
        assert_eq!(fg_fps(true, 30.0, 58.0, 0), 58.0);
        assert_eq!(fg_fps(true, 14.0, 0.0, 4), 56.0, "no count: the multiplier");
        let mut set = sample_card().set;
        assert_eq!(set.fg_fps(30.0), 60.0, "no measured ratio: x2");
        set.fg_ratio = 1.9;
        assert!((set.fg_fps(30.0) - 57.0).abs() < 1e-9);
        assert_eq!(fg_name("DLSS-G", 3), "DLSS-G x3");
        assert_eq!(fg_name("FSR 3", 0), "FSR 3 x2");
        assert_eq!(fg_name("", 2), "");
    }

    #[test]
    fn presets() {
        assert_eq!(preset(847, 1440), Some("Balanced"));
        assert_eq!(preset(1440, 1440), Some("Native AA"));
        assert_eq!(preset(1000, 2160), None);
    }

    /// The certified sample run of the fixture below.
    fn sample_card() -> Card {
        let s = Summary {
            frames: 18_000,
            avg: 60.0,
            median: 60.0,
            low1: 58.5,
            low5: 59.2,
            min: 57.3,
            max: 61.2,
            pct12: 100.0,
            freezes: 0,
            longest_ms: 17.45,
        };
        Card {
            stamp: Stamp::Certified,
            reason: "5:00 complete \u{b7} no input".into(),
            serial: String::new(),
            date: String::new(),
            date_short: String::new(),
            date_iso: "2026-11-26T21:04:05".into(),
            elapsed: RUN,
            s,
            sys: Sys {
                gpu: "AMD Radeon RX 9070 XT".into(),
                vram_gb: 15.92,
                cpu: "AMD Ryzen 7 7800X3D 8-Core Processor".into(),
                ram_gb: 31.9,
                os: "Windows 11 24H2".into(),
            },
            set: Settings {
                profile: "S",
                upscaler: "FSR",
                texture_max_dim: 1024,
                skipped: 12,
                denied: 0,
                draws_per_frame: 4321.5,
                dropped_pct: 0.25,
                counted: false,
                shown: sample_shown(),
                fg_ratio: 0.0,
                fg_name: String::new(),
                ours: None,
            },
            from: String::new(),
            player: "anonymous".into(),
            save: String::new(),
            place: String::new(),
            save_id: String::new(),
            blocked: 0,
            used: String::new(),
            memory: String::new(),
            version: String::new(),
            cpu: None,
            gpu_busy: None,
            share: String::new(),
            file_stem: String::new(),
            png_name: String::new(),
        }
    }

    /// (Prometheus) The sample run as this tree writes it: Series X, DLSS Quality with DLSS-G x2, ray tracing on
    /// the card, drop counts counted, no texture cap.
    fn our_card() -> Card {
        let mut card = sample_card();
        let o = crate::klbf_tree::tests::sample_ours();
        card.set.profile = "X";
        card.set.upscaler = o.up.name();
        card.set.texture_max_dim = 0;
        card.set.dropped_pct = 1.5;
        card.set.counted = true;
        card.set.shown = dlss_shown();
        card.set.fg_name = fg_name(o.fg_brand, o.fg_x);
        card.set.ours = Some(o);
        card
    }

    /// Very long hardware, project and player names stay inside their panel: every text's inked
    /// pixels lie in the left (15..495) or right (505..985) panel, 15..625 high; only the
    /// centred "Saved" line at the bottom crosses the divider.
    #[test]
    fn long_names_stay_inside_their_panel() {
        use crate::klbf_tree::{Ours, Rays, Up};
        let mut card = sample_card();
        card.sys = Sys {
            gpu: "NVIDIA GeForce RTX 5080 Laptop GPU".into(),
            vram_gb: 16.0,
            cpu: "AMD Ryzen 9 7950X3D 16-Core Processor".into(),
            ram_gb: 64.0,
            os: "Windows 10 Enterprise LTSC 21H2".into(),
        };
        card.from = "a-rather-long-organisation-name/an-extremely-long-repository-name @ 0123456789ab (declared)".into();
        card.player = "a-very-long-github-login-name-xx".into();
        card.serial = "3b8db536".into();
        card.share = "[KLBF Lab Bench BM-v1] a-rather-long-organisation-name/an-extremely-long-repository-name@0123456789ab | RTX 5080 Laptop GPU | Ryzen 9 7950X3D 16-Core Processor | avg 60.0 fps, 1% low 58.5 | CERTIFIED | 3b8db536".into();
        card.png_name = "bench-results\\KLBF-Bench-BM-v1-20261126-2104-3b8db536.png".into();
        card.set.draws_per_frame = 123_456.0;
        card.set.skipped = 12_345;
        card.memory = "Memory: growing +123 MB/min".into();
        // (Prometheus) This tree's longest lines.
        let held = crate::klbf_tree::Held { blas: 123_456, tlas: 999, bytes: 2047 << 20, contexts: 16, valid: 0 };
        let longest =
            Ours { rays: Rays::Emulated, hwrt: true, mirror: true, held: Some(held), up: Up::Fsr, dlss_asked: true, fg_brand: "DLSS-G", fg_x: 4, ..Ours::default() };
        for (gpu, ours, counted) in [
            ("NVIDIA GeForce RTX 5080 Laptop GPU", None, false),
            ("AVeryLongGpuNameWithoutAnySpacesAtAllThatCannotBeWrappedWordByWordAnywhere", None, true),
            ("NVIDIA GeForce RTX 5080 Laptop GPU", Some(longest.clone()), true),
            ("AVeryLongGpuNameWithoutAnySpacesAtAllThatCannotBeWrappedWordByWordAnywhere", Some(longest.clone()), false),
        ] {
            card.sys.gpu = gpu.into();
            card.set.ours = ours;
            card.set.counted = counted;
            card.set.fg_ratio = 1.97;
            let (w, h) = (1280, 820);
            let (_, boxes) = render_card_boxes(&card, w, h, false);
            let k = (w as f32 / 1000.0).min(h as f32 / 640.0);
            let u = |px: i32| px as f32 / k;
            assert!(boxes.len() > 10);
            for [x0, y0, x1, y1] in boxes {
                let (x0, y0, x1, y1) = (u(x0), u(y0), u(x1), u(y1));
                let rows = y0 >= 15.0 && y1 <= 625.0;
                let left = x0 >= 15.0 && x1 <= 495.0;
                let right = x0 >= 505.0 && x1 <= 985.0;
                let saved = y0 > 600.0 && x0 >= 15.0 && x1 <= 985.0;
                assert!(rows && (left || right || saved), "text at ({x0:.0}, {y0:.0})-({x1:.0}, {y1:.0}) leaves its panel ({gpu})");
            }
        }
    }

    /// Writes the card of the sample run as this tree writes it to `KLBF_CARD_PREVIEW` (a .png path), else
    /// `klbf-bench-card-sample.png` in the temp folder, to look at it.
    #[test]
    fn card_preview() {
        let mut card = our_card();
        card.serial = "3b8db536".into();
        card.from = "prometheus @ abc1234 (declared)".into();
        card.share = share_line(&card, "prometheus@abc1234");
        card.png_name = "bench-results/KLBF-Bench-BM-v1-20261126-2104-3b8db536.png".into();
        card.date = "26 Nov 2026 21:04".into();
        card.used = "peak RAM 18.5 GB · peak VRAM 12.2 / 16 GB".into();
        card.memory = "Memory: steady".into();
        card.date_short = "26.11.26".into();
        card.set.draws_per_frame = 8731.0;
        let out = std::env::var("KLBF_CARD_PREVIEW")
            .unwrap_or_else(|_| std::env::temp_dir().join("klbf-bench-card-sample.png").to_string_lossy().into_owned());
        std::fs::write(&out, render_png(&card)).unwrap();
        // And with long names and this tree's longest lines, next to it.
        card.sys.gpu = "NVIDIA GeForce RTX 5080 Laptop GPU".into();
        card.sys.cpu = "AMD Ryzen 9 7950X3D 16-Core Processor".into();
        card.sys.os = "Windows 10 Enterprise LTSC 21H2".into();
        if let Some(o) = &mut card.set.ours {
            (o.rays, o.up, o.fg_x) = (crate::klbf_tree::Rays::Emulated, crate::klbf_tree::Up::Fsr, 4);
        }
        card.set.counted = false;
        std::fs::write(out.replace(".png", "-long.png"), render_png(&card)).unwrap();
    }

    /// A result the game writes, byte for byte the fixture `tools/bench-check.py` accepts
    /// (`python -I tools/bench-check.py crates/victory-gpu/tests/fixtures/KLBF-Bench-BM-v1-d46a5583.json`).
    #[test]
    fn result_matches_the_checker_fixture() {
        let card = sample_card();
        let extra = Extra { black: 0, fade: 0, removed: false, compiled: [3, 7], vram: (9000 << 20, 15000 << 20), ram: 12345 << 20, peaks: (13000 << 20, 9500 << 20), why: "5:00 reached", growth: None, first_last: None };
        let mut doc = result_json(&card, &extra, &[60.0, 57.3, 61.2]);
        let J::O(m) = &mut doc else { unreachable!() };
        // The build's own project and commit, replaced by the fixture's.
        m.insert("project", J::S("PastiiJay/klbf-lab".into()));
        m.insert("project_source", J::S("git".into()));
        m.insert("sha", J::S("abc1234".into()));
        let id = serial(&doc);
        assert_eq!(id, "d46a5583");
        let share = format!("[KLBF Lab Bench BM-v1] PastiiJay/klbf-lab@abc1234 | RX 9070 XT | Ryzen 7 7800X3D | avg 60.0 fps, 1% low 58.5 | CERTIFIED | {id}");
        let J::O(m) = &mut doc else { unreachable!() };
        m.insert("serial", J::S(id));
        m.insert("share", J::S(share));
        if let Ok(out) = std::env::var("KLBF_FIXTURE_WRITE") {
            std::fs::write(out, doc.canonical()).unwrap();
        }
        assert_eq!(doc.canonical(), include_str!("../tests/fixtures/KLBF-Bench-BM-v1-d46a5583.json"));
    }

    fn running(lit: bool) -> Run {
        Run { phase: Phase::Running, last: None, ms: Vec::new(), black: 0, lit, fade: 0, dark: None, base: [0; 4] }
    }

    /// (#124, a player's run) Lit, a fade to black 21 s in (levels 226 -> 5), 54 black frames at ~6.6 fps,
    /// lit again: left out of the black frames, the run stays CERTIFIED.
    #[test]
    fn a_fade_after_lit_frames_is_left_out() {
        let t0 = Instant::now();
        let at = |f: u64| t0 + Duration::from_millis(f * 150);
        let fading = [226, 221, 213, 203, 182, 159, 133, 102, 72, 43, 21, 5];
        let mut r = running(false);
        // The opening black, before the first lit frame: not counted.
        for f in 0..20 {
            r.frame(true, at(f), Vec::new);
        }
        for f in 20..140 {
            r.frame(false, at(f), Vec::new);
        }
        for f in 140..194 {
            r.frame(true, at(f), || fading.to_vec());
        }
        for f in 194..1980 {
            r.frame(false, at(f), Vec::new);
        }
        assert_eq!((r.black_frames(), r.fade), (0, 54));
        let s = summarize(&[1000.0 / 6.6; 1980]);
        assert_eq!(verdict(false, Duration::from_secs(300), &s, r.black_frames(), false).0, Stamp::Certified);
        // A drop at once (the opening's 44, 44, 44, 0) is not a fade.
        assert!(!faded_out(&[44, 44, 44, 44, 0]));
        assert!(faded_out(&[72, 43, 21, 5]));
        assert!(!faded_out(&[21, 5]));
    }

    /// Black that lasts past `FADE_MAX`, never comes back, or drops at once still invalidates.
    #[test]
    fn a_long_or_sudden_black_still_invalidates() {
        let t0 = Instant::now();
        let at = |f: u64| t0 + Duration::from_millis(f * 150);
        let fading = [102, 72, 43, 21, 5];
        let s = summarize(&[150.0; 2000]);
        let full = Duration::from_secs(300);
        // Faded out, then 200 black frames (30 s) before lit again.
        let mut r = running(true);
        for f in 0..200 {
            r.frame(true, at(f), || fading.to_vec());
        }
        r.frame(false, at(200), Vec::new);
        assert_eq!((r.black_frames(), r.fade), (200, 0));
        assert_eq!(verdict(false, full, &s, r.black_frames(), false).0, Stamp::Invalid);
        // Faded out and never lit again: black to the end.
        let mut r = running(true);
        for f in 0..54 {
            r.frame(true, at(f), || fading.to_vec());
        }
        assert_eq!((r.black_frames(), r.fade), (54, 0));
        assert_eq!(verdict(false, full, &s, r.black_frames(), false).0, Stamp::Invalid);
        // A sudden drop for 54 frames, lit again soon: counted.
        let mut r = running(true);
        for f in 0..54 {
            r.frame(true, at(f), || vec![44, 44, 44, 44, 0]);
        }
        r.frame(false, at(54), Vec::new);
        assert_eq!((r.black_frames(), r.fade), (54, 0));
        assert_eq!(verdict(false, full, &s, r.black_frames(), false).0, Stamp::Invalid);
        // (Prometheus) Without the probe's levels (release builds) no black stretch is a fade: as 9d3ddf4f8 counted.
        let mut r = running(true);
        for f in 0..54 {
            r.frame(true, at(f), Vec::new);
        }
        r.frame(false, at(54), Vec::new);
        assert_eq!((r.black_frames(), r.fade), (54, 0));
    }

    /// (Prometheus, in place of klbf-lab's launcher settings) The card, the text's settings line, the share line
    /// and the result say the run's ray tracing, upscalers, frame generation and drop counts.
    #[test]
    fn the_card_says_how_it_was_run() {
        let mut card = our_card();
        assert_eq!(
            card.set.lines(),
            [
                "Profile X \u{b7} DLSS Quality 960p \u{2192} 1440p",
                "DLSS on \u{b7} FSR off \u{b7} frame generation DLSS-G x2",
                "ray tracing: hardware",
                "HWRT mirror: 812 BLAS \u{b7} 3 TLAS \u{b7} 1.2 GB \u{b7} contexts 2 valid of 4",
                "texture cap: none",
                "4322 draws/frame \u{b7} 1.5 % dropped",
                "pipelines: 12 skipped \u{b7} 0 denied",
            ]
        );
        assert_eq!(
            card.set.line(),
            "Profile X \u{b7} DLSS Quality 960p \u{2192} 1440p \u{b7} DLSS on \u{b7} FSR off \u{b7} frame generation DLSS-G x2 \u{b7} ray tracing: hardware \u{b7} HWRT mirror: 812 BLAS \u{b7} 3 TLAS \u{b7} 1.2 GB \u{b7} contexts 2 valid of 4 \u{b7} texture cap: none \u{b7} 4322 draws/frame \u{b7} 1.5 % dropped \u{b7} 12 skipped \u{b7} 0 denied"
        );
        card.serial = "3b8db536".into();
        assert_eq!(
            share_line(&card, "prometheus@abc1234"),
            "[KLBF Lab Bench BM-v1] prometheus@abc1234 | Radeon RX 9070 XT | Ryzen 7 7800X3D | Profile X, DLSS Quality 960p \u{2192} 1440p, FG DLSS-G x2, RT HW | avg 120.0 FPS (base 60.0), 1% low 117.0 (base 58.5) | CERTIFIED | 3b8db536"
        );
        // The result: klbf-lab's fields with this tree's values, and this tree's as new fields only.
        let extra = Extra { black: 0, fade: 0, removed: false, compiled: [3, 7], vram: (9000 << 20, 15000 << 20), ram: 12345 << 20, peaks: (13000 << 20, 9500 << 20), why: "5:00 reached", growth: None, first_last: None };
        let J::O(old) = result_json(&sample_card(), &extra, &[60.0]) else { unreachable!() };
        let J::O(new) = result_json(&card, &extra, &[60.0]) else { unreachable!() };
        assert_eq!(new.len(), old.len() + 1, "fps_shown");
        assert_eq!(new.get("fps_shown").map(J::canonical).as_deref(), Some(r#"{"avg":120.0,"low_1pct":117.0,"low_5pct":118.4,"max":122.4,"median":120.0,"min":114.6}"#));
        let (Some(J::O(st)), Some(J::O(st_old))) = (new.get("settings"), old.get("settings")) else { unreachable!() };
        assert_eq!(st.len(), st_old.len() + 13, "twelve of this tree's and frame_generation_name");
        let field = |k: &str| st.get(k).map(J::canonical).unwrap_or_default();
        for (k, v) in [
            ("ray_tracing", "true"),
            ("ray_tracing_mode", "\"hardware\""),
            ("hwrt_asked", "true"),
            ("hwrt_context_pct", "100.0"),
            ("hwrt_mirror_end", r#"{"blas":812,"contexts":4,"contexts_valid":2,"mb":1229,"tlas":3}"#),
            ("hwrt_mirror_peak", r#"{"blas":812,"contexts":4,"contexts_valid":2,"mb":1229,"tlas":3}"#),
            ("dlss", "true"),
            ("dlss_asked", "true"),
            ("fsr", "false"),
            ("frame_generation", "true"),
            ("frame_generation_kind", "\"DLSS-G\""),
            ("frame_generation_name", "\"DLSS-G x2\""),
            ("frame_generation_on_pct", "100.0"),
            ("tree_counts", "true"),
            ("upscaler", "\"DLSS\""),
            ("upscaler_kind", "\"dlss\""),
            ("upscaler_preset", "\"Quality\""),
            ("upscaler_version", "null"),
            ("resolution", "\"DLSS Quality 960p \u{2192} 1440p\""),
            ("texture_max_dim", "null"),
            ("pipelines_skipped", "12"),
            ("dropped_draws_pct", "1.5"),
        ] {
            assert_eq!(field(k), v, "{k}");
        }
        // Rays told to miss, the title's own upscaler, no frame generation, the drops not counted.
        let o = crate::klbf_tree::Ours { rays: crate::klbf_tree::Rays::Miss, ..crate::klbf_tree::Ours::default() };
        card.set.upscaler = o.up.name();
        card.set.shown = Shown { upscaler: Upscaler::Title, render: [2560, 1440], output: [3840, 2160], fg: false, fg_x: 0, fg_brand: "", ..dlss_shown() };
        card.set.fg_name = String::new();
        card.set.ours = Some(o);
        card.set.counted = false;
        assert_eq!(
            card.set.lines(),
            [
                "Profile X \u{b7} Title upscaler 1440p \u{2192} 4K",
                "DLSS off \u{b7} FSR off \u{b7} frame generation off",
                "ray tracing: off (rays miss)",
                "4322 draws/frame \u{b7} dropped: not measured",
                "texture cap: none \u{b7} skipped / denied: not measured",
            ]
        );
        assert!(share_line(&card, "prometheus@abc1234").contains("| Profile X, Title upscaler 1440p \u{2192} 4K, FG off, RT off | avg 60.0 fps, 1% low 58.5 |"));
        let J::O(m) = result_json(&card, &extra, &[60.0]) else { unreachable!() };
        let Some(J::O(st)) = m.get("settings") else { unreachable!() };
        assert_eq!(st.get("ray_tracing_mode").map(J::canonical).as_deref(), Some("\"off (rays miss)\""));
        assert_eq!(st.get("hwrt_context_pct").map(J::canonical).as_deref(), Some("null"));
        assert_eq!(st.get("hwrt_mirror_end").map(J::canonical).as_deref(), Some("null"));
        assert_eq!(st.get("frame_generation_kind").map(J::canonical).as_deref(), Some("null"));
        assert_eq!(st.get("upscaler").map(J::canonical).as_deref(), Some("\"none\""));
        assert!(!m.contains_key("fps_shown"));
    }

    /// (28/11) The memory trend's fields, only when known; the first vs last minute's fps.
    #[test]
    fn memory_trend_fields() {
        let ms = [vec![10.0; 6000], vec![20.0; 3000]].concat();
        assert_eq!(first_last_minute_fps(&ms), Some((100.0, 50.0)));
        assert_eq!(first_last_minute_fps(&ms[..6000]), None);
        let growth = Some(crate::memtrend::Growth { ram: Some(62.5), vram: None, span: 4.0 });
        let extra = Extra { black: 0, fade: 0, removed: false, compiled: [3, 7], vram: (0, 0), ram: 0, peaks: (0, 0), why: "5:00 reached", growth, first_last: Some((100.0, 50.0)) };
        let J::O(m) = result_json(&sample_card(), &extra, &[]) else { unreachable!() };
        assert_eq!(m.get("ram_growth_mb_per_min").map(J::canonical).as_deref(), Some("62.5"));
        assert!(!m.contains_key("vram_growth_mb_per_min"));
        assert_eq!(m.get("fps_first_minute_vs_last_minute").map(J::canonical).as_deref(), Some(r#"{"first":100.0,"last":50.0}"#));
    }

    #[test]
    fn bench_save_only_when_named() {
        let mut card = sample_card();
        let extra = Extra { black: 0, fade: 0, removed: false, compiled: [3, 7], vram: (9000 << 20, 15000 << 20), ram: 12345 << 20, peaks: (13000 << 20, 9500 << 20), why: "5:00 reached", growth: None, first_last: None };
        let J::O(plain) = result_json(&card, &extra, &[60.0]) else { unreachable!() };
        assert!(!plain.contains_key("bench_save"));
        card.save = save_number("#2 Night at home");
        assert_eq!(place_note("  city driving | at night\u{7}  "), "city driving  at night");
        assert_eq!(place_note(&"x".repeat(60)).len(), 40);
        card.place = "countryside".into();
        let J::O(m) = result_json(&card, &extra, &[]) else { unreachable!() };
        assert_eq!(m.get("where").map(J::canonical).as_deref(), Some("\"countryside\""));
        card.place = String::new();
        assert_eq!(save_id_of(" 1A2B3C4D "), "1a2b3c4d");
        assert_eq!(save_id_of("C:\\saves\\0"), "");
        card.save_id = "1a2b3c4d".into();
        let J::O(m) = result_json(&card, &extra, &[]) else { unreachable!() };
        assert_eq!(m.get("save_id").map(J::canonical).as_deref(), Some("\"1a2b3c4d\""));
        card.save_id = String::new();
        let J::O(named) = result_json(&card, &extra, &[60.0]) else { unreachable!() };
        assert_eq!(named.get("bench_save").map(J::canonical).as_deref(), Some("\"#2\""), "the number only, never the in-game name");
        assert_eq!(save_number("Autosave (Auto) Night at home"), "Autosave");
        assert_eq!(save_number("Night at home"), "");
        assert_eq!(save_number("#12345"), "");
        assert_eq!(named.len(), plain.len() + 1);
    }

    /// (29/11) The share line says how the run was set and stays within 300 characters; its end is the
    /// checker's ("| CERTIFIED | serial | where: … | save ID …").
    #[test]
    fn share_line_settings_and_length() {
        assert_eq!(version_of(" v26.11.11 "), "v26.11.11");
        assert_eq!(version_of("C:\\KLBF\\VERSION"), "");
        let mut card = sample_card();
        card.serial = "3b8db536".into();
        card.version = "v26.11.11".into();
        card.set.fg_name = "FSR 4 x2".into();
        card.cpu = Some([23.4, 61.2]);
        card.gpu_busy = Some(97.4);
        let from = "prometheus@abc1234";
        assert_eq!(
            share_line(&card, from),
            "[KLBF Lab Bench BM-v1] v26.11.11 prometheus@abc1234 | Radeon RX 9070 XT | Ryzen 7 7800X3D | Profile S, FSR 4 Quality 960p \u{2192} 1440p, FG FSR 4 x2 | avg 120.0 FPS (base 60.0), 1% low 117.0 (base 58.5) | CPU thread 61%, GPU 97% | CERTIFIED | 3b8db536"
        );
        let J::O(m) = result_json(&card, &Extra { black: 0, fade: 0, removed: false, compiled: [0, 0], vram: (0, 0), ram: 0, peaks: (0, 0), why: "5:00 reached", growth: None, first_last: None }, &[]) else { unreachable!() };
        assert_eq!(m.get("version").map(J::canonical).as_deref(), Some("\"v26.11.11\""));
        assert_eq!(m.get("cpu_busiest_thread_pct").map(J::canonical).as_deref(), Some("61.2"));
        assert_eq!(m.get("gpu_busy_pct").map(J::canonical).as_deref(), Some("97.4"));
        // The longest: a long card name, frame generation, ray tracing (this tree's), a 40-character note and a save ID
        card.sys.gpu = "NVIDIA GeForce RTX 5080 Laptop GPU".into();
        card.sys.cpu = "AMD Ryzen 9 7950X3D 16-Core Processor".into();
        card.set.profile = "X";
        card.set.shown.render = [1280, 720];
        card.set.shown.output = [3840, 2160];
        card.set.ours = Some(crate::klbf_tree::tests::sample_ours());
        card.cpu = Some([100.0, 100.0]);
        card.place = "x".repeat(40);
        card.save_id = "1a2b3c4d".into();
        card.place = fit_place(&card, from);
        let line = share_line(&card, from);
        assert!(line.chars().count() <= SHARE_MAX, "{} characters: {line}", line.chars().count());
        assert!(line.contains(", FG FSR 4 x2, RT HW | "), "{line}");
        assert!(line.ends_with(&format!("| CERTIFIED | 3b8db536 | where: {} | save ID 1a2b3c4d", card.place)), "{line}");
        assert!(!card.place.is_empty() && card.place.len() < 40, "the note cut, not dropped: {line}");
    }

    #[test]
    fn png_round_trip_and_template() {
        let rgb: Vec<u8> = (0..5 * 3 * 3).map(|i| (i * 37 % 251) as u8).collect();
        let png = encode_png(5, 3, &rgb);
        let (w, h, px) = decode_png(&png).expect("decodes");
        assert_eq!((w, h), (5, 3));
        let back: Vec<u8> = px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(back, rgb);
        let (w, h, _) = decode_png(TEMPLATE).expect("template decodes");
        assert_eq!((w, h), (1280, 820));
    }
}
