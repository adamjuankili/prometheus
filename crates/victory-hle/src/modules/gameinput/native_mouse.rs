//! The mouse for keyboard and mouse play (`VICTORY_KBM`, `VICTORY_NATIVE_KBM`): taken only by a
//! click in the title's window, raw motion as the right stick (frame-locked look), and in native
//! mode the title's context: menu steps, map pan and zoom, a held stick in the radial wheels.
//!
//! Ported from SmokinDoinks v1 (`crates/victory-hle/src/modules/gameinput/native_mouse.rs`,
//! GPL-3.0-or-later). Changes: the stand-in pad's mouse buttons and wheel come from the binding
//! table ([`super::kbm`]); the F1 menu and the bench lock give the mouse back; the test-only
//! sliding-window look is left out.
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use super::kbm::{Held, Table, WheelSteps};
use super::{KeyState, PadState};

/// Virtual keys of the mouse's buttons.
pub(super) const LEFT: u8 = 0x01;
pub(super) const RIGHT: u8 = 0x02;
pub(super) const MIDDLE: u8 = 0x04;
pub(super) const BACK: u8 = 0x05;
pub(super) const FORWARD: u8 = 0x06;
const BUTTONS: [u8; 5] = [LEFT, RIGHT, MIDDLE, BACK, FORWARD];
/// Left Alt gives the mouse back.
pub(super) const RELEASE: u8 = 0xA4;
pub(super) const ESC: u8 = 0x1B;
const LEFT_WIN: u8 = 0x5B;
const RIGHT_WIN: u8 = 0x5C;
const RIGHT_ALT: u8 = 0xA5;
const TAB: u8 = 0x09;

/// Keys that give the mouse back while held. Right Alt alone does not (it
/// can be bound to a control), with Tab it does.
const LET_GO: [u8; 4] = [RELEASE, ESC, LEFT_WIN, RIGHT_WIN];
/// In native mode Esc pauses and leaves menus, so it must not let the mouse go
/// (Left Alt, the Win keys, Right Alt with Tab and focus loss still do).
const LET_GO_NATIVE: [u8; 3] = [RELEASE, LEFT_WIN, RIGHT_WIN];

/// Whether the keys held give the mouse back; `esc_releases` is false in
/// native mode so Esc can pause and leave menus without dropping the mouse.
pub(super) fn letting_go_mode(mut down: impl FnMut(u8) -> bool, esc_releases: bool) -> bool {
    let keys: &[u8] = if esc_releases {
        &LET_GO
    } else {
        &LET_GO_NATIVE
    };
    keys.iter().copied().any(&mut down) || (down(TAB) && down(RIGHT_ALT))
}

/// The mouse as polled; nothing while it is not taken.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Mouse {
    /// Buttons held, as virtual keys.
    pub buttons: Vec<u8>,
    /// The right stick, up positive.
    pub stick: (f32, f32),
    /// Raw mouse motion since the previous poll (down positive), while taken.
    pub raw: (i32, i32),
    /// Scroll wheel notches since the previous poll (+up, -down), while taken.
    pub wheel: i32,
}

/// The title's context, as the native relay's watcher keeps it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Context {
    pub menu: bool,
    pub map: bool,
    pub wheel: bool,
}

/// What the mouse does: to the stand-in pad, and in native mode to the keyboard device.
#[derive(Default)]
pub(super) struct Routing {
    menu: MenuStepper,
    wheel: WheelStick,
    steps: WheelSteps,
    scroll: i32,
    scroll_until: u64,
    scroll_frame: u64,
    map: bool,
}

impl Routing {
    /// Native mode: the buttons and the wheel become keys of the keyboard device (F13-F17,
    /// F18/F19), which the relay sends as the table's pad sources; the motion moves the stand-in
    /// pad's sticks by the title's context (SmokinDoinks' routing).
    pub(super) fn native(
        &mut self,
        mouse: Mouse,
        keys: &mut Vec<KeyState>,
        now: u64,
        ctx: Context,
    ) -> PadState {
        let in_map = ctx.menu && ctx.map;
        let in_wheel = !ctx.menu && ctx.wheel;
        if !taken() {
            *self = Self::default();
            return PadState::default();
        }
        for button in &mouse.buttons {
            if let Some(index) = BUTTONS.iter().position(|key| key == button) {
                add_key(keys, 0x7c + index as u8, 0x64 + index as u32);
            }
        }
        let frame = PAD_FRAME.load(Ordering::Relaxed);
        if self.map != in_map || now >= self.scroll_until || frame >= self.scroll_frame {
            self.scroll = 0;
        }
        if mouse.wheel != 0 {
            self.scroll = mouse.wheel.signum();
            self.scroll_until = now + 160_000;
            self.scroll_frame = frame + 2;
        }
        self.map = in_map;
        if !in_map {
            match self.scroll {
                1 => add_key(keys, 0x81, 0x69),
                -1 => add_key(keys, 0x82, 0x6a),
                _ => {}
            }
        }
        if !ctx.menu || in_map {
            self.menu.clear();
        }
        if !in_wheel {
            self.wheel.clear();
        }
        let (x, y) = mouse.stick;
        if in_map {
            PadState {
                left_x: x,
                left_y: y,
                left_trigger: if self.scroll < 0 { 1.0 } else { 0.0 },
                right_trigger: if self.scroll > 0 { 1.0 } else { 0.0 },
                ..Default::default()
            }
        } else if ctx.menu {
            PadState {
                buttons: self.menu.step(now, mouse.raw),
                ..Default::default()
            }
        } else {
            let (right_x, right_y) = if in_wheel {
                self.wheel.step(mouse.raw, settings().speed)
            } else {
                (x, y)
            };
            PadState {
                right_x,
                right_y,
                ..Default::default()
            }
        }
    }

    /// The stand-in pad by the table: keys, the mouse's buttons and wheel (each notch a press of
    /// its key), and the motion added to the right stick, as Project Neptune 1.0.0 had it.
    pub(super) fn stand_in(
        &mut self,
        table: &Table,
        mouse: &Mouse,
        keys: &[KeyState],
        now: Instant,
    ) -> PadState {
        let wheel = if table.uses_wheel() && taken() {
            self.steps.step(mouse.wheel, now)
        } else {
            self.steps.clear();
            0
        };
        let mut pad = table.pad(&Held {
            keys,
            mouse: &mouse.buttons,
            wheel,
        });
        pad.right_x = (pad.right_x + mouse.stick.0).clamp(-1.0, 1.0);
        pad.right_y = (pad.right_y + mouse.stick.1).clamp(-1.0, 1.0);
        pad
    }
}

fn add_key(keys: &mut Vec<KeyState>, virtual_key: u8, scan_code: u32) {
    if !keys.iter().any(|key| key.virtual_key == virtual_key) {
        keys.push(KeyState {
            virtual_key,
            scan_code,
            ..Default::default()
        });
    }
}

struct Settings {
    speed: f32,
    invert_y: bool,
}

/// `VICTORY_MOUSE_INVERT_Y=1`; the speed is the table's `MouseSpeed`, scaled by
/// `VICTORY_MOUSE_SENSITIVITY` when set.
fn settings() -> &'static Settings {
    static SETTINGS: std::sync::LazyLock<Settings> = std::sync::LazyLock::new(|| Settings {
        speed: std::env::var("VICTORY_MOUSE_SENSITIVITY")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .filter(|value: &f32| value.is_finite() && *value > 0.0)
            .unwrap_or(1.0),
        invert_y: std::env::var_os("VICTORY_MOUSE_INVERT_Y").is_some_and(|value| value == "1"),
    });
    &SETTINGS
}

/// The title's window has the mouse.
pub(crate) static TAKEN: AtomicBool = AtomicBool::new(false);

/// The title's window has the mouse, so it shows no cursor.
pub(crate) fn taken() -> bool {
    TAKEN.load(Ordering::Relaxed)
}

/// Frame-locked camera look tuning (no sliding-window bleed, crisp inverse curve).
const CAM_FULL_SPEED: f32 = 1400.0;
const CAM_DEAD_ZONE: f32 = 0.13;
const CAM_CURVE_EXP: f32 = 0.62;
/// Minimum/maximum frame delta used when normalizing per-frame raw counts.
const MIN_DT_US: u64 = 10_000;
const MAX_DT_US: u64 = 80_000;
const IDLE_RESET_US: u64 = 150_000;

/// Counter bumped whenever the title actually reads a new stand-in pad frame.
static PAD_FRAME: AtomicU64 = AtomicU64::new(0);
static PAD_LAST_US: AtomicU64 = AtomicU64::new(0);
static PAD_DT_US: AtomicU64 = AtomicU64::new(33_333);

/// Called from `current_reading` when the title reads a pad.
pub(super) fn note_pad_frame(now_us: u64) {
    let prev = PAD_LAST_US.load(Ordering::Relaxed);
    if prev == 0 {
        PAD_LAST_US.store(now_us, Ordering::Relaxed);
        PAD_FRAME.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let gap = now_us.saturating_sub(prev);
    if gap < 8_000 {
        return;
    }
    PAD_LAST_US.store(now_us, Ordering::Relaxed);
    PAD_DT_US.store(gap.clamp(MIN_DT_US, MAX_DT_US), Ordering::Relaxed);
    PAD_FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Frame-locked mouse look: accumulates raw deltas until the title reads the
/// pad once, then zeroes so motion never bleeds into the next frame.
pub(super) struct FrameLook {
    last_frame: u64,
    last_motion: u64,
    dx: i32,
    dy: i32,
    sensitivity: f32,
}

impl FrameLook {
    pub fn new(sensitivity: f32) -> Self {
        Self {
            last_frame: PAD_FRAME.load(Ordering::Relaxed),
            last_motion: 0,
            dx: 0,
            dy: 0,
            sensitivity,
        }
    }

    pub fn clear(&mut self) {
        self.dx = 0;
        self.dy = 0;
        self.last_motion = 0;
        self.last_frame = PAD_FRAME.load(Ordering::Relaxed);
    }

    /// Updates accumulated raw delta for the current title frame and returns
    /// the resulting right-stick deflection (up positive).
    pub fn step(&mut self, now_us: u64, frame: u64, dt_us: u64, moved: (i32, i32)) -> (f32, f32) {
        if frame != self.last_frame {
            self.last_frame = frame;
            self.dx = 0;
            self.dy = 0;
        } else if (self.dx != 0 || self.dy != 0)
            && now_us.saturating_sub(self.last_motion) > IDLE_RESET_US
        {
            self.dx = 0;
            self.dy = 0;
        }
        if moved != (0, 0) {
            self.dx = self.dx.saturating_add(moved.0);
            self.dy = self.dy.saturating_add(moved.1);
            self.last_motion = now_us;
        }
        let x = self.dx as f32;
        let y = -(self.dy as f32);
        let length = x.hypot(y);
        if length == 0.0 {
            return (0.0, 0.0);
        }
        let dt_s = (dt_us.clamp(MIN_DT_US, MAX_DT_US) as f32) * 1e-6;
        let speed = (length / (dt_s * CAM_FULL_SPEED)) * self.sensitivity;
        let curved = speed.min(1.0).powf(CAM_CURVE_EXP);
        let push = CAM_DEAD_ZONE + (1.0 - CAM_DEAD_ZONE) * curved;
        (x / length * push, y / length * push)
    }
}

/// Raw mouse motion inside pause and settings menus (where the console build draws no pointer)
/// as D-pad steps.
#[derive(Default)]
pub(super) struct MenuStepper {
    acc_x: i32,
    acc_y: i32,
    last_motion: u64,
}

impl MenuStepper {
    const STEP_X: i32 = 56;
    const STEP_Y: i32 = 42;
    const IDLE_US: u64 = 250_000;

    pub fn clear(&mut self) {
        self.acc_x = 0;
        self.acc_y = 0;
        self.last_motion = 0;
    }

    /// Adds raw mouse delta (down positive) and returns D-pad button bits
    /// (UP/DOWN/LEFT/RIGHT) for any steps crossed.
    pub fn step(&mut self, now_us: u64, (dx, dy): (i32, i32)) -> u32 {
        if now_us.saturating_sub(self.last_motion) > Self::IDLE_US {
            self.acc_x = 0;
            self.acc_y = 0;
        }
        if dx != 0 || dy != 0 {
            self.acc_x = self.acc_x.saturating_add(dx);
            self.acc_y = self.acc_y.saturating_add(dy);
            self.last_motion = now_us;
        }
        let mut bits = 0u32;
        if self.acc_y <= -Self::STEP_Y {
            bits |= super::UP;
            self.acc_y += Self::STEP_Y;
            self.acc_x = 0;
        } else if self.acc_y >= Self::STEP_Y {
            bits |= super::DOWN;
            self.acc_y -= Self::STEP_Y;
            self.acc_x = 0;
        } else if self.acc_x <= -Self::STEP_X {
            bits |= super::LEFT;
            self.acc_x += Self::STEP_X;
            self.acc_y = 0;
        } else if self.acc_x >= Self::STEP_X {
            bits |= super::RIGHT;
            self.acc_x -= Self::STEP_X;
            self.acc_y = 0;
        }
        bits
    }
}

/// A held stick for the weapon and radio wheels: raw motion moves a point on the unit circle,
/// which stays where it is until the wheel closes (camera look rests when the mouse stops).
#[derive(Default)]
pub(super) struct WheelStick {
    x: f32,
    y: f32,
}

impl WheelStick {
    const RADIUS: f32 = 95.0;
    const DEAD_ZONE: f32 = 0.14;

    pub fn clear(&mut self) {
        self.x = 0.0;
        self.y = 0.0;
    }

    /// Adds raw mouse delta (down positive) and returns the held stick position (up positive).
    pub fn step(&mut self, (dx, dy): (i32, i32), sensitivity: f32) -> (f32, f32) {
        let scale = sensitivity.max(0.2) / Self::RADIUS;
        self.x += (dx as f32) * scale;
        self.y -= (dy as f32) * scale;
        let len = self.x.hypot(self.y);
        if len > 1.0 {
            self.x /= len;
            self.y /= len;
        }
        if len < Self::DEAD_ZONE {
            (0.0, 0.0)
        } else {
            (self.x, self.y)
        }
    }
}

/// Who has the mouse.
#[derive(Default)]
pub(super) struct Capture {
    taken: bool,
    left_was_down: bool,
    /// The click that took the mouse presses nothing.
    swallow: bool,
}

impl Capture {
    /// One poll. `title`: the title's window is in front and no pad is
    /// connected; `inside`: the cursor is in its client area. The buttons
    /// that count, `None` while the mouse is not taken.
    pub fn step(
        &mut self,
        title: bool,
        inside: bool,
        release: bool,
        mut held: Vec<u8>,
    ) -> Option<Vec<u8>> {
        let left = held.contains(&LEFT);
        let clicked = left && !self.left_was_down;
        self.left_was_down = left;
        self.swallow &= left;
        if !title || release {
            self.taken = false;
        } else if !self.taken && clicked && inside {
            self.taken = true;
            self.swallow = true;
        }
        if !self.taken {
            return None;
        }
        if self.swallow {
            held.retain(|&vk| vk != LEFT);
        }
        Some(held)
    }
}

/// A rectangle on the screen, right and bottom outside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Area {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Area {
    fn contains(&self, (x, y): (i32, i32)) -> bool {
        (self.left..self.right).contains(&x) && (self.top..self.bottom).contains(&y)
    }

    fn centre(&self) -> (i32, i32) {
        (
            self.left + (self.right - self.left) / 2,
            self.top + (self.bottom - self.top) / 2,
        )
    }
}

/// What taking the mouse needs of the system: Win32 in a run, a fake in
/// tests.
pub(super) trait Desktop {
    /// The client area, on the screen, of the title's window while it is in
    /// front; `None` while another window is, or it is minimised.
    fn title_area(&mut self) -> Option<Area>;
    /// Where the cursor is.
    fn cursor(&mut self) -> Option<(i32, i32)>;
    /// Whether a key or a mouse button is held.
    fn down(&mut self, vk: u8) -> bool;
    /// Where the cursor is kept now; `None` if not known.
    fn clip(&mut self) -> Option<Area>;
    /// Keeps the cursor in `area`, or lets it go anywhere (`None`).
    fn set_clip(&mut self, area: Option<Area>);
    /// Puts the cursor there.
    fn put_cursor(&mut self, at: (i32, i32));
    /// Hides the cursor over the title's window, or shows it again.
    fn hide_cursor(&mut self, hidden: bool);
}

/// The mouse taken and given back, on the screen: [`Capture`] plus what the
/// system must do about it. Nothing here brings a window to the front: the
/// mouse is taken only by a click the user makes in the title's window.
#[derive(Default)]
pub(super) struct Grab {
    capture: Capture,
    /// The cursor is hidden and kept in the window.
    held: bool,
}

impl Grab {
    /// One look at the desktop; `wanted`: no pad is connected and nothing else has the input.
    /// `esc_releases`: Esc gives the mouse back. The buttons that count, `None` while the mouse
    /// is not taken.
    pub fn tick_mode(
        &mut self,
        desktop: &mut impl Desktop,
        wanted: bool,
        esc_releases: bool,
    ) -> Option<Vec<u8>> {
        let area = if wanted { desktop.title_area() } else { None };
        let at = desktop.cursor();
        let inside = area.zip(at).is_some_and(|(area, at)| area.contains(at));
        let release = letting_go_mode(|vk| desktop.down(vk), esc_releases);
        let held = BUTTONS.into_iter().filter(|&vk| desktop.down(vk)).collect();
        let buttons = self.capture.step(area.is_some(), inside, release, held);
        match (&buttons, area) {
            (Some(_), Some(area)) => {
                if !self.held {
                    self.held = true;
                    desktop.hide_cursor(true);
                }
                // The system drops the clip on its own (focus changes), and
                // the window moves and changes size: checked every tick.
                if desktop.clip() != Some(area) {
                    desktop.set_clip(Some(area));
                }
                // At the centre the cursor is never near an edge, even if
                // something let the clip go between two ticks. The view
                // turns by raw motion, which this does not change.
                let centre = area.centre();
                if at != Some(centre) {
                    desktop.put_cursor(centre);
                }
            }
            _ if self.held => {
                self.held = false;
                desktop.set_clip(None);
                desktop.hide_cursor(false);
            }
            _ => {}
        }
        buttons
    }

    pub fn held(&self) -> bool {
        self.held
    }
}

#[cfg(windows)]
pub(super) use host::Host;

#[cfg(windows)]
mod host {
    use std::sync::atomic::AtomicI32;
    use std::sync::{Mutex, Once, PoisonError};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
        RIDEV_INPUTSINK, RIM_TYPEMOUSE, RegisterRawInputDevices,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    use windows_sys::core::w;

    use super::*;
    use crate::modules::lifecycle;

    /// How often the mouse thread looks at the desktop.
    pub(super) const TICK: Duration = Duration::from_millis(4);

    /// Motion and scroll wheel notches since the last poll.
    static DX: AtomicI32 = AtomicI32::new(0);
    static DY: AtomicI32 = AtomicI32::new(0);
    static WHEEL: AtomicI32 = AtomicI32::new(0);
    /// No pad is connected and nothing else has the input (the pad poll says so).
    static WANTED: AtomicBool = AtomicBool::new(false);
    /// The buttons that count, `None` while the mouse is not taken.
    static HELD: Mutex<Option<Vec<u8>>> = Mutex::new(None);

    pub(in super::super) struct Host {
        look: FrameLook,
        taken: bool,
    }

    impl Default for Host {
        fn default() -> Host {
            Host {
                look: FrameLook::new(settings().speed),
                taken: false,
            }
        }
    }

    impl Host {
        /// `wanted`: no pad is connected; `speed`: the table's mouse speed.
        pub fn poll(&mut self, now: u64, wanted: bool, speed: f32) -> Mouse {
            WANTED.store(wanted, Ordering::Relaxed);
            if wanted {
                start();
            }
            let held = HELD.lock().unwrap_or_else(PoisonError::into_inner).clone();
            if held.is_some() != self.taken {
                self.taken = held.is_some();
                self.look.clear();
            }
            self.look.sensitivity = settings().speed * speed;
            // Motion and wheel while the mouse is not taken turn nothing.
            let mut moved = (DX.swap(0, Ordering::Relaxed), DY.swap(0, Ordering::Relaxed));
            let wheel = WHEEL.swap(0, Ordering::Relaxed);
            if settings().invert_y {
                moved.1 = moved.1.saturating_neg();
            }
            let Some(buttons) = held else {
                return Mouse::default();
            };
            let frame = PAD_FRAME.load(Ordering::Relaxed);
            let dt_us = PAD_DT_US.load(Ordering::Relaxed);
            Mouse {
                buttons,
                stick: self.look.step(now, frame, dt_us, moved),
                raw: moved,
                wheel,
            }
        }
    }

    /// The desktop through Win32.
    struct Win32;

    impl Desktop for Win32 {
        fn title_area(&mut self) -> Option<Area> {
            // The F1 menu has the mouse while it is open.
            if victory_gpu::SETTINGS_MENU_OPEN.load(Ordering::Relaxed) {
                return None;
            }
            // SAFETY: plain queries.
            let front = unsafe { wm::GetForegroundWindow() };
            if !lifecycle::is_title_window(front) || unsafe { wm::IsIconic(front) } != 0 {
                return None;
            }
            client_area(front)
        }

        fn cursor(&mut self) -> Option<(i32, i32)> {
            let mut at = POINT::default();
            // SAFETY: our own point.
            (unsafe { wm::GetCursorPos(&mut at) } != 0).then_some((at.x, at.y))
        }

        fn down(&mut self, vk: u8) -> bool {
            // SAFETY: a plain query.
            unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
        }

        fn clip(&mut self) -> Option<Area> {
            let mut clip = RECT::default();
            // SAFETY: our own rectangle.
            (unsafe { wm::GetClipCursor(&mut clip) } != 0).then_some(Area {
                left: clip.left,
                top: clip.top,
                right: clip.right,
                bottom: clip.bottom,
            })
        }

        fn set_clip(&mut self, area: Option<Area>) {
            let rect = area.map(|a| RECT {
                left: a.left,
                top: a.top,
                right: a.right,
                bottom: a.bottom,
            });
            // SAFETY: our own rectangle, or none: the cursor goes anywhere.
            unsafe { wm::ClipCursor(rect.as_ref().map_or(std::ptr::null(), |r| r)) };
        }

        fn put_cursor(&mut self, (x, y): (i32, i32)) {
            // SAFETY: a plain call.
            unsafe { wm::SetCursorPos(x, y) };
        }

        fn hide_cursor(&mut self, hidden: bool) {
            // The title's window hides it while this is set (lifecycle's
            // WM_SETCURSOR).
            TAKEN.store(hidden, Ordering::Relaxed);
            if !hidden && let Some(at) = self.cursor() {
                // A move where it is: the window sets its cursor again now,
                // not at the next motion.
                self.put_cursor(at);
            }
        }
    }

    /// The window's client area on the screen; `None` when it has none
    /// (minimised).
    fn client_area(hwnd: HWND) -> Option<Area> {
        let mut area = RECT::default();
        let mut corner = POINT::default();
        // SAFETY: our own rectangle and point; a window that is gone fails.
        let known = unsafe {
            wm::GetClientRect(hwnd, &mut area) != 0 && ClientToScreen(hwnd, &mut corner) != 0
        };
        (known && area.right > 0 && area.bottom > 0).then(|| Area {
            left: corner.x,
            top: corner.y,
            right: corner.x + area.right,
            bottom: corner.y + area.bottom,
        })
    }

    /// Starts the mouse thread: raw motion, and the cursor looked after.
    fn start() {
        static STARTED: Once = Once::new();
        STARTED.call_once(|| {
            let thread = std::thread::Builder::new().name("victory-mouse".into()).spawn(|| {
                if open().is_null() {
                    tracing::warn!(target: "kbm", "no raw mouse input: the mouse does not turn the view");
                }
                run();
            });
            if let Err(e) = thread {
                tracing::warn!(target: "kbm", %e, "no mouse thread: the mouse is not taken");
            }
        });
    }

    /// A message-only window of this thread that gets raw mouse input, with
    /// or without focus (it never takes the focus); null if there is none to be had.
    fn open() -> HWND {
        // SAFETY: a window of a system class, and our own registration.
        unsafe {
            let null = std::ptr::null_mut();
            let hwnd = wm::CreateWindowExW(
                0,
                w!("STATIC"),
                w!("victory mouse"),
                0,
                0,
                0,
                0,
                0,
                wm::HWND_MESSAGE,
                null,
                null,
                std::ptr::null(),
            );
            let mouse = RAWINPUTDEVICE {
                usUsagePage: 1,
                usUsage: 2,
                dwFlags: RIDEV_INPUTSINK,
                hwndTarget: hwnd,
            };
            if hwnd.is_null()
                || RegisterRawInputDevices(&mouse, 1, size_of::<RAWINPUTDEVICE>() as u32) == 0
            {
                return null;
            }
            hwnd
        }
    }

    /// Reads this thread's raw mouse input and looks after the cursor every
    /// [`TICK`], until the process ends.
    fn run() {
        let mut grab = Grab::default();
        let mut last: Option<Instant> = None;
        loop {
            // Esc pauses in native mode and keeps the mouse; with the stand-in pad it lets go.
            let esc_releases = !super::super::relay::requested();
            let wait = last.map_or(Duration::ZERO, |at| TICK.saturating_sub(at.elapsed()));
            // SAFETY: waits for this thread's messages or the time; the
            // standard message loop.
            unsafe {
                wm::MsgWaitForMultipleObjects(
                    0,
                    std::ptr::null(),
                    0,
                    wait.as_millis() as u32,
                    wm::QS_ALLINPUT,
                );
                let mut message = wm::MSG::default();
                while wm::PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, wm::PM_REMOVE) != 0
                {
                    if message.message == wm::WM_QUIT {
                        return;
                    }
                    if message.message == wm::WM_INPUT {
                        moved(message.lParam);
                    }
                    wm::DispatchMessageW(&message);
                }
            }
            if last.is_some_and(|at| at.elapsed() < TICK) {
                continue;
            }
            last = Some(Instant::now());
            let was = grab.held();
            let buttons = grab.tick_mode(&mut Win32, WANTED.load(Ordering::Relaxed), esc_releases);
            if grab.held() != was {
                tracing::info!(target: "kbm", taken = !was, "mouse");
                DX.store(0, Ordering::Relaxed);
                DY.store(0, Ordering::Relaxed);
                WHEEL.store(0, Ordering::Relaxed);
            }
            *HELD.lock().unwrap_or_else(PoisonError::into_inner) = buttons;
        }
    }

    fn moved(handle: isize) {
        const RI_MOUSE_WHEEL: u16 = 0x0400;
        let mut input = RAWINPUT::default();
        let mut size = size_of::<RAWINPUT>() as u32;
        // SAFETY: room for one report and its size; the union is read as
        // what the header says it is.
        unsafe {
            let got = GetRawInputData(
                handle as _,
                RID_INPUT,
                (&raw mut input).cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            );
            if got == u32::MAX || input.header.dwType != RIM_TYPEMOUSE {
                return;
            }
            let mouse = input.data.mouse;
            // shortcut: pointers that report places (tablets, remote
            // desktops) press buttons but do not turn the view.
            if mouse.usFlags & MOUSE_MOVE_ABSOLUTE == 0 {
                DX.fetch_add(mouse.lLastX, Ordering::Relaxed);
                DY.fetch_add(mouse.lLastY, Ordering::Relaxed);
            }
            let flags = mouse.Anonymous.Anonymous.usButtonFlags;
            if flags & RI_MOUSE_WHEEL != 0 {
                let delta = mouse.Anonymous.Anonymous.usButtonData as i16;
                let notches = if delta.abs() >= 120 {
                    i32::from(delta / 120)
                } else {
                    i32::from(delta.signum())
                };
                if notches != 0 {
                    WHEEL.fetch_add(notches, Ordering::Relaxed);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_click_in_the_window_takes_the_mouse_and_alt_gives_it_back() {
        let mut c = Capture::default();
        // Not taken: buttons press nothing, a click outside takes nothing.
        assert_eq!(c.step(true, true, false, vec![RIGHT]), None);
        assert_eq!(c.step(true, false, false, vec![LEFT]), None);
        // Held into the window is no click in it.
        assert_eq!(c.step(true, true, false, vec![LEFT]), None);
        assert_eq!(c.step(true, true, false, vec![]), None);
        // The click that takes the mouse presses nothing itself.
        assert_eq!(c.step(true, true, false, vec![LEFT]), Some(vec![]));
        assert_eq!(
            c.step(true, true, false, vec![LEFT, RIGHT]),
            Some(vec![RIGHT])
        );
        assert_eq!(c.step(true, true, false, vec![]), Some(vec![]));
        assert_eq!(c.step(true, true, false, vec![LEFT]), Some(vec![LEFT]));
        assert_eq!(c.step(true, true, false, vec![]), Some(vec![]));
        // Alt, then a click takes it again.
        assert_eq!(c.step(true, true, true, vec![]), None);
        assert_eq!(c.step(true, true, false, vec![]), None);
        assert_eq!(c.step(true, true, false, vec![LEFT]), Some(vec![]));
        // Another window in front, or a pad connected.
        assert_eq!(c.step(false, true, false, vec![]), None);
        assert_eq!(c.step(true, true, false, vec![]), None);
    }

    /// A desktop with one window, a cursor and keys.
    #[derive(Default)]
    struct Fake {
        /// The title's window, while it is in front.
        area: Option<Area>,
        at: (i32, i32),
        keys: Vec<u8>,
        clip: Option<Area>,
        hidden: bool,
        clips: usize,
    }

    impl Desktop for Fake {
        fn title_area(&mut self) -> Option<Area> {
            self.area
        }
        fn cursor(&mut self) -> Option<(i32, i32)> {
            Some(self.at)
        }
        fn down(&mut self, vk: u8) -> bool {
            self.keys.contains(&vk)
        }
        fn clip(&mut self) -> Option<Area> {
            self.clip
        }
        fn set_clip(&mut self, area: Option<Area>) {
            self.clip = area;
            self.clips += 1;
        }
        fn put_cursor(&mut self, at: (i32, i32)) {
            self.at = at;
        }
        fn hide_cursor(&mut self, hidden: bool) {
            self.hidden = hidden;
        }
    }

    const WINDOW: Area = Area {
        left: 100,
        top: 50,
        right: 900,
        bottom: 650,
    };
    const CENTRE: (i32, i32) = (500, 350);

    /// A focused title window, the cursor over it.
    fn focused() -> Fake {
        Fake {
            area: Some(WINDOW),
            at: (200, 100),
            ..Fake::default()
        }
    }

    fn tick(grab: &mut Grab, desktop: &mut Fake) -> Option<Vec<u8>> {
        grab.tick_mode(desktop, true, true)
    }

    /// A left click: down for one tick, then up. What the down tick gave.
    fn click(grab: &mut Grab, desktop: &mut Fake) -> Option<Vec<u8>> {
        desktop.keys.push(LEFT);
        let got = tick(grab, desktop);
        desktop.keys.retain(|&vk| vk != LEFT);
        tick(grab, desktop);
        got
    }

    fn free(desktop: &Fake) -> bool {
        desktop.clip.is_none() && !desktop.hidden
    }

    #[test]
    fn focus_alone_takes_nothing_only_a_click_in_the_window_does() {
        let (mut grab, mut desktop) = (Grab::default(), focused());
        for _ in 0..10 {
            assert_eq!(tick(&mut grab, &mut desktop), None);
        }
        assert!(
            free(&desktop) && desktop.clips == 0 && desktop.at == (200, 100),
            "focus moves nothing"
        );
        // A click outside the client area takes nothing.
        desktop.at = (50, 20);
        assert_eq!(click(&mut grab, &mut desktop), None);
        assert!(free(&desktop));
        // One inside does, and presses nothing in the title.
        desktop.at = (200, 100);
        assert_eq!(click(&mut grab, &mut desktop), Some(vec![]));
        assert!(desktop.hidden && grab.held());
        assert_eq!((desktop.clip, desktop.at), (Some(WINDOW), CENTRE));
        // Aiming: the buttons count, and the cursor goes back to the centre.
        desktop.keys = vec![RIGHT];
        desktop.at = (899, 649);
        assert_eq!(tick(&mut grab, &mut desktop), Some(vec![RIGHT]));
        assert_eq!(desktop.at, CENTRE);
    }

    #[test]
    fn each_key_that_lets_go_frees_the_cursor_at_once() {
        let keys: [&[u8]; 5] = [
            &[RELEASE],
            &[ESC],
            &[LEFT_WIN],
            &[RIGHT_WIN],
            &[RIGHT_ALT, TAB],
        ];
        for keys in keys {
            let (mut grab, mut desktop) = (Grab::default(), focused());
            assert_eq!(click(&mut grab, &mut desktop), Some(vec![]));
            desktop.keys = keys.to_vec();
            assert_eq!(tick(&mut grab, &mut desktop), None, "{keys:?}");
            assert!(free(&desktop) && !grab.held(), "{keys:?}");
            desktop.keys.clear();
            assert_eq!(tick(&mut grab, &mut desktop), None);
            assert!(free(&desktop));
        }
    }

    #[test]
    fn focus_lost_or_a_pad_frees_the_cursor_and_coming_back_waits_for_a_click() {
        let (mut grab, mut desktop) = (Grab::default(), focused());
        click(&mut grab, &mut desktop);
        desktop.area = None;
        assert_eq!(tick(&mut grab, &mut desktop), None);
        assert!(free(&desktop));
        desktop.area = Some(WINDOW);
        assert_eq!(tick(&mut grab, &mut desktop), None);
        assert!(free(&desktop));
        assert_eq!(click(&mut grab, &mut desktop), Some(vec![]));
        // A pad connected (not wanted): free, and a click takes nothing.
        assert_eq!(grab.tick_mode(&mut desktop, false, true), None);
        assert!(free(&desktop));
        desktop.keys = vec![LEFT];
        assert_eq!(grab.tick_mode(&mut desktop, false, true), None);
        assert!(free(&desktop));
    }

    #[test]
    fn native_mode_keeps_the_mouse_on_esc_and_lets_go_on_alt() {
        let (mut grab, mut desktop) = (Grab::default(), focused());
        assert_eq!(click(&mut grab, &mut desktop), Some(vec![]));
        desktop.keys = vec![ESC];
        assert_eq!(grab.tick_mode(&mut desktop, true, false), Some(vec![]));
        assert!(desktop.hidden && grab.held());
        desktop.keys = vec![RELEASE];
        assert_eq!(grab.tick_mode(&mut desktop, true, false), None);
        assert!(free(&desktop) && !grab.held());
    }

    #[test]
    fn frame_look_stops_on_a_new_frame_without_bleed() {
        let mut look = FrameLook::new(1.0);
        let frame = look.last_frame;
        let (x, y) = look.step(10_000, frame, 33_333, (20, -10));
        assert!(x > CAM_DEAD_ZONE && y > 0.0);
        assert_eq!(look.step(18_000, frame, 33_333, (0, 0)), (x, y));
        assert_eq!(look.step(26_000, frame + 1, 33_333, (0, 0)), (0.0, 0.0));
    }

    #[test]
    fn menu_steps_and_the_wheel_stick() {
        let mut stepper = MenuStepper::default();
        assert_eq!(stepper.step(10_000, (0, 20)), 0);
        assert_eq!(stepper.step(20_000, (0, 25)), super::super::DOWN);
        assert_eq!(stepper.step(40_000, (0, -50)), super::super::UP);
        let mut wheel = WheelStick::default();
        assert_eq!(wheel.step((5, 0), 1.0), (0.0, 0.0));
        let (x, y) = wheel.step((120, -120), 1.0);
        assert!(x > 0.65 && y > 0.65 && (x.hypot(y) - 1.0).abs() < 1e-4);
        assert_eq!(wheel.step((0, 0), 1.0), (x, y));
    }

    #[test]
    fn the_stand_in_gets_the_tables_mouse_buttons_and_motion() {
        let table = Table::default_table();
        let mut routing = Routing::default();
        // Buttons count only while the mouse is taken (the poll gives none otherwise).
        TAKEN.store(true, Ordering::Relaxed);
        let mouse = Mouse {
            buttons: vec![LEFT],
            stick: (0.5, -2.0),
            ..Default::default()
        };
        let pad = routing.stand_in(&table, &mouse, &[], Instant::now());
        assert_eq!(
            (pad.right_trigger, pad.right_x, pad.right_y),
            (1.0, 0.5, -1.0)
        );
        // A notch is a press of the D-pad.
        let mouse = Mouse {
            wheel: 1,
            ..Default::default()
        };
        assert_eq!(
            routing
                .stand_in(&table, &mouse, &[], Instant::now())
                .buttons,
            super::super::UP
        );
        // Native: the buttons go to the keyboard device as F13.., the stand-in gets motion only.
        let mut keys = Vec::new();
        let mouse = Mouse {
            buttons: vec![LEFT, RIGHT],
            stick: (0.3, 0.1),
            wheel: -1,
            ..Default::default()
        };
        let pad = routing.native(mouse, &mut keys, 1_000, Context::default());
        assert_eq!(
            pad,
            PadState {
                right_x: 0.3,
                right_y: 0.1,
                ..Default::default()
            }
        );
        let codes: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
        assert_eq!(codes, [0x7c, 0x7d, 0x82]);
        TAKEN.store(false, Ordering::Relaxed);
    }
}
