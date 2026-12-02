//! Native keyboard and mouse (`VICTORY_NATIVE_KBM=1`): the keyboard's events go into the title's
//! own input path. A relay of ours subscribes to the title's keyboard device (which the title
//! itself leaves without a subscriber) and sends each key of the binding table ([`super::kbm`])
//! as its pad control's source to the title's input buffer, as the first pad's events. The
//! stand-in pad then gets no keys and no mouse buttons, only mouse motion: no key acts twice.
//!
//! Only for the retail v1.0.2.1 executable, by its SHA-256, and only after a self-check of what
//! the relay touches in the running title (the device registry's objects, the buffer handler,
//! the action table and its entry kinds): on any mismatch it stays off, with a log line, and the
//! stand-in pad keeps the keys.
//!
//! Ported from SmokinDoinks v1 (`crates/victory-loader/src/keyboard_events.rs`,
//! GPL-3.0-or-later): the subscription, the held-key bookkeeping, the context watcher and the
//! steering ramp. Changes: keys stand for the table's pad controls (no action lists); the gate
//! is the executable's SHA-256 plus a self-check; a connected pad stops the relay; the keyboard's
//! own events are not passed on to the buffer (the title never got them before).
// SPDX-License-Identifier: GPL-3.0-or-later

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The retail v1.0.2.1 executable (`game_scarlett_master.exe`, 120,181,760 bytes; its BLAKE3 is
/// the `RETAIL_BUILD` of `native_1440p.rs`).
pub const RETAIL_SHA256: &str = "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993";

/// Registry slots 0 (keyboard) and 1 (first pad), as offsets in the image.
const KEYBOARD_SLOT: usize = 0x9ab_14c8;
const PAD_SLOT: usize = 0x9ab_14d0;
/// The device objects' vtables: the keyboard's and a pad's.
const KEYBOARD_VTABLE: usize = 0x65f_2100;
const PAD_VTABLE: usize = 0x65f_1cc0;
/// The title's event buffer handler, expected on the pad's list.
const BUFFER_HANDLER: usize = 0x41c_94d0;
/// The input system's actions (count, array), as offsets in the image; 0x160 bytes each.
const ACTION_COUNT: usize = 0xab7_7bd4;
const ACTION_ARRAY: usize = 0xab7_7bd8;
const ACTIONS: u32 = 699;
const ACTION_SIZE: usize = 0x160;
/// The binding entries' vtables: one record of several (or), all records together (chord).
const OR_ENTRY_VTABLE: usize = 0x65b_4c80;
const CHORD_ENTRY_VTABLE: usize = 0x65b_4e00;
/// The first pad's index in the device registry: the low byte of its events' source.
const PAD_INDEX: u32 = 1;

type Handler = unsafe extern "system" fn(*mut c_void, *const Event);

/// An input event of the title's: source `(code << 8) | device`, kind (7 down, 11 up, 3 axis).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Event {
    source: u32,
    kind: u32,
    #[allow(dead_code)] // the title's
    extra: u32,
    value: f32,
}

const DOWN: u32 = 7;
const UP: u32 = 11;
const AXIS: u32 = 3;

/// What [`relay`] is given as its object.
#[repr(C)]
struct Relay {
    object: *mut c_void,
    handler: Handler,
}

static SEEN: AtomicU64 = AtomicU64::new(0);

static REQUESTED: AtomicBool = AtomicBool::new(false);
static ENABLED: AtomicBool = AtomicBool::new(false);
/// A host pad is connected: it owns the input, the relay sends nothing (set by the input poll).
pub(super) static PAD_PRESENT: AtomicBool = AtomicBool::new(false);
/// The title is in a menu (pause menu, map...), on the map screen, in a radial wheel, in a
/// vehicle: kept by [`watch`] while the relay runs.
pub(super) static IN_MENU: AtomicBool = AtomicBool::new(false);
pub(super) static IN_MAP: AtomicBool = AtomicBool::new(false);
pub(super) static IN_WHEEL: AtomicBool = AtomicBool::new(false);
pub(super) static IN_VEHICLE: AtomicBool = AtomicBool::new(false);

/// Native input is asked for and the executable passed the gate (the relay may still be waiting
/// for the title, or have refused at its self-check).
pub(crate) fn requested() -> bool {
    REQUESTED.load(Ordering::Acquire)
}

/// The relay is subscribed: the keys go the native way, the stand-in pad gets none.
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// `VICTORY_NATIVE_KBM=1`.
pub fn asked() -> bool {
    std::env::var_os("VICTORY_NATIVE_KBM").is_some_and(|v| v == "1")
}

/// Whether `exe` (the title's executable as read) is the supported retail build. Hashes it only
/// when native input is asked for.
pub fn exe_supported(exe: &[u8]) -> bool {
    asked() && sha256_hex(exe) == RETAIL_SHA256
}

/// The target of the relay once subscribed: (buffer object, handler).
static TARGET: Mutex<Option<(usize, Handler)>> = Mutex::new(None);

/// One held key and the pad source it contributes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HeldKey {
    key: u32,
    source: u32,
    axis: bool,
    value: f32,
}

/// Keys down and each one's pad source.
static HELD: Mutex<Vec<HeldKey>> = Mutex::new(Vec::new());

fn is_trigger(source: u32) -> bool {
    matches!(source, 0x3009 | 0x300c)
}

fn axis_value(held: &[HeldKey], source: u32) -> f32 {
    let sum: f32 = held
        .iter()
        .filter(|h| h.source == source)
        .map(|h| h.value)
        .sum();
    if is_trigger(source) {
        sum.clamp(0.0, 1.0)
    } else {
        sum.clamp(-1.0, 1.0)
    }
}

fn button_down(held: &[HeldKey], source: u32) -> bool {
    held.iter().any(|h| h.source == source)
}

/// A key goes down: its source's new state, sent only on a change (a second key on a held
/// button sends nothing; opposite stick halves add up).
fn apply_press(
    held: &mut Vec<HeldKey>,
    key: u32,
    (source, axis, value): (u32, bool, f32),
    mut emit: impl FnMut(u32, u32, f32),
) {
    if held.iter().any(|h| h.key == key) {
        return;
    }
    if axis {
        let before = axis_value(held, source);
        held.push(HeldKey {
            key,
            source,
            axis,
            value,
        });
        let after = axis_value(held, source);
        if (after - before).abs() > 1e-4 {
            emit(source, AXIS, after);
        }
    } else {
        let was_down = button_down(held, source);
        held.push(HeldKey {
            key,
            source,
            axis,
            value,
        });
        if !was_down {
            emit(source, DOWN, 1.0);
        }
    }
}

/// A key goes up: its source's new state, sent only on a change.
fn apply_release(held: &mut Vec<HeldKey>, key: u32, mut emit: impl FnMut(u32, u32, f32)) {
    let Some(h) = held.iter().find(|h| h.key == key).copied() else {
        return;
    };
    let before = if h.axis {
        axis_value(held, h.source)
    } else {
        0.0
    };
    held.retain(|h| h.key != key);
    if h.axis {
        let after = axis_value(held, h.source);
        if (after - before).abs() > 1e-4 {
            emit(h.source, AXIS, after);
        }
    } else if !button_down(held, h.source) {
        emit(h.source, UP, 0.0);
    }
}

fn send(object: usize, handler: Handler, source: u32, kind: u32, value: f32) {
    let event = Event {
        source: source << 8 | PAD_INDEX,
        kind,
        extra: 0,
        value,
    };
    // SAFETY: the title's event buffer handler with its own object; it locks the buffer itself.
    unsafe { handler(object as *mut c_void, &event) };
}

/// Lets go of every held key (a pad came, or the relay stops).
fn release_all() {
    let Some((object, handler)) = *TARGET.lock().unwrap_or_else(|p| p.into_inner()) else {
        return;
    };
    let mut held = HELD.lock().unwrap_or_else(|p| p.into_inner());
    let keys: Vec<u32> = held.iter().map(|h| h.key).collect();
    for key in keys {
        apply_release(&mut held, key, |s, k, v| send(object, handler, s, k, v));
    }
    STEER.lock().unwrap_or_else(|p| p.into_inner()).reset();
}

unsafe extern "system" fn relay(me: *mut c_void, event: *const Event) {
    // SAFETY: `me` is our leaked `Relay`; `event` the title's, for this call.
    let (me, e) = unsafe { (&*me.cast::<Relay>(), *event) };
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        tracing::debug!(target: "kbm", n, key = format_args!("{:#x}", e.source >> 8), kind = e.kind, "keyboard event");
    }
    translate(me, &e);
}

/// A key event as its pad control's source, combined with the other held keys.
fn translate(me: &Relay, e: &Event) {
    if PAD_PRESENT.load(Ordering::Relaxed) {
        return;
    }
    let key = e.source >> 8;
    let table = super::kbm::cached();
    let Some((control, target)) = table.native_target(key) else {
        return;
    };
    let in_vehicle = !IN_MENU.load(Ordering::Relaxed) && IN_VEHICLE.load(Ordering::Relaxed);
    let emit = |source: u32, kind: u32, value: f32| {
        let value = if kind == AXIS && in_vehicle && source == 0x3010 {
            STEER.lock().unwrap_or_else(|p| p.into_inner()).set_target(
                value,
                Instant::now(),
                steer_ramp_ms(),
            )
        } else {
            value
        };
        let event = Event {
            source: source << 8 | PAD_INDEX,
            kind,
            extra: 0,
            value,
        };
        // SAFETY: the title's handler with its own object and an event of the pad's form.
        unsafe { (me.handler)(me.object, &event) };
    };
    let mut held = HELD.lock().unwrap_or_else(|p| p.into_inner());
    match e.kind {
        DOWN => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if !held.iter().any(|h| h.key == key) && SAID.fetch_add(1, Ordering::Relaxed) < 64 {
                tracing::info!(target: "kbm", key = format_args!("{key:#x}"), control = control.name(), source = format_args!("{:#x}", target.0), "key sent as its pad control");
            }
            apply_press(&mut held, key, target, emit);
        }
        UP => apply_release(&mut held, key, emit),
        _ => {}
    }
}

/// Keyboard steering in vehicles from a bite to full lock over `VICTORY_STEER_RAMP_MS`
/// (SmokinDoinks used 110; unset or 0: full lock at once, as the stand-in pad).
fn steer_ramp_ms() -> f32 {
    static MS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_STEER_RAMP_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0)
    })
}

struct SteerRamp {
    current: f32,
    target: f32,
    active: bool,
    last: Option<Instant>,
    ramp_ms: f32,
}

impl SteerRamp {
    const INITIAL_BITE: f32 = 0.28;

    const fn new() -> Self {
        Self {
            current: 0.0,
            target: 0.0,
            active: false,
            last: None,
            ramp_ms: 0.0,
        }
    }

    /// Sets a new steering target (`-1.0..=1.0`); the value to send now.
    fn set_target(&mut self, target: f32, now: Instant, ramp_ms: f32) -> f32 {
        self.ramp_ms = ramp_ms;
        self.target = target.clamp(-1.0, 1.0);
        if self.target.abs() < 1e-4 || ramp_ms <= 0.0 {
            self.current = self.target;
            self.active = false;
            self.last = None;
            return self.current;
        }
        if self.current * self.target <= 0.0 {
            self.current = Self::INITIAL_BITE * self.target.signum();
        }
        self.active = (self.target - self.current).abs() > 1e-3;
        self.last = self.active.then_some(now);
        self.current
    }

    /// Advances an active ramp toward its target: the new value if it changed.
    fn tick(&mut self, now: Instant) -> Option<f32> {
        if !self.active || self.ramp_ms <= 0.0 {
            return None;
        }
        let dt_s = self.last.map_or(0.016, |t| {
            now.saturating_duration_since(t)
                .as_secs_f32()
                .clamp(0.001, 0.1)
        });
        self.last = Some(now);
        let rate = (1.0 - Self::INITIAL_BITE) / (self.ramp_ms * 0.001);
        let diff = self.target - self.current;
        let step = rate * dt_s;
        if diff.abs() <= step {
            self.current = self.target;
            self.active = false;
            self.last = None;
        } else {
            self.current += diff.signum() * step;
        }
        Some(self.current)
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

static STEER: Mutex<SteerRamp> = Mutex::new(SteerRamp::new());

/// RAGE's name hash (Jenkins one-at-a-time, lower case): the actions' ids.
const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i].to_ascii_lowercase();
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Actions whose activity tells the context (as SmokinDoinks reads them): on foot and in vehicles
/// the first is active, menus turn it off; the map's actions; vehicle throttle; the radial wheels.
const PLAY_ACTION: u32 = joaat("INPUT_MOVE_UP_ONLY");
const MAP_ACTIONS: [u32; 2] = [
    joaat("INPUT_FRONTEND_MAP_MOVE_LR"),
    joaat("INPUT_MAP_MENU_ACCEPT"),
];
const VEHICLE_ACTION: u32 = joaat("INPUT_VEH_ACCELERATE");
const WHEEL_ACTIONS: [u32; 3] = [
    joaat("INPUT_RADIAL_MENU_SLOT_NAV_NEXT"),
    joaat("INPUT_RADIAL_MENU_SLOT_NAV_PREV"),
    joaat("INPUT_SELECT_NEXT_WHEEL"),
];

fn read32(at: usize) -> u32 {
    // SAFETY: words of the mapped image or of title objects it points at (callers check the base).
    unsafe { std::ptr::read_volatile(at as *const u32) }
}

fn read(at: usize) -> usize {
    // SAFETY: as above.
    unsafe { std::ptr::read_volatile(at as *const usize) }
}

/// An action's record by id in the live action array (read only), cached in `cached`.
fn find_action(base: usize, id: u32, cached: &mut usize) -> usize {
    let count = read32(base + ACTION_COUNT) as usize;
    let array = read(base + ACTION_ARRAY);
    if count == 0 || array == 0 {
        return 0;
    }
    if *cached == 0 || read32(*cached + 0x128) != id {
        *cached = (0..count)
            .map(|i| array + i * ACTION_SIZE)
            .find(|&a| read32(a + 0x128) == id)
            .unwrap_or(0);
    }
    *cached
}

/// Active in the title's current context (+0x158 bit 1).
fn action_active(action: usize) -> bool {
    action != 0 && read32(action + 0x158) & 2 != 0
}

/// Keeps the context flags current, runs the steering ramp, and lets go of held keys when a pad
/// comes.
fn watch(base: usize) {
    let mut play_at = 0;
    let mut map = [0; 2];
    let mut vehicle = 0;
    let mut wheel = [0; 3];
    let mut pad_was = false;
    loop {
        let ramping = STEER.lock().unwrap_or_else(|p| p.into_inner()).active;
        std::thread::sleep(Duration::from_millis(if ramping { 16 } else { 50 }));
        let now = Instant::now();
        if ramping {
            let value = STEER.lock().unwrap_or_else(|p| p.into_inner()).tick(now);
            if let (Some(value), Some((object, handler))) =
                (value, *TARGET.lock().unwrap_or_else(|p| p.into_inner()))
            {
                send(object, handler, 0x3010, AXIS, value);
            }
        }
        let pad = PAD_PRESENT.load(Ordering::Relaxed);
        if pad != pad_was {
            tracing::info!(target: "kbm", pad, "a pad {}: the keyboard relay {}", if pad { "came" } else { "went" }, if pad { "rests" } else { "runs again" });
            if pad {
                release_all();
            }
            pad_was = pad;
        }
        let play = find_action(base, PLAY_ACTION, &mut play_at);
        if play == 0 {
            continue;
        }
        let menu = !action_active(play);
        let in_map = menu
            && MAP_ACTIONS
                .iter()
                .zip(&mut map)
                .any(|(&id, at)| action_active(find_action(base, id, at)));
        let in_vehicle = !menu && action_active(find_action(base, VEHICLE_ACTION, &mut vehicle));
        let in_wheel = !menu
            && WHEEL_ACTIONS
                .iter()
                .zip(&mut wheel)
                .any(|(&id, at)| action_active(find_action(base, id, at)));
        let changed = [
            IN_MENU.swap(menu, Ordering::Relaxed) != menu,
            IN_MAP.swap(in_map, Ordering::Relaxed) != in_map,
            IN_WHEEL.swap(in_wheel, Ordering::Relaxed) != in_wheel,
            IN_VEHICLE.swap(in_vehicle, Ordering::Relaxed) != in_vehicle,
        ];
        if changed.iter().any(|&c| c) {
            tracing::info!(target: "kbm", menu, map = in_map, wheel = in_wheel, vehicle = in_vehicle, "input context");
            if changed[3] && !in_vehicle {
                STEER.lock().unwrap_or_else(|p| p.into_inner()).reset();
            }
        }
    }
}

/// What the relay touches, as the running title has it. `Err` says what differs.
fn self_check(
    base: usize,
    keyboard: usize,
    pad: usize,
    object: usize,
    handler: usize,
) -> Result<(), String> {
    let at = |v: usize| format!("+{:#x}", v.wrapping_sub(base));
    if read(keyboard) != base + KEYBOARD_VTABLE {
        return Err(format!(
            "the keyboard device's vtable is {}, not +{KEYBOARD_VTABLE:#x}",
            at(read(keyboard))
        ));
    }
    if read(pad) != base + PAD_VTABLE {
        return Err(format!(
            "the first pad's vtable is {}, not +{PAD_VTABLE:#x}",
            at(read(pad))
        ));
    }
    if object == 0 || handler != base + BUFFER_HANDLER {
        return Err(format!(
            "the first pad's subscriber is {}, not the input buffer +{BUFFER_HANDLER:#x}",
            at(handler)
        ));
    }
    if read(keyboard + 8) != 0 {
        return Err("the keyboard device has a subscriber already".to_owned());
    }
    let count = read32(base + ACTION_COUNT);
    let array = read(base + ACTION_ARRAY);
    if count != ACTIONS || array == 0 {
        return Err(format!(
            "the action table has {count} actions, not {ACTIONS}"
        ));
    }
    let mut entries = 0;
    for i in 0..count as usize {
        let action = array + i * ACTION_SIZE;
        if read32(action + 0x128) == 0 {
            return Err(format!("action {i} has no id"));
        }
        if read32(action + 4) == 0 || read(action + 8) == 0 {
            continue;
        }
        let entry = read(read(action + 8));
        if entry == 0 {
            continue;
        }
        let vtable = read(entry);
        if vtable != base + OR_ENTRY_VTABLE && vtable != base + CHORD_ENTRY_VTABLE {
            return Err(format!(
                "action {i}'s first binding entry has vtable {}, neither +{OR_ENTRY_VTABLE:#x} nor +{CHORD_ENTRY_VTABLE:#x}",
                at(vtable)
            ));
        }
        entries += 1;
    }
    if entries == 0 || find_action(base, PLAY_ACTION, &mut 0) == 0 {
        return Err("no binding entries, or no INPUT_MOVE_UP_ONLY".to_owned());
    }
    Ok(())
}

/// Starts the relay before the title runs (`exe_ok`: [`exe_supported`] of its executable). It
/// waits for the title's input to be set up, checks it, and subscribes.
pub fn start(base: usize, image_size: usize, exe_ok: bool) {
    if !asked() {
        return;
    }
    if !exe_ok {
        tracing::warn!(target: "kbm", "native keyboard and mouse: not the retail v1.0.2.1 executable (SHA-256); the stand-in pad takes the keys");
        return;
    }
    if image_size < ACTION_ARRAY + size_of::<usize>() {
        tracing::warn!(target: "kbm", image_size, "native keyboard and mouse: the image is too small; the stand-in pad takes the keys");
        return;
    }
    REQUESTED.store(true, Ordering::Release);
    let spawned = std::thread::Builder::new().name("victory-kbm-relay".into()).spawn(move || {
        // The title's subscriber on the first pad, then its actions.
        let (keyboard, pad, object, handler) = loop {
            let keyboard = read(base + KEYBOARD_SLOT);
            let pad = read(base + PAD_SLOT);
            if keyboard != 0 && pad != 0 {
                let node = read(pad + 8);
                if node != 0 {
                    break (keyboard, pad, read(node), read(node + 8));
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        };
        let waited = Instant::now();
        while read32(base + ACTION_COUNT) != ACTIONS && waited.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(500));
        }
        if let Err(why) = self_check(base, keyboard, pad, object, handler) {
            tracing::warn!(target: "kbm", why, "native keyboard and mouse: self-check failed, left off; the stand-in pad keeps the keys");
            REQUESTED.store(false, Ordering::Release);
            return;
        }
        // SAFETY: checked to be the buffer handler's address.
        let handler_fn: Handler = unsafe { std::mem::transmute::<usize, Handler>(handler) };
        *TARGET.lock().unwrap_or_else(|p| p.into_inner()) = Some((object, handler_fn));
        let me = Box::leak(Box::new(Relay { object: object as *mut c_void, handler: handler_fn }));
        // A node as the title makes them: object, handler, next (null ends the list), and room.
        let node: &'static mut [usize; 8] = Box::leak(Box::new([0usize; 8]));
        node[0] = std::ptr::from_mut(me) as usize;
        node[1] = relay as Handler as usize;
        // SAFETY: the keyboard device's list head, one pointer-sized store.
        unsafe { std::ptr::write_volatile((keyboard + 8) as *mut usize, node.as_ptr() as usize) };
        ENABLED.store(true, Ordering::Release);
        let _ = std::thread::Builder::new().name("victory-kbm-context".into()).spawn(move || watch(base));
        tracing::info!(target: "kbm", "native keyboard and mouse: self-check passed; the keys now reach the title's input buffer");
    });
    if let Err(e) = spawned {
        tracing::warn!(target: "kbm", error = %e, "native keyboard and mouse did not start");
        REQUESTED.store(false, Ordering::Release);
    }
}

/// SHA-256 (FIPS 180-4) of `data`, lower-case hex.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let block = |h: &mut [u32; 8], chunk: &[u8]| {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    };
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        block(&mut h, chunk);
    }
    let rest = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let len = if rest.len() < 56 { 64 } else { 128 };
    tail[len - 8..len].copy_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for chunk in tail[..len].chunks_exact(64) {
        block(&mut h, chunk);
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_the_standards_examples() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        // 55, 56 and 64 bytes: the padding's edges.
        assert_eq!(
            sha256_hex(&[0; 55]),
            "02779466cdec163811d078815c633f21901413081449002f24aa3e80f0b88ef7"
        );
        assert_eq!(
            sha256_hex(&[0; 56]),
            "d4817aa5497628e7c77e6b606107042bbba3130888c5f47a375e6179be789fbb"
        );
        assert_eq!(
            sha256_hex(&[0; 64]),
            "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b"
        );
    }

    #[test]
    fn another_executable_is_not_supported() {
        // (Not asked for in tests: nothing is hashed, nothing passes.)
        assert!(!exe_supported(b"MZ not the title"));
        assert_eq!(RETAIL_SHA256.len(), 64);
    }

    #[test]
    fn names_hash_to_the_titles_action_ids() {
        // Ids read from the title's action table by SmokinDoinks.
        assert_eq!(joaat("INPUT_MOVE_UD"), 0xfda8_3190);
        assert_eq!(joaat("INPUT_VEH_ACCELERATE"), 0x5b9f_d4e2);
        assert_eq!(PLAY_ACTION, 0x8fd0_15d8);
        assert_eq!(MAP_ACTIONS, [0x6140_af6c, 0x8ddd_c16e]);
        assert_eq!(WHEEL_ACTIONS, [0xe71f_89b8, 0x93d6_723f, 0x77e5_6fb3]);
    }

    fn events(steps: &[(u32, Option<(u32, bool, f32)>)]) -> Vec<(u32, u32, f32)> {
        let mut held = Vec::new();
        let mut out = Vec::new();
        for &(key, press) in steps {
            match press {
                Some(target) => apply_press(&mut held, key, target, |s, k, v| out.push((s, k, v))),
                None => apply_release(&mut held, key, |s, k, v| out.push((s, k, v))),
            }
        }
        out
    }

    #[test]
    fn opposite_keys_add_up_and_come_back_on_release() {
        let w = (0x3011, true, -1.0);
        let s = (0x3011, true, 1.0);
        let got = events(&[
            (b'W' as u32, Some(w)),
            (b'S' as u32, Some(s)),
            (b'S' as u32, None),
            (b'W' as u32, None),
        ]);
        assert_eq!(
            got,
            [
                (0x3011, AXIS, -1.0),
                (0x3011, AXIS, 0.0),
                (0x3011, AXIS, -1.0),
                (0x3011, AXIS, 0.0)
            ]
        );
    }

    #[test]
    fn a_key_and_its_alias_press_the_button_once() {
        let a = (0x3006, false, 1.0);
        let got = events(&[
            (0x0d, Some(a)),
            (0x20, Some(a)),
            (0x0d, Some(a)),
            (0x0d, None),
            (0x20, None),
            (0x20, None),
        ]);
        assert_eq!(
            got,
            [(0x3006, DOWN, 1.0), (0x3006, UP, 0.0)],
            "one press, one release, no repeats"
        );
    }

    #[test]
    fn tab_and_y_are_not_the_same_key_any_more() {
        let table = super::super::kbm::Table::default_table();
        let tab = table.native_target(0x09).map(|(_, t)| t);
        let y = table.native_target(u32::from(b'Y')).map(|(_, t)| t);
        assert_eq!(tab, Some((0x3004, false, 1.0)));
        assert_eq!(y, None);
        let mut steps = vec![(0x09, tab), (0x09, None)];
        if let Some(y) = y {
            steps.push((u32::from(b'Y'), Some(y)));
        }
        assert_eq!(events(&steps), [(0x3004, DOWN, 1.0), (0x3004, UP, 0.0)]);
    }

    #[test]
    fn triggers_from_two_keys_stay_at_full() {
        let lt = (0x3009, true, 1.0);
        let got = events(&[
            (u32::from(b'E'), Some(lt)),
            (0x7d, Some(lt)),
            (u32::from(b'E'), None),
            (0x7d, None),
        ]);
        assert_eq!(got, [(0x3009, AXIS, 1.0), (0x3009, AXIS, 0.0)]);
    }

    #[test]
    fn steering_ramps_from_a_bite_to_full_lock_and_snaps_back() {
        let mut ramp = SteerRamp::new();
        let t0 = Instant::now();
        let v0 = ramp.set_target(1.0, t0, 100.0);
        assert!((v0 - SteerRamp::INITIAL_BITE).abs() < 1e-4 && ramp.active);
        let v1 = ramp.tick(t0 + Duration::from_millis(50)).unwrap();
        assert!(v1 > 0.6 && v1 < 0.7);
        let v2 = ramp.tick(t0 + Duration::from_millis(120)).unwrap();
        assert!((v2 - 1.0).abs() < 1e-4 && !ramp.active);
        assert_eq!(
            ramp.set_target(0.0, t0 + Duration::from_millis(140), 100.0),
            0.0
        );
        // Off (the default): full lock at once.
        assert_eq!(ramp.set_target(-1.0, t0, 0.0), -1.0);
        assert!(!ramp.active);
    }
}
