//! Keyboard and mouse from one binding table (`VICTORY_KBM=1`; `VICTORY_NATIVE_KBM=1` adds the
//! native key relay, [`super::relay`]).
//!
//! The table (`kbm-bindings.txt` at the repository root is the default; `VICTORY_KBM_BINDINGS`
//! names another file, read again within a second of a change) says, for each pad control,
//! which keys press it: the first key of a line is the one the prompts show, the others are
//! declared aliases. A control has one line and a key stands in one line, or the file is
//! refused. From the one table come:
//!
//! - the stand-in pad's state ([`Table::pad`]), while the native relay is not running;
//! - the native relay's keys ([`Table::native_target`], [`Table::native_keys_text`]);
//! - the prompt icons' glyph map ([`Table::glyphs`]): which key cap each of the title's pad glyphs
//!   gets, numbered as the title's `input_icons` movie numbers them.
//!
//! So a pad button has the key its prompt shows and no other by accident: Project Neptune 1.0.0's
//! table had Tab and the letter Y both on the pad's Y, while its prompts said TAB.
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

/// The default table: Project Neptune 1.0.0's layout without its double binding.
pub(crate) const DEFAULT: &str = include_str!("../../../../../kbm-bindings.txt");

/// A pad control a line of the table binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Control {
    A,
    B,
    X,
    Y,
    LB,
    RB,
    LT,
    RT,
    LS,
    RS,
    Menu,
    View,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    MoveUp,
    MoveDown,
    MoveLeft,
    MoveRight,
    LookUp,
    LookDown,
    LookLeft,
    LookRight,
}

use Control as C;

/// Every control with its name in the table (the names of `bindings.ini`, plus `Look*`).
const CONTROLS: [(Control, &str); 24] = [
    (C::A, "A"),
    (C::B, "B"),
    (C::X, "X"),
    (C::Y, "Y"),
    (C::LB, "LB"),
    (C::RB, "RB"),
    (C::LT, "LT"),
    (C::RT, "RT"),
    (C::LS, "LS"),
    (C::RS, "RS"),
    (C::Menu, "Menu"),
    (C::View, "View"),
    (C::DpadUp, "DpadUp"),
    (C::DpadDown, "DpadDown"),
    (C::DpadLeft, "DpadLeft"),
    (C::DpadRight, "DpadRight"),
    (C::MoveUp, "MoveUp"),
    (C::MoveDown, "MoveDown"),
    (C::MoveLeft, "MoveLeft"),
    (C::MoveRight, "MoveRight"),
    (C::LookUp, "LookUp"),
    (C::LookDown, "LookDown"),
    (C::LookLeft, "LookLeft"),
    (C::LookRight, "LookRight"),
];

impl Control {
    pub(crate) fn name(self) -> &'static str {
        CONTROLS
            .iter()
            .find(|(c, _)| *c == self)
            .map_or("?", |(_, n)| n)
    }

    fn parse(name: &str) -> Option<Control> {
        CONTROLS
            .iter()
            .find(|(_, n)| n.eq_ignore_ascii_case(name.trim()))
            .map(|(c, _)| *c)
    }

    /// The pad button bit of a button control; 0 for sticks and triggers.
    fn button(self) -> u32 {
        match self {
            C::A => A,
            C::B => B,
            C::X => X,
            C::Y => Y,
            C::LB => LEFT_SHOULDER,
            C::RB => RIGHT_SHOULDER,
            C::LS => LEFT_STICK,
            C::RS => RIGHT_STICK,
            C::Menu => MENU,
            C::View => VIEW,
            C::DpadUp => UP,
            C::DpadDown => DOWN,
            C::DpadLeft => LEFT,
            C::DpadRight => RIGHT,
            _ => 0,
        }
    }

    /// The title's pad source for this control, as the native relay sends it: (source, axis,
    /// value). Buttons are pressed; triggers are axes from 0 to 1; stick halves are axes from -1
    /// to 1, up negative. The codes are the title's (`0x3000 + n`, as SmokinDoinks' relay sends
    /// them: triggers 0x3009/0x300c, stick clicks 0x300a/0x300d, sticks 0x3010-0x3013).
    pub(crate) fn source(self) -> (u32, bool, f32) {
        let button = |code| (code, false, 1.0);
        match self {
            C::DpadUp => button(0x3000),
            C::DpadRight => button(0x3001),
            C::DpadDown => button(0x3002),
            C::DpadLeft => button(0x3003),
            C::Y => button(0x3004),
            C::B => button(0x3005),
            C::A => button(0x3006),
            C::X => button(0x3007),
            C::LB => button(0x3008),
            C::LT => (0x3009, true, 1.0),
            C::LS => button(0x300a),
            C::RB => button(0x300b),
            C::RT => (0x300c, true, 1.0),
            C::RS => button(0x300d),
            C::View => button(0x300e),
            C::Menu => button(0x300f),
            C::MoveLeft => (0x3010, true, -1.0),
            C::MoveRight => (0x3010, true, 1.0),
            C::MoveUp => (0x3011, true, -1.0),
            C::MoveDown => (0x3011, true, 1.0),
            C::LookLeft => (0x3012, true, -1.0),
            C::LookRight => (0x3012, true, 1.0),
            C::LookUp => (0x3013, true, -1.0),
            C::LookDown => (0x3013, true, 1.0),
        }
    }
}

/// A key of the table: a virtual key (keyboard keys and the mouse buttons 1, 2, 4, 5, 6) or a
/// scroll wheel direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Key {
    Vk(u8),
    WheelUp,
    WheelDown,
}

/// Mouse buttons as virtual keys: left, right, middle, back, forward.
pub(crate) const MOUSE_BUTTONS: [u8; 5] = [0x01, 0x02, 0x04, 0x05, 0x06];

/// Named keys (case does not matter). The first name of a key is the one it is shown by.
const NAMED: &[(&str, u8)] = &[
    ("Mouse1", 0x01),
    ("Mouse2", 0x02),
    ("Mouse3", 0x04),
    ("Mouse4", 0x05),
    ("Mouse5", 0x06),
    ("Backspace", 0x08),
    ("Tab", 0x09),
    ("Enter", 0x0D),
    ("Shift", 0x10),
    ("Ctrl", 0x11),
    ("Alt", 0x12),
    ("CapsLock", 0x14),
    ("Esc", 0x1B),
    ("Space", 0x20),
    ("PageUp", 0x21),
    ("PageDown", 0x22),
    ("End", 0x23),
    ("Home", 0x24),
    ("Left", 0x25),
    ("Up", 0x26),
    ("Right", 0x27),
    ("Down", 0x28),
    ("Insert", 0x2D),
    ("Delete", 0x2E),
    ("Numpad0", 0x60),
    ("Numpad1", 0x61),
    ("Numpad2", 0x62),
    ("Numpad3", 0x63),
    ("Numpad4", 0x64),
    ("Numpad5", 0x65),
    ("Numpad6", 0x66),
    ("Numpad7", 0x67),
    ("Numpad8", 0x68),
    ("Numpad9", 0x69),
    ("LShift", 0xA0),
    ("RShift", 0xA1),
    ("LCtrl", 0xA2),
    ("RCtrl", 0xA3),
    ("LAlt", 0xA4),
    ("RAlt", 0xA5),
    ("Semicolon", 0xBA),
    ("Equals", 0xBB),
    ("Comma", 0xBC),
    ("Minus", 0xBD),
    ("Period", 0xBE),
    ("Slash", 0xBF),
    ("Backquote", 0xC0),
    ("LeftBracket", 0xDB),
    ("Backslash", 0xDC),
    ("RightBracket", 0xDD),
    ("Quote", 0xDE),
    // Other spellings (`bindings.ini`'s and common ones).
    ("Escape", 0x1B),
    ("Return", 0x0D),
    ("Back", 0x08),
    ("Control", 0x11),
    ("ArrowUp", 0x26),
    ("ArrowDown", 0x28),
    ("ArrowLeft", 0x25),
    ("ArrowRight", 0x27),
    ("LeftClick", 0x01),
    ("RightClick", 0x02),
    ("MiddleClick", 0x04),
];

/// Letters and digits by place: the scan code (set 1) of each on a US keyboard.
const PLACES: [(u8, u32); 36] = [
    (b'1', 0x02),
    (b'2', 0x03),
    (b'3', 0x04),
    (b'4', 0x05),
    (b'5', 0x06),
    (b'6', 0x07),
    (b'7', 0x08),
    (b'8', 0x09),
    (b'9', 0x0A),
    (b'0', 0x0B),
    (b'Q', 0x10),
    (b'W', 0x11),
    (b'E', 0x12),
    (b'R', 0x13),
    (b'T', 0x14),
    (b'Y', 0x15),
    (b'U', 0x16),
    (b'I', 0x17),
    (b'O', 0x18),
    (b'P', 0x19),
    (b'A', 0x1E),
    (b'S', 0x1F),
    (b'D', 0x20),
    (b'F', 0x21),
    (b'G', 0x22),
    (b'H', 0x23),
    (b'J', 0x24),
    (b'K', 0x25),
    (b'L', 0x26),
    (b'Z', 0x2C),
    (b'X', 0x2D),
    (b'C', 0x2E),
    (b'V', 0x2F),
    (b'B', 0x30),
    (b'N', 0x31),
    (b'M', 0x32),
];

impl Key {
    pub(crate) fn parse(name: &str) -> Option<Key> {
        let name = name.trim();
        if name.eq_ignore_ascii_case("WheelUp") {
            return Some(Key::WheelUp);
        }
        if name.eq_ignore_ascii_case("WheelDown") {
            return Some(Key::WheelDown);
        }
        if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
            return Some(Key::Vk(name.as_bytes()[0].to_ascii_uppercase()));
        }
        if let Some(hex) = name.strip_prefix("0x").or_else(|| name.strip_prefix("0X")) {
            return u8::from_str_radix(hex, 16)
                .ok()
                .filter(|v| (1..=0xFE).contains(v))
                .map(Key::Vk);
        }
        NAMED
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|&(_, vk)| Key::Vk(vk))
    }

    /// The name the table and the logs show.
    pub(crate) fn name(self) -> String {
        match self {
            Key::WheelUp => "WheelUp".to_owned(),
            Key::WheelDown => "WheelDown".to_owned(),
            Key::Vk(vk) if vk.is_ascii_uppercase() || vk.is_ascii_digit() => {
                char::from(vk).to_string()
            }
            Key::Vk(vk) => NAMED
                .iter()
                .find(|(_, v)| *v == vk)
                .map_or_else(|| format!("0x{vk:02X}"), |(n, _)| (*n).to_owned()),
        }
    }

    fn is_mouse_button(self) -> bool {
        matches!(self, Key::Vk(vk) if MOUSE_BUTTONS.contains(&vk))
    }

    /// The virtual keys a keyboard device reports for this key: either side's key for Shift,
    /// Ctrl and Alt (the device reports the sided keys only).
    fn device_keys(self) -> Vec<u8> {
        match self {
            Key::Vk(0x10) => vec![0xA0, 0xA1],
            Key::Vk(0x11) => vec![0xA2, 0xA3],
            Key::Vk(0x12) => vec![0xA4, 0xA5],
            Key::Vk(vk) => vec![vk],
            Key::WheelUp | Key::WheelDown => Vec::new(),
        }
    }

    /// Whether two keys are (partly) the same key: Shift and LShift are.
    fn overlaps(self, other: Key) -> bool {
        match (self, other) {
            (Key::Vk(_), Key::Vk(_)) => {
                let theirs = other.device_keys();
                self.device_keys().iter().any(|k| theirs.contains(k))
            }
            _ => self == other,
        }
    }

    /// The letter's or digit's place (scan code), for keys matched by place.
    fn place(self) -> Option<u32> {
        let Key::Vk(vk) = self else { return None };
        PLACES.iter().find(|(c, _)| *c == vk).map(|&(_, scan)| scan)
    }

    /// Whether `key` (a keyboard reading) is this key. Letters and digits count by place, the
    /// other keys by virtual key.
    fn is(self, key: &KeyState) -> bool {
        match self.place() {
            Some(scan) => {
                key.scan_code == scan || (key.scan_code == 0 && Key::Vk(key.virtual_key) == self)
            }
            None => self.device_keys().contains(&key.virtual_key),
        }
    }

    /// The code the title's keyboard device gets for this key in native mode: the virtual key,
    /// F13-F17 for the mouse buttons, F18/F19 for the wheel (SmokinDoinks' choice).
    fn native_codes(self) -> Vec<u32> {
        match self {
            Key::WheelUp => vec![0x81],
            Key::WheelDown => vec![0x82],
            Key::Vk(vk) if self.is_mouse_button() => {
                let index = MOUSE_BUTTONS.iter().position(|&b| b == vk).unwrap_or(0);
                vec![0x7C + index as u32]
            }
            key => key.device_keys().into_iter().map(u32::from).collect(),
        }
    }
}

/// What is held now: the keyboard's keys, the mouse's buttons (while it is taken) and the scroll
/// wheel (+1 up, -1 down, 0 neither, as [`WheelSteps`] holds a notch).
pub(super) struct Held<'a> {
    pub(super) keys: &'a [KeyState],
    pub(super) mouse: &'a [u8],
    pub(super) wheel: i32,
}

impl Held<'_> {
    pub(super) fn has(&self, key: Key) -> bool {
        match key {
            Key::WheelUp => self.wheel > 0,
            Key::WheelDown => self.wheel < 0,
            Key::Vk(vk) if key.is_mouse_button() => self.mouse.contains(&vk),
            key => self.keys.iter().any(|k| key.is(k)),
        }
    }
}

/// The binding table.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Table {
    /// Each control's keys, in the file's order; the first key is the one shown.
    pub(crate) lines: Vec<(Control, Vec<Key>)>,
    /// Mouse look speed (1: 1400 counts a second turn as fast as a full stick).
    pub(crate) mouse_speed: f32,
}

impl Table {
    /// Reads a table. `Sensitivity` (`bindings.ini`'s mouse setting, in other units) is skipped.
    pub(crate) fn parse(text: &str) -> Result<Table, String> {
        let mut table = Table {
            lines: Vec::new(),
            mouse_speed: 1.0,
        };
        // (control, line number) and (key, control, line number), for the rules.
        let mut seen: Vec<(Control, usize)> = Vec::new();
        let mut keys_seen: Vec<(Key, Control, usize)> = Vec::new();
        for (i, raw) in text.lines().enumerate() {
            let n = i + 1;
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (left, right) = line
                .split_once('=')
                .ok_or_else(|| format!("line {n}: no '=' in {line:?}"))?;
            let left = left.trim();
            if left.eq_ignore_ascii_case("MouseSpeed") {
                table.mouse_speed = right
                    .trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .ok_or_else(|| format!("line {n}: MouseSpeed is a number above 0"))?;
                continue;
            }
            if left.eq_ignore_ascii_case("Sensitivity") {
                continue;
            }
            let control = Control::parse(left)
                .ok_or_else(|| format!("line {n}: no control named {left:?}"))?;
            if let Some(&(_, at)) = seen.iter().find(|(c, _)| *c == control) {
                return Err(format!(
                    "line {n}: {} has a line already (line {at}); put all its keys on one line, the first is the one shown",
                    control.name()
                ));
            }
            seen.push((control, n));
            let mut keys = Vec::new();
            for name in right.split(',').map(str::trim).filter(|k| !k.is_empty()) {
                let key =
                    Key::parse(name).ok_or_else(|| format!("line {n}: no key named {name:?}"))?;
                if let Some(&(other, c, at)) = keys_seen.iter().find(|(k, _, _)| k.overlaps(key)) {
                    return Err(format!(
                        "line {n}: {} is {} already (line {at}, as {}): one key presses one control",
                        key.name(),
                        c.name(),
                        other.name()
                    ));
                }
                keys_seen.push((key, control, n));
                keys.push(key);
            }
            table.lines.push((control, keys));
        }
        Ok(table)
    }

    /// The default table.
    pub(crate) fn default_table() -> Table {
        Table::parse(DEFAULT).expect("the default binding table reads")
    }

    pub(crate) fn keys(&self, control: Control) -> &[Key] {
        self.lines
            .iter()
            .find(|(c, _)| *c == control)
            .map_or(&[], |(_, k)| k)
    }

    /// The key the prompts show for `control`.
    pub(crate) fn shown(&self, control: Control) -> Option<Key> {
        self.keys(control).first().copied()
    }

    /// The declared aliases: every key after the first of its line.
    pub(crate) fn aliases(&self) -> Vec<(Control, Key)> {
        self.lines
            .iter()
            .flat_map(|(c, keys)| keys.iter().skip(1).map(move |k| (*c, *k)))
            .collect()
    }

    /// Whether the scroll wheel has a control.
    pub(crate) fn uses_wheel(&self) -> bool {
        self.lines.iter().any(|(_, keys)| {
            keys.iter()
                .any(|k| matches!(k, Key::WheelUp | Key::WheelDown))
        })
    }

    /// The stand-in pad for what is held.
    pub(super) fn pad(&self, held: &Held) -> PadState {
        let on = |control| f32::from(u8::from(self.keys(control).iter().any(|&k| held.has(k))));
        PadState {
            buttons: self
                .lines
                .iter()
                .filter(|(c, keys)| c.button() != 0 && keys.iter().any(|&k| held.has(k)))
                .fold(0, |all, (c, _)| all | c.button()),
            left_trigger: on(C::LT),
            right_trigger: on(C::RT),
            left_x: on(C::MoveRight) - on(C::MoveLeft),
            left_y: on(C::MoveUp) - on(C::MoveDown),
            right_x: on(C::LookRight) - on(C::LookLeft),
            right_y: on(C::LookUp) - on(C::LookDown),
        }
    }

    /// Whether a keyboard reading is a key of the table (a key one path owns: the stand-in pad,
    /// or in native mode the relay, never the keyboard device and a pad at once).
    pub(super) fn binds(&self, key: &KeyState) -> bool {
        self.lines
            .iter()
            .any(|(_, keys)| keys.iter().any(|k| !k.is_mouse_button() && k.is(key)))
    }

    /// The pad source the native relay sends for a key code of the title's keyboard device.
    pub(crate) fn native_target(&self, code: u32) -> Option<(Control, (u32, bool, f32))> {
        self.lines
            .iter()
            .find(|(_, keys)| keys.iter().any(|k| k.native_codes().contains(&code)))
            .map(|(c, _)| (*c, c.source()))
    }

    /// The native relay's keys as a text file (SmokinDoinks' `native-keys.txt` form, `KEY =
    /// actions`), each key standing for its pad control (`PAD_<control>`): what
    /// `victory kbm --native-keys` writes.
    pub(crate) fn native_keys_text(&self) -> String {
        let mut out = String::from(
            "# Native keys, generated from the binding table (victory kbm): KEY = PAD_<control>.\n\
             # The relay sends each key as that control's pad source to the title's input buffer.\n",
        );
        for (control, keys) in &self.lines {
            for (i, key) in keys.iter().enumerate() {
                let codes: Vec<String> = key
                    .native_codes()
                    .iter()
                    .map(|c| format!("{c:#04x}"))
                    .collect();
                out.push_str(&format!(
                    "{} = PAD_{}  # device key {}{}\n",
                    key.name(),
                    control.name().to_ascii_uppercase(),
                    codes.join("/"),
                    if i > 0 { ", alias" } else { "" }
                ));
            }
        }
        out
    }

    /// The key cap each prompt glyph of the title's `input_icons` movie gets (glyph number,
    /// icon): the names of Project Neptune 1.0.0's icon generator (`tab`, `enter`, `w`, `wasd`,
    /// `mouse_up`, ...), `text:<LABEL>` for a key that generator has no art for, `pad` to keep the
    /// title's own glyph (a control with no key). The right stick is always the mouse.
    pub(crate) fn glyphs(&self) -> Vec<(u8, String)> {
        let one = |c: Control| self.shown(c).map_or_else(|| "pad".to_owned(), icon);
        let all = |cs: [Control; 4], plain: [Key; 4], name: &str| -> String {
            let keys: Option<Vec<Key>> = cs.iter().map(|&c| self.shown(c)).collect();
            match keys {
                None => "pad".to_owned(),
                Some(k) if k == plain => name.to_owned(),
                Some(k) => format!("text:{}", k.iter().map(|k| label(*k)).collect::<String>()),
            }
        };
        let pair = |cs: [Control; 2], plain: [Key; 2], name: &str| -> String {
            match (self.shown(cs[0]), self.shown(cs[1])) {
                (Some(a), Some(b)) if [a, b] == plain => name.to_owned(),
                (Some(a), Some(b)) => format!("text:{}/{}", label(a), label(b)),
                _ => "pad".to_owned(),
            }
        };
        let arrows = [Key::Vk(0x26), Key::Vk(0x25), Key::Vk(0x28), Key::Vk(0x27)];
        let wasd = [Key::Vk(b'W'), Key::Vk(b'A'), Key::Vk(b'S'), Key::Vk(b'D')];
        let dpad = [C::DpadUp, C::DpadLeft, C::DpadDown, C::DpadRight];
        let stick = [C::MoveUp, C::MoveLeft, C::MoveDown, C::MoveRight];
        let mut out = vec![
            (4, one(C::DpadUp)),
            (5, one(C::DpadDown)),
            (6, one(C::DpadLeft)),
            (7, one(C::DpadRight)),
            (8, all(dpad, arrows, "arrows")),
            (9, all(dpad, arrows, "arrows")),
            (
                10,
                pair([C::DpadUp, C::DpadDown], [arrows[0], arrows[2]], "updown"),
            ),
            (
                11,
                pair(
                    [C::DpadLeft, C::DpadRight],
                    [arrows[1], arrows[3]],
                    "leftright",
                ),
            ),
            (12, one(C::MoveUp)),
            (13, one(C::MoveDown)),
            (14, one(C::MoveLeft)),
            (15, one(C::MoveRight)),
            (16, one(C::LS)),
            (17, all(stick, wasd, "wasd")),
            (18, pair([C::MoveUp, C::MoveDown], [wasd[0], wasd[2]], "ws")),
            (
                19,
                pair([C::MoveLeft, C::MoveRight], [wasd[1], wasd[3]], "ad"),
            ),
            (20, all(stick, wasd, "wasd")),
            (21, "mouse_up".to_owned()),
            (22, "mouse_down".to_owned()),
            (23, "mouse_left".to_owned()),
            (24, "mouse_right".to_owned()),
            (25, one(C::RS)),
            (26, "mouse".to_owned()),
            (27, "mouse_updown".to_owned()),
            (28, "mouse_leftright".to_owned()),
            (29, "mouse".to_owned()),
        ];
        for (n, c) in [
            (30, C::A),
            (31, C::B),
            (32, C::X),
            (33, C::Y),
            (34, C::LB),
            (35, C::LT),
            (36, C::RB),
            (37, C::RT),
            (38, C::Menu),
            (39, C::View),
        ] {
            out.push((n, one(c)));
        }
        out.push((58, all(stick, wasd, "wasd")));
        out.push((59, "mouse".to_owned()));
        out
    }

    /// [`Table::glyphs`] as a text file: what `victory kbm --glyphs` writes.
    pub(crate) fn glyphs_text(&self) -> String {
        let mut out = String::from(
            "# Prompt glyph (the title's input_icons movie, Main_Button_<n>) = key cap, generated from the\n\
             # binding table (victory kbm). Icon names as Project Neptune 1.0.0's icon generator has them;\n\
             # text:<LABEL> = a key cap with that label; pad = the title's own glyph.\n",
        );
        for (n, icon) in self.glyphs() {
            out.push_str(&format!("{n} = {icon}\n"));
        }
        out
    }
}

/// What `victory kbm` shows and writes for a table.
pub struct Report {
    /// The table checked: each control, the key shown, the declared aliases.
    pub summary: String,
    /// [`Table::native_keys_text`].
    pub native_keys: String,
    /// [`Table::glyphs_text`].
    pub glyphs: String,
}

/// The table in `text` (or the default) for `victory kbm`; `Err` says why a file is refused.
pub fn report(text: Option<&str>) -> Result<Report, String> {
    let table = match text {
        Some(text) => Table::parse(text)?,
        None => Table::default_table(),
    };
    let mut summary = format!(
        "binding table: {} controls, mouse speed {}, one key shown per control\n",
        table.lines.len(),
        table.mouse_speed
    );
    for (control, keys) in &table.lines {
        let shown = keys
            .first()
            .map_or_else(|| "(none)".to_owned(), |k| k.name());
        let aliases: Vec<String> = keys.iter().skip(1).map(|k| k.name()).collect();
        let line = format!(
            "  {:<10} {:<10}{}",
            control.name(),
            shown,
            if aliases.is_empty() {
                String::new()
            } else {
                format!(" alias {}", aliases.join(", "))
            }
        );
        summary.push_str(line.trim_end());
        summary.push('\n');
    }
    Ok(Report {
        summary,
        native_keys: table.native_keys_text(),
        glyphs: table.glyphs_text(),
    })
}

/// The icon of one key, by the icon generator's names.
fn icon(key: Key) -> String {
    match key {
        Key::Vk(vk) if vk.is_ascii_uppercase() => char::from(vk.to_ascii_lowercase()).to_string(),
        Key::Vk(0x0D) => "enter".to_owned(),
        Key::Vk(0x08) => "backspace".to_owned(),
        Key::Vk(0x09) => "tab".to_owned(),
        Key::Vk(0x1B) => "esc".to_owned(),
        Key::Vk(0x26) => "up".to_owned(),
        Key::Vk(0x28) => "down".to_owned(),
        Key::Vk(0x25) => "left".to_owned(),
        Key::Vk(0x27) => "right".to_owned(),
        Key::Vk(0x01) => "mouse_left_click".to_owned(),
        Key::Vk(0x02) => "mouse_right_click".to_owned(),
        Key::Vk(0x04) => "mouse_middle".to_owned(),
        Key::WheelUp => "mouse_scroll_up".to_owned(),
        Key::WheelDown => "mouse_scroll_down".to_owned(),
        key => format!("text:{}", label(key)),
    }
}

/// A key's label on a key cap.
fn label(key: Key) -> String {
    match key {
        Key::Vk(0x26) => "↑".to_owned(),
        Key::Vk(0x28) => "↓".to_owned(),
        Key::Vk(0x25) => "←".to_owned(),
        Key::Vk(0x27) => "→".to_owned(),
        key => key.name().to_ascii_uppercase(),
    }
}

/// The wheel as presses of its key: each notch held this long, so a title reading the pad once
/// a frame sees it, then let go this long before the next (Project Neptune 1.0.0's `WheelSteps`).
const WHEEL_PRESS: Duration = Duration::from_millis(80);
const WHEEL_GAP: Duration = Duration::from_millis(60);
/// Notches queued at most (a fast spin does not scroll for seconds after it stops).
const WHEEL_QUEUE: i32 = 6;

#[derive(Default)]
pub(crate) struct WheelSteps {
    pending: i32,
    pressed: Option<(i32, Instant)>,
    released: Option<Instant>,
}

impl WheelSteps {
    /// The direction held at `now` (+1 up, -1 down, 0 none), after adding `notches`.
    pub(crate) fn step(&mut self, notches: i32, now: Instant) -> i32 {
        self.pending = (self.pending + notches).clamp(-WHEEL_QUEUE, WHEEL_QUEUE);
        if let Some((direction, since)) = self.pressed {
            if now.duration_since(since) < WHEEL_PRESS {
                return direction;
            }
            self.pressed = None;
            self.released = Some(now);
        }
        if self.pending == 0
            || self
                .released
                .is_some_and(|at| now.duration_since(at) < WHEEL_GAP)
        {
            return 0;
        }
        let direction = self.pending.signum();
        self.pending -= direction;
        self.pressed = Some((direction, now));
        direction
    }

    pub(crate) fn clear(&mut self) {
        *self = WheelSteps::default();
    }
}

/// `VICTORY_KBM=1` or `VICTORY_NATIVE_KBM=1` (looked at once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let set = |name| std::env::var_os(name).is_some_and(|v| v == "1");
        set("VICTORY_KBM") || set("VICTORY_NATIVE_KBM")
    })
}

/// The table in use, and where it comes from.
struct Loaded {
    file: Option<PathBuf>,
    modified: Option<SystemTime>,
    looked: Option<Instant>,
    table: Arc<Table>,
}

fn loaded() -> &'static Mutex<Loaded> {
    static LOADED: OnceLock<Mutex<Loaded>> = OnceLock::new();
    LOADED.get_or_init(|| {
        // `VICTORY_KBM_BINDINGS`, else the F1 menu's file when its mouse-and-keyboard mode is
        // asked for too (`VICTORY_MNK=1`), else the default table.
        let file = std::env::var_os("VICTORY_KBM_BINDINGS")
            .or_else(|| {
                std::env::var_os("VICTORY_MNK")
                    .is_some_and(|v| v == "1")
                    .then(|| std::env::var_os("VICTORY_MNK_BINDINGS"))
                    .flatten()
            })
            .filter(|f| !f.is_empty())
            .map(PathBuf::from);
        let mut loaded = Loaded { file, modified: None, looked: None, table: Arc::new(Table::default_table()) };
        match &loaded.file {
            None => tracing::info!(target: "kbm", "keyboard and mouse: the default binding table (kbm-bindings.txt)"),
            Some(_) => refresh(&mut loaded, Instant::now()),
        }
        Mutex::new(loaded)
    })
}

/// Reads the file again if it changed; a file that does not read keeps the table there was.
fn refresh(loaded: &mut Loaded, now: Instant) {
    let Some(file) = loaded.file.clone() else {
        return;
    };
    loaded.looked = Some(now);
    let modified = std::fs::metadata(&file).and_then(|m| m.modified()).ok();
    if modified.is_some() && modified == loaded.modified {
        return;
    }
    loaded.modified = modified;
    match std::fs::read_to_string(&file)
        .map_err(|e| e.to_string())
        .and_then(|t| Table::parse(&t))
    {
        Ok(table) => {
            tracing::info!(target: "kbm", file = %file.display(), lines = table.lines.len(), aliases = table.aliases().len(), "keyboard and mouse: binding table read");
            loaded.table = Arc::new(table);
        }
        Err(error) => {
            tracing::warn!(target: "kbm", file = %file.display(), %error, "keyboard and mouse: binding table refused; the last good one stays");
        }
    }
}

/// For the native relay: letters and digits as the key a US keyboard has in their place, so a
/// key of the table is the same key under the fingers on every layout in native mode too (the
/// title's keyboard takes letters by their virtual key). Other keys stay as they are.
pub(super) fn by_place(keys: &mut [KeyState]) {
    for key in keys {
        if let Some(&(letter, _)) = PLACES.iter().find(|(_, scan)| *scan == key.scan_code) {
            key.virtual_key = letter;
        }
    }
}

/// The table, read again from its file at most once a second (on the input poll thread).
pub(crate) fn current() -> Arc<Table> {
    let mut loaded = loaded().lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if loaded
        .looked
        .is_none_or(|at| now.duration_since(at) >= Duration::from_secs(1))
    {
        refresh(&mut loaded, now);
    }
    Arc::clone(&loaded.table)
}

/// The table as last read, without looking at its file (on the title's threads).
pub(crate) fn cached() -> Arc<Table> {
    Arc::clone(&loaded().lock().unwrap_or_else(|e| e.into_inner()).table)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(vk: u8) -> KeyState {
        let scan = Key::Vk(vk).place().unwrap_or(u32::from(vk) + 0x100);
        KeyState {
            scan_code: scan,
            virtual_key: vk,
            ..Default::default()
        }
    }

    fn held<'a>(keys: &'a [KeyState], mouse: &'a [u8], wheel: i32) -> Held<'a> {
        Held { keys, mouse, wheel }
    }

    #[test]
    fn the_default_table_reads_and_has_one_shown_key_per_control() {
        let t = Table::default_table();
        assert_eq!(t.lines.len(), 24, "every control has its line");
        for (control, keys) in &t.lines {
            assert!(!keys.is_empty(), "{} has a key", control.name());
        }
        // Tab is the pad's Y; the letter Y is no key of the table at all (the double binding).
        assert_eq!(t.keys(C::Y), [Key::Vk(0x09)]);
        assert!(
            t.lines
                .iter()
                .all(|(_, keys)| !keys.contains(&Key::Vk(b'Y')))
        );
        // The declared aliases, and no other.
        let aliases: Vec<(Control, String)> = t
            .aliases()
            .into_iter()
            .map(|(c, k)| (c, k.name()))
            .collect();
        assert_eq!(
            aliases,
            [
                (C::A, "Space".to_owned()),
                (C::LT, "Mouse2".to_owned()),
                (C::RT, "Mouse1".to_owned()),
                (C::LS, "Shift".to_owned()),
                (C::RS, "Ctrl".to_owned()),
                (C::DpadUp, "WheelUp".to_owned()),
                (C::DpadDown, "WheelDown".to_owned()),
            ]
        );
    }

    #[test]
    fn a_second_line_for_a_control_or_a_key_in_two_lines_is_refused() {
        // Project Neptune 1.0.0's mistake, written as two lines: refused.
        let e = Table::parse("Y = Tab\nY = Y\n").unwrap_err();
        assert!(
            e.contains("line 2") && e.contains("Y has a line already"),
            "{e}"
        );
        // One key on two controls.
        let e = Table::parse("Y = Tab\nView = Tab\n").unwrap_err();
        assert!(e.contains("Tab is Y already"), "{e}");
        // Shift is either side's key, so LShift is the same key.
        assert!(Table::parse("LS = Shift\nA = LShift\n").is_err());
        assert!(Table::parse("LS = LShift\nA = RShift\n").is_ok());
        // Two keys on one line: a declared alias, allowed.
        assert!(Table::parse("A = Enter, Space\n").is_ok());
        assert!(Table::parse("A = Enter, Enter\n").is_err());
        assert!(Table::parse("Jump = Space\n").is_err());
        assert!(Table::parse("A = NoSuchKey\n").is_err());
        assert!(Table::parse("MouseSpeed = -1\n").is_err());
        // `bindings.ini`'s own file reads (its sensitivity is in other units and skipped).
        let ini = Table::parse(include_str!("../../../../../bindings.ini")).unwrap();
        assert_eq!(ini.shown(C::Y), Some(Key::Vk(b'F')));
        assert_eq!(ini.mouse_speed, 1.0);
    }

    #[test]
    fn the_stand_in_pad_follows_the_table() {
        let t = Table::default_table();
        let keys = [
            key(0x09),
            key(b'W'),
            key(b'D'),
            key(b'E'),
            key(0x20),
            key(0xA1),
        ];
        let pad = t.pad(&held(&keys, &[], 0));
        assert_eq!(pad.buttons, Y | A | LEFT_STICK);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.left_trigger, pad.right_trigger),
            (1.0, 1.0, 1.0, 0.0)
        );
        // The letter Y presses nothing now.
        assert_eq!(t.pad(&held(&[key(b'Y')], &[], 0)), PadState::default());
        // Mouse buttons and the wheel.
        let pad = t.pad(&held(&[], &[0x01, 0x02], 1));
        assert_eq!(
            (pad.buttons, pad.left_trigger, pad.right_trigger),
            (UP, 1.0, 1.0)
        );
        assert_eq!(t.pad(&held(&[], &[], -1)).buttons, DOWN);
        // Letters by place: the AZERTY key marked Z is where W is.
        let azerty_z = KeyState {
            scan_code: 0x11,
            virtual_key: b'Z',
            ..Default::default()
        };
        let pad = t.pad(&held(&[azerty_z], &[], 0));
        assert_eq!((pad.left_y, pad.buttons), (1.0, 0));
        // W and S cancel; I/K/J/L are the right stick.
        let pad = t.pad(&held(&[key(b'W'), key(b'S'), key(b'I'), key(b'J')], &[], 0));
        assert_eq!((pad.left_y, pad.right_y, pad.right_x), (0.0, 1.0, -1.0));
    }

    #[test]
    fn native_keys_go_by_place_too() {
        // AZERTY: the key marked Z where W is, the key marked A where Q is; Enter and the arrows
        // stay as they are.
        let mut keys = [
            KeyState {
                scan_code: 0x11,
                virtual_key: b'Z',
                ..Default::default()
            },
            KeyState {
                scan_code: 0x10,
                virtual_key: b'A',
                ..Default::default()
            },
            KeyState {
                scan_code: 0x1C,
                virtual_key: 0x0D,
                ..Default::default()
            },
            KeyState {
                scan_code: 0xE048,
                virtual_key: 0x26,
                ..Default::default()
            },
        ];
        by_place(&mut keys);
        let vks: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
        assert_eq!(vks, [b'W', b'Q', 0x0D, 0x26]);
        let t = Table::default_table();
        assert_eq!(
            t.native_target(u32::from(vks[0])).map(|t| t.0),
            Some(C::MoveUp)
        );
    }

    #[test]
    fn bound_keys_belong_to_the_table() {
        let t = Table::default_table();
        assert!(
            t.binds(&key(0x09))
                && t.binds(&key(b'W'))
                && t.binds(&key(0xA0))
                && t.binds(&key(0xA3))
        );
        assert!(!t.binds(&key(b'Y')) && !t.binds(&key(b'G')) && !t.binds(&key(0x70)));
    }

    #[test]
    fn native_keys_stand_for_their_pad_controls() {
        let t = Table::default_table();
        assert_eq!(t.native_target(0x09), Some((C::Y, (0x3004, false, 1.0))));
        assert_eq!(t.native_target(0x0D), Some((C::A, (0x3006, false, 1.0))));
        assert_eq!(t.native_target(0x20), Some((C::A, (0x3006, false, 1.0))));
        assert_eq!(
            t.native_target(u32::from(b'W')),
            Some((C::MoveUp, (0x3011, true, -1.0)))
        );
        assert_eq!(
            t.native_target(u32::from(b'D')),
            Some((C::MoveRight, (0x3010, true, 1.0)))
        );
        assert_eq!(
            t.native_target(u32::from(b'E')),
            Some((C::LT, (0x3009, true, 1.0)))
        );
        // Mouse buttons arrive as F13 (left) and F14 (right), the wheel as F18/F19.
        assert_eq!(t.native_target(0x7C), Some((C::RT, (0x300c, true, 1.0))));
        assert_eq!(t.native_target(0x7D), Some((C::LT, (0x3009, true, 1.0))));
        assert_eq!(
            t.native_target(0x81),
            Some((C::DpadUp, (0x3000, false, 1.0)))
        );
        // Either Shift, either Ctrl.
        assert_eq!(t.native_target(0xA1).map(|t| t.0), Some(C::LS));
        assert_eq!(t.native_target(0xA2).map(|t| t.0), Some(C::RS));
        assert_eq!(t.native_target(u32::from(b'Y')), None);
        let text = t.native_keys_text();
        assert!(text.contains("Tab = PAD_Y  # device key 0x09\n"), "{text}");
        assert!(
            text.contains("Space = PAD_A  # device key 0x20, alias\n"),
            "{text}"
        );
        assert!(!text.contains("\nY = "));
        // Every source is one of the title's pad sources, and no two controls share one but
        // the stick halves.
        let mut sources: Vec<(u32, f32)> = CONTROLS
            .iter()
            .map(|(c, _)| (c.source().0, c.source().2))
            .collect();
        assert!(sources.iter().all(|&(s, _)| (0x3000..=0x3013).contains(&s)));
        sources.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sources.dedup();
        assert_eq!(sources.len(), 24);
    }

    #[test]
    fn the_glyph_map_of_the_default_table_is_project_neptune_1_0_0s() {
        // gfx_input_icons.py / KeyIcons.cs `BUTTONS` of Project Neptune 1.0.0.
        let neptune: &[(u8, &str)] = &[
            (4, "up"),
            (5, "down"),
            (6, "left"),
            (7, "right"),
            (8, "arrows"),
            (9, "arrows"),
            (10, "updown"),
            (11, "leftright"),
            (12, "w"),
            (13, "s"),
            (14, "a"),
            (15, "d"),
            (16, "f"),
            (17, "wasd"),
            (18, "ws"),
            (19, "ad"),
            (20, "wasd"),
            (21, "mouse_up"),
            (22, "mouse_down"),
            (23, "mouse_left"),
            (24, "mouse_right"),
            (25, "h"),
            (26, "mouse"),
            (27, "mouse_updown"),
            (28, "mouse_leftright"),
            (29, "mouse"),
            (30, "enter"),
            (31, "backspace"),
            (32, "x"),
            (33, "tab"),
            (34, "q"),
            (35, "e"),
            (36, "z"),
            (37, "c"),
            (38, "esc"),
            (39, "v"),
            (58, "wasd"),
            (59, "mouse"),
        ];
        let got = Table::default_table().glyphs();
        let got: Vec<(u8, &str)> = got.iter().map(|(n, s)| (*n, s.as_str())).collect();
        assert_eq!(got, neptune);
    }

    #[test]
    fn the_glyph_map_follows_a_changed_table() {
        let t = Table::parse("Y = G\nA = Space\nMoveUp = Up\nMoveDown = Down\nMoveLeft = Left\nMoveRight = Right\nB = Mouse2\n").unwrap();
        let g: std::collections::HashMap<u8, String> = t.glyphs().into_iter().collect();
        assert_eq!(g[&33], "g");
        assert_eq!(g[&30], "text:SPACE");
        assert_eq!(g[&31], "mouse_right_click");
        assert_eq!(g[&17], "text:↑←↓→");
        assert_eq!(g[&18], "text:↑/↓");
        // No key for the D-pad: the title's own glyphs stay.
        assert_eq!(
            (g[&4].as_str(), g[&8].as_str(), g[&10].as_str()),
            ("pad", "pad", "pad")
        );
        assert!(t.glyphs_text().contains("\n33 = g\n"));
    }

    #[test]
    fn wheel_notches_are_presses_with_gaps() {
        let mut w = WheelSteps::default();
        let t = Instant::now();
        let ms = |n| t + Duration::from_millis(n);
        assert_eq!(w.step(2, t), 1);
        assert_eq!(w.step(0, ms(79)), 1);
        assert_eq!(w.step(0, ms(80)), 0, "let go");
        assert_eq!(w.step(0, ms(139)), 0, "the gap");
        assert_eq!(w.step(0, ms(140)), 1, "the second notch");
        assert_eq!(w.step(0, ms(220)), 0);
        assert_eq!(w.step(-1, ms(300)), -1);
        // A fast spin queues six at most.
        let mut w = WheelSteps::default();
        w.step(-40, t);
        let mut presses = 1;
        let mut at = 0;
        while at < 10_000 {
            at += 10;
            let before = w.pressed;
            w.step(0, ms(at));
            if w.pressed.is_some() && w.pressed != before {
                presses += 1;
            }
        }
        assert_eq!(presses, 6);
    }

    #[test]
    fn victory_kbm_reports_the_table_or_why_it_is_refused() {
        let r = report(None).unwrap();
        assert!(r.summary.starts_with("binding table: 24 controls"), "{}", r.summary);
        assert!(r.summary.contains("  A          Enter      alias Space\n"), "{}", r.summary);
        assert!(r.summary.contains("  Y          Tab\n"), "{}", r.summary);
        assert!(r.glyphs.contains("\n33 = tab\n") && r.native_keys.contains("Tab = PAD_Y"));
        let e = report(Some("Y = Tab\nY = Y\n")).err().unwrap();
        assert!(e.contains("Y has a line already"), "{e}");
    }

    #[test]
    fn key_names_read_and_show() {
        for name in [
            "Tab", "Enter", "Mouse1", "WheelUp", "LShift", "Numpad5", "Comma", "W", "7",
        ] {
            assert_eq!(Key::parse(name).map(Key::name).as_deref(), Some(name));
        }
        assert_eq!(Key::parse("escape"), Some(Key::Vk(0x1B)));
        assert_eq!(Key::parse("0xA2"), Some(Key::Vk(0xA2)));
        assert_eq!(Key::Vk(0x7F).name(), "0x7F");
        assert_eq!(Key::parse("0x00"), None);
        assert_eq!(Key::parse("F1"), None, "the overlay's keys are not offered");
    }
}
