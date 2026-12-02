//! GPU captures of a run with PIX on Windows, taken by the program itself (diagnostics; nothing
//! happens unless asked). ISS-009: to find the pass that first writes the rainbow speckle, a
//! capture of one frame of the bench's water view is needed, taken without focus or keys.
//!
//! - `VICTORY_PIX_CAPTURER=<path of WinPixGpuCapturer.dll>` (or `1`: the newest under
//!   `%ProgramFiles%\Microsoft PIX\`): loaded before the host's device is made, so the device and
//!   everything made on it can be captured. Unset or `0`: not loaded.
//! - `VICTORY_PIX_TRIGGER=<file>`: looked at every 15 presents; when the file is there, it is read
//!   (one line: the `.wpix` path to write; empty: `<file>.wpix`) and removed, and the next
//!   `VICTORY_PIX_FRAMES` frames (1) are captured into that path (`CaptureNextFrame`, the export
//!   `PIXGpuCaptureNextFrames` of the PIX headers calls; no PIX window needed).

use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

type CaptureNextFrame = unsafe extern "system" fn(*const u16, u32) -> i32;

static NEXT: OnceLock<Option<CaptureNextFrame>> = OnceLock::new();
static PRESENTS: AtomicU64 = AtomicU64::new(0);

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

/// What `VICTORY_PIX_CAPTURER` names: `None` for unset, empty or `0`; for `1`, the newest
/// `WinPixGpuCapturer.dll` under `<program files>\Microsoft PIX\<version>\`.
pub(crate) fn capturer_path(value: Option<&str>, program_files: Option<&Path>) -> Option<PathBuf> {
    let v = value?.trim();
    if v.is_empty() || v == "0" {
        return None;
    }
    if v != "1" {
        return Some(PathBuf::from(v));
    }
    let root = program_files?.join("Microsoft PIX");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("WinPixGpuCapturer.dll").is_file())
        .collect();
    // Version folders are numbered (2611.19): the largest by number is the newest.
    let key = |p: &PathBuf| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.split('.').map(|x| x.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    versions.sort_by_key(key);
    versions.pop().map(|p| p.join("WinPixGpuCapturer.dll"))
}

/// Loads the PIX capturer when `VICTORY_PIX_CAPTURER` asks for it (once; before the host device).
pub(crate) fn load_early() {
    NEXT.get_or_init(|| {
        let value = std::env::var("VICTORY_PIX_CAPTURER").ok();
        let program_files = std::env::var_os("ProgramFiles").map(PathBuf::from);
        let path = capturer_path(value.as_deref(), program_files.as_deref())?;
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let name = wide(&path);
        // SAFETY: a NUL-terminated path; the module stays loaded for the life of the process.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            tracing::warn!(dll = %path.display(), error = %std::io::Error::last_os_error(), "PIX capturer did not load (VICTORY_PIX_CAPTURER)");
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        let Some(f) = (unsafe { GetProcAddress(module, c"CaptureNextFrame".as_ptr().cast()) }) else {
            tracing::warn!(dll = %path.display(), "PIX capturer loaded, but it has no CaptureNextFrame: no captures from VICTORY_PIX_TRIGGER");
            return None;
        };
        tracing::warn!(dll = %path.display(), "PIX capturer loaded (VICTORY_PIX_CAPTURER): GPU captures possible");
        // SAFETY: the export has the signature of the PIX headers' `PIXGpuCaptureNextFrames`
        // (file name, number of frames) -> HRESULT.
        Some(unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, CaptureNextFrame>(f) })
    });
}

/// The capture file a trigger file asks for: its first line, else `<trigger>.wpix`.
pub(crate) fn target_of(trigger: &Path, text: &str) -> PathBuf {
    match text.lines().next().map(str::trim).filter(|l| !l.is_empty()) {
        Some(line) => PathBuf::from(line),
        None => {
            let mut p = trigger.as_os_str().to_owned();
            p.push(".wpix");
            PathBuf::from(p)
        }
    }
}

/// After each present: when the trigger file is there, the next frames are captured.
pub(crate) fn after_present(frame: u64) {
    let Some(Some(capture)) = NEXT.get() else { return };
    if !PRESENTS.fetch_add(1, Ordering::Relaxed).is_multiple_of(15) {
        return;
    }
    static TRIGGER: OnceLock<Option<PathBuf>> = OnceLock::new();
    let Some(trigger) = TRIGGER
        .get_or_init(|| std::env::var_os("VICTORY_PIX_TRIGGER").filter(|v| !v.is_empty()).map(PathBuf::from))
    else {
        return;
    };
    let Ok(text) = std::fs::read_to_string(trigger) else { return };
    let _ = std::fs::remove_file(trigger);
    let target = target_of(trigger, &text);
    let frames = std::env::var("VICTORY_PIX_FRAMES").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(1).max(1);
    if let Some(dir) = target.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let name = wide(&target);
    // SAFETY: a NUL-terminated path that lives through the call.
    let hr = unsafe { capture(name.as_ptr(), frames) };
    tracing::warn!(file = %target.display(), frames, frame, hr = format_args!("{hr:#010x}"), "PIX capture of the next frames asked for (VICTORY_PIX_TRIGGER)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capturer_path_reads_the_switch() {
        assert_eq!(capturer_path(None, None), None);
        assert_eq!(capturer_path(Some(""), None), None);
        assert_eq!(capturer_path(Some(" 0 "), None), None);
        assert_eq!(capturer_path(Some(r"D:\pix\WinPixGpuCapturer.dll"), None), Some(PathBuf::from(r"D:\pix\WinPixGpuCapturer.dll")));
        // `1` picks the newest version folder that has the DLL.
        let dir = tempfile::tempdir().unwrap();
        for v in ["2408.09", "2611.19", "2611.2", "9999.1"] {
            std::fs::create_dir_all(dir.path().join("Microsoft PIX").join(v)).unwrap();
        }
        for v in ["2408.09", "2611.19", "2611.2"] {
            std::fs::write(dir.path().join("Microsoft PIX").join(v).join("WinPixGpuCapturer.dll"), b"").unwrap();
        }
        assert_eq!(
            capturer_path(Some("1"), Some(dir.path())),
            Some(dir.path().join("Microsoft PIX").join("2611.19").join("WinPixGpuCapturer.dll"))
        );
        assert_eq!(capturer_path(Some("1"), None), None);
    }

    #[test]
    fn trigger_names_its_capture() {
        let t = Path::new(r"E:\x\pix-trigger");
        assert_eq!(target_of(t, ""), PathBuf::from(r"E:\x\pix-trigger.wpix"));
        assert_eq!(target_of(t, "  \n"), PathBuf::from(r"E:\x\pix-trigger.wpix"));
        assert_eq!(target_of(t, "E:\\r\\a.wpix\nmore"), PathBuf::from(r"E:\r\a.wpix"));
    }
}
