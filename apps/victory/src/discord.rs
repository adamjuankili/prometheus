//! Discord Rich Presence while a title runs: "Playing Grand Theft Auto VI" under the name
//! Prometheus, with the time played, through the Discord client's own pipe on this PC
//! (`\\.\pipe\discord-ipc-N`). Nothing goes over the network from here, and nothing happens if
//! Discord is not running. Ported from Neptune's `discord.rs` (GPL-3.0-or-later, our own code).
//!
//! On by default. `VICTORY_DISCORD=0` turns it off; it is also off whenever `KLBF_BENCH` is set,
//! so a benchmark run never has this thread. `VICTORY_DISCORD_APP` names another application id.
//! The picture is the application's Rich Presence art asset named `logo`.

use std::io::{Read, Write};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The Discord application the presence is shown under: the one Neptune used, reused for
/// Prometheus by its owner's decision (2026-11-29). `VICTORY_DISCORD_APP` overrides it.
const APPLICATION: &str = "1575009406737846333";

/// One frame of Discord's local protocol: the operation, the length, the JSON.
fn frame(op: u32, json: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + json.len());
    bytes.extend_from_slice(&op.to_le_bytes());
    bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
    bytes.extend_from_slice(json.as_bytes());
    bytes
}

/// The handshake frame's JSON.
fn hello(application: &str) -> String {
    format!(r#"{{"v":1,"client_id":"{application}"}}"#)
}

/// The SET_ACTIVITY frame's JSON.
fn activity(pid: u32, started: u64) -> String {
    format!(
        r#"{{"cmd":"SET_ACTIVITY","args":{{"pid":{pid},"activity":{{"details":"Prometheus","state":"In game","timestamps":{{"start":{started}}},"assets":{{"large_image":"logo","large_text":"Grand Theft Auto VI"}}}}}},"nonce":"prometheus-{started}"}}"#
    )
}

/// Whether the presence is wanted, from the two switches' values and the application id.
fn wanted(discord: Option<&str>, bench: Option<&str>, application: &str) -> bool {
    discord.map_or(true, |v| v.trim() != "0") && bench.is_none() && !application.trim().is_empty()
}

/// Reads one frame's answer and drops it (the client answers every frame).
fn answer(pipe: &mut std::fs::File) -> std::io::Result<()> {
    let mut head = [0u8; 8];
    pipe.read_exact(&mut head)?;
    let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    let mut body = vec![0u8; len.min(1 << 16)];
    pipe.read_exact(&mut body)
}

/// Connects to the first Discord pipe there is and sets the activity; the pipe is returned
/// open, since the activity lasts only as long as the connection.
fn connect(application: &str, started: u64) -> Option<std::fs::File> {
    for n in 0..10 {
        // (A named pipe's path starts with two backslashes: `\\.\pipe\...`.)
        let path = format!(r"\\.\pipe\discord-ipc-{n}");
        let Ok(mut pipe) = std::fs::OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        if pipe.write_all(&frame(0, &hello(application))).is_err() || answer(&mut pipe).is_err() {
            continue;
        }
        let activity = activity(std::process::id(), started);
        if pipe.write_all(&frame(1, &activity)).is_ok() && answer(&mut pipe).is_ok() {
            return Some(pipe);
        }
    }
    None
}

/// Starts the presence on a thread of its own, for as long as the process lives. Returns at once.
pub fn start() {
    let application = std::env::var("VICTORY_DISCORD_APP").unwrap_or_else(|_| APPLICATION.to_owned());
    let discord = std::env::var("VICTORY_DISCORD").ok();
    let bench = std::env::var("KLBF_BENCH").ok();
    if !wanted(discord.as_deref(), bench.as_deref(), &application) {
        return;
    }
    let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let _ = std::thread::Builder::new().name("victory-discord".into()).spawn(move || {
        loop {
            // Held while it answers; looked for again if Discord was closed or is started later.
            if let Some(mut pipe) = connect(&application, started) {
                eprintln!("Prometheus: Discord Rich Presence set");
                let mut byte = [0u8; 1];
                while pipe.read(&mut byte).is_ok_and(|n| n > 0) {}
            }
            std::thread::sleep(Duration::from_secs(20));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_layout() {
        let f = frame(1, "{}");
        assert_eq!(&f[..4], &1u32.to_le_bytes());
        assert_eq!(&f[4..8], &2u32.to_le_bytes());
        assert_eq!(&f[8..], b"{}");
    }

    #[test]
    fn json_is_valid_and_named() {
        let a = activity(42, 1700000000);
        assert!(a.contains(r#""details":"Prometheus""#) && !a.to_lowercase().contains("neptune"));
        assert!(a.contains(r#""pid":42"#) && a.contains(r#""start":1700000000"#));
        assert_eq!(a.matches('{').count(), a.matches('}').count());
        assert_eq!(hello("123"), r#"{"v":1,"client_id":"123"}"#);
    }

    #[test]
    fn switches() {
        assert!(wanted(None, None, "1"));
        assert!(wanted(Some("1"), None, "1"));
        assert!(!wanted(Some("0"), None, "1"));
        assert!(!wanted(None, Some("bm-v1"), "1"));
        assert!(!wanted(None, Some(""), "1"));
        assert!(!wanted(None, None, ""));
    }
}
