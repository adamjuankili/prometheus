//! Translates console shader containers offline, without the game: each
//! file named on the command line (a container as the title passes it at
//! pipeline creation, for example one taken out of a pipeline book's
//! `known-shaders.bin`), or each file in a folder named there, is translated
//! with the switches of the environment, and one line says what came of it.
//!
//! `cargo run -p victory-shader --example translate -- [--wave N] [--views N] [--raw N] [--sm M.N] [--hash] [--validate] [--jobs N] [--out DIR] <container or folder>...`
//!
//! The host facts a device would tell the translator default to an NVIDIA
//! card's: waves of 32 lanes (`--wave`), view heaps of 1,000,000 views
//! (`--views`, the null slot is the last), no raw twins (`--raw`, where they
//! start), shader model 6.8 (`--sm`). `--hash` adds a hash of the DXIL to each
//! line (to compare two sets of switches), `--validate` runs the Windows SDK's
//! `dxil.dll` validator on each translation, `--jobs` translates on that many
//! threads (lines then come in any order), `--out DIR` writes each translation's
//! DXIL container there (`<file>.dxil`, for `dxc -dumpbin`). A translation that took another form
//! than the plain one (the wave-wide fallback, local waves) names it, and one with
//! group barriers counts them (each place in the code once). A file
//! named by 16 hex digits (the container's hash as run logs give it) is
//! translated as that program, so the settings that name programs apply as in
//! the host. Nothing is written. The containers hold the title's code: keep
//! them out of the repository.

use std::hash::{Hash, Hasher};

fn main() {
    let (mut wave, mut views, mut raw, mut jobs) = (32u32, 1_000_000u32, 0u32, 1usize);
    let (mut sm, mut hash, mut validate) = ((6u32, 8u32), false, false);
    let mut out: Option<std::path::PathBuf> = None;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| panic!("{name} wants a value"));
        match a.as_str() {
            "--wave" => wave = value("--wave").parse().expect("--wave wants a number"),
            "--views" => views = value("--views").parse().expect("--views wants a number"),
            "--raw" => raw = value("--raw").parse().expect("--raw wants a number"),
            "--jobs" => jobs = value("--jobs").parse::<usize>().expect("--jobs wants a number").max(1),
            "--sm" => {
                let v = value("--sm");
                let (major, minor) = v.split_once('.').expect("--sm wants M.N");
                sm = (major.parse().expect("--sm major"), minor.parse().expect("--sm minor"));
            }
            "--hash" => hash = true,
            "--validate" => validate = true,
            "--out" => out = Some(value("--out").into()),
            _ => match std::fs::read_dir(&a) {
                Ok(dir) => {
                    let mut inside: Vec<String> = dir
                        .flatten()
                        .filter(|e| e.path().is_file())
                        .map(|e| e.path().display().to_string())
                        .collect();
                    inside.sort();
                    files.extend(inside);
                }
                Err(_) => files.push(a),
            },
        }
    }
    victory_shader::emit::set_host_max_wave(wave);
    victory_shader::emit::set_view_heap_limit(views.saturating_sub(1));
    victory_shader::emit::set_raw_views(raw);
    victory_shader::emit::set_host_shader_model(sm.0, sm.1);
    let failed = std::sync::atomic::AtomicUsize::new(0);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let one = |path: &str| -> String {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return format!("{path}: not read: {e}");
            }
        };
        // (a file named by the 16 hex digits run logs name programs by is translated as that
        // program, as the host does, so the settings that name programs apply)
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let named = stem.len() == 16 && stem.bytes().all(|b| b.is_ascii_hexdigit());
        let translated = if named {
            victory_shader::emit::with_program(&stem.to_ascii_lowercase(), || victory_shader::emit::translate(&bytes))
        } else {
            victory_shader::emit::translate(&bytes)
        };
        let rec = victory_shader::emit::take_quad_record();
        match translated {
            Ok(s) => {
                let mut line = format!(
                    "{path}: translated, {} DXIL bytes, root SRVs {:?}, root UAVs {:?}, user data {}",
                    s.dxil.len(),
                    s.root_srvs,
                    s.root_uavs,
                    s.user_data.len()
                );
                if let Some(form) = rec.form {
                    line += &format!(", form {form}");
                }
                if rec.barriers > 0 {
                    line += &format!(", barriers {}", rec.barriers);
                }
                if let Some(dir) = &out {
                    let name = std::path::Path::new(path).file_name().map_or("shader".into(), |n| n.to_string_lossy().into_owned());
                    let _ = std::fs::create_dir_all(dir);
                    if let Err(e) = std::fs::write(dir.join(format!("{name}.dxil")), &s.dxil) {
                        line += &format!(", not written: {e}");
                    }
                }
                if hash {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    s.dxil.hash(&mut h);
                    line += &format!(", DXIL hash {:016x}", h.finish());
                }
                if validate {
                    #[cfg(windows)]
                    {
                        use victory_shader::emit::validator::Validator;
                        match Validator::load(Validator::default_path().as_deref()) {
                            Ok(mut v) => match v.validate(&mut s.dxil.clone()) {
                                Ok(()) => line += ", valid",
                                Err(e) => {
                                    failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    line += &format!(", NOT VALID: {}", e.replace('\n', " | "));
                                }
                            },
                            Err(e) => line += &format!(", no validator: {e}"),
                        }
                    }
                }
                line
            }
            Err(e) => {
                failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                format!("{path}: refused: {e}")
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..jobs.min(files.len().max(1)) {
            s.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    println!("{}", one(path));
                }
            });
        }
    });
    std::process::exit(i32::from(failed.load(std::sync::atomic::Ordering::Relaxed) > 0));
}
