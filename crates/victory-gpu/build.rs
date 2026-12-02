//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// "https://user:token@host/owner/repo.git" or "git@host:owner/repo.git" -> "owner/repo".
fn owner_repo(url: &str) -> Option<String> {
    let rest = url.trim().split_once("://").map_or(url.trim(), |(_, r)| r);
    // Drop "user:token@" (or "git@") before the host.
    let rest = match rest.split_once('@') {
        Some((who, after)) if !who.contains('/') => after,
        _ => rest,
    };
    let path = rest.replace(':', "/");
    let mut parts = path.trim_end_matches('/').trim_end_matches(".git").rsplit('/');
    let repo = parts.next().filter(|s| !s.is_empty())?;
    let owner = parts.next().filter(|s| !s.is_empty())?;
    Some(format!("{owner}/{repo}"))
}

/// The KLBF bench card's project and commit (`src/klbf_bench.rs`): from git, else from the
/// environment, else "prometheus" (declared). A remote that is a local folder (a clone of a
/// clone) names no project.
fn klbf_project() {
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let env = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let clean = |s: &str| s.chars().filter(|c| c.is_ascii_alphanumeric() || "-_./ ()".contains(*c)).take(80).collect::<String>();
    let sha = git(&["rev-parse", "--short", "HEAD"]).or_else(|| env("KLBF_GIT_SHA"));
    let network = |u: &String| (u.contains("://") && !u.starts_with("file:")) || (u.contains('@') && !u.contains('\\'));
    let remote = git(&["remote", "get-url", "origin"]).filter(network).or_else(|| env("KLBF_GIT_REMOTE"));
    let (project, source) = match (remote.as_deref().and_then(owner_repo), env("KLBF_PROJECT_NAME")) {
        (Some(p), _) => (clean(&p), "git"),
        (None, Some(d)) => (clean(&d), "declared"),
        _ => ("prometheus".to_string(), "declared"),
    };
    println!("cargo:rustc-env=KLBF_PROJECT={project}");
    println!("cargo:rustc-env=KLBF_PROJECT_SOURCE={source}");
    println!("cargo:rustc-env=KLBF_SHA={}", sha.as_deref().map(clean).unwrap_or_else(|| "unknown".into()));
    for name in ["KLBF_GIT_SHA", "KLBF_GIT_REMOTE", "KLBF_PROJECT_NAME"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
}

fn main() {
    klbf_project();
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    let source = crates.join("victory-shader/src");
    println!("cargo:rerun-if-changed={}", source.display());
    files(&source, &mut all);
    all.sort();
    // The native ray-tracing rewrite's own files: they translate only programs that walk
    // ray-tracing structures, so their hash keys those programs alone (`shader_cache::build`'s
    // walker part) and a change to them leaves every other translation in the cache.
    const HWRT_FILES: [&str; 6] = ["rayquery.rs", "rayquery_tests.rs", "raywave.rs", "intersect.rs", "intersect_tests.rs", "hwrt_switch.rs"];
    let mut hash = blake3::Hasher::new();
    let mut hwrt = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let bytes: Vec<u8> = std::fs::read(path).unwrap_or_default().into_iter().filter(|&b| b != 13).collect();
        let into = if path.parent().is_some_and(|p| p.ends_with("emit")) && HWRT_FILES.contains(&name.as_str()) { &mut hwrt } else { &mut hash };
        into.update(name.as_bytes());
        into.update(&(bytes.len() as u64).to_le_bytes());
        into.update(&bytes);
    }
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_HWRT={}", hwrt.finalize().to_hex());
    println!("cargo:rerun-if-changed=build.rs");
    // The build the F3 panel names: `VICTORY_BUILD_NAME` when set, else the
    // release tag it was built at (v2026.11.28.03), with the commits since
    // when it was built later (v2026.11.28.03-290), else the commit.
    println!("cargo:rerun-if-env-changed=VICTORY_BUILD_NAME");
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(&here)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    for path in ["HEAD", "logs/HEAD", "packed-refs", "refs/tags"] {
        if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let build = std::env::var("VICTORY_BUILD_NAME").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| {
        match git(&["describe", "--tags", "--match", "v20*", "--long", "HEAD"]) {
            // tag-commits-gHASH
            Some(d) => {
                let mut parts = d.rsplitn(3, '-');
                let (_, since, tag) = (parts.next(), parts.next().unwrap_or("0"), parts.next().unwrap_or(&d));
                if since == "0" { tag.to_owned() } else { format!("{tag}-{since}") }
            }
            None => git(&["rev-parse", "--short=8", "HEAD"]).unwrap_or_else(|| "unknown".to_owned()),
        }
    });
    println!("cargo:rustc-env=VICTORY_BUILD={build}");
    println!("cargo:rustc-env=VICTORY_TRANSLATOR={}", hash.finalize().to_hex());
}
