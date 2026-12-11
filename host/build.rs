use std::path::Path;
use std::process::Command;

fn git_rev(dir: &Path) -> String {
    Command::new("git")
        .args(["-C", &dir.to_string_lossy(), "rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn git_dirty(dir: &Path) -> bool {
    Command::new("git")
        .args(["-C", &dir.to_string_lossy(), "status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(false)
}

fn shasum256(path: &Path) -> String {
    Command::new("shasum")
        .args(["-a", "256", &path.to_string_lossy()])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .next()
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bench_root = manifest_dir.parent().unwrap_or(manifest_dir);
    let proxiima_root = bench_root.join("engine");

    let proxiima_head = git_rev(&proxiima_root);
    let proxiima_dirty = git_dirty(&proxiima_root);
    let bench_head = git_rev(bench_root);
    let bench_dirty = git_dirty(bench_root);
    let lock_sha = shasum256(&manifest_dir.join("Cargo.lock"));
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let built_at = Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=BUILD_PROXIIMA_GIT_HEAD={proxiima_head}");
    println!("cargo:rustc-env=BUILD_PROXIIMA_GIT_DIRTY={proxiima_dirty}");
    println!("cargo:rustc-env=BUILD_BENCH_GIT_HEAD={bench_head}");
    println!("cargo:rustc-env=BUILD_BENCH_GIT_DIRTY={bench_dirty}");
    println!("cargo:rustc-env=BUILD_CARGO_LOCK_SHA256={lock_sha}");
    println!("cargo:rustc-env=BUILD_PROFILE={profile}");
    println!("cargo:rustc-env=BUILD_BUILT_AT_UTC={built_at}");
}
