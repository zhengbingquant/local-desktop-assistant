//! Shared workspace security policy for Linux and Windows file tools.
//! Blocks credential and key files without false-positiving on ordinary source code.
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use std::fs;
use std::path::Path;

pub fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        ".git"
            | ".hg"
            | ".svn"
            | ".venv"
            | "venv"
            | "node_modules"
            | "__pycache__"
            | ".mypy_cache"
            | ".pytest_cache"
            | ".ruff_cache"
            | ".next"
            | ".nuxt"
            | "target"
            | "dist"
            | "build"
            | ".idea"
            | ".vscode"
            | ".local_assistant"
    )
}

/// True for credential files, dotenv secrets, SSH keys, and keystores.
/// Intentionally allows `.env.example`/`.sample`/`.template` and source files
/// (e.g. `password_hash.rs`, `secret_manager.py`).
pub fn is_secret_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n == ".env"
        || (n.starts_with(".env.")
            && !matches!(
                n.as_str(),
                ".env.example" | ".env.sample" | ".env.template"
            ))
    {
        return true;
    }
    if matches!(
        n.as_str(),
        ".ssh"
            | ".aws"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa"
            | "id_dsa"
            | "known_hosts"
            | "authorized_keys"
            | ".npmrc"
            | ".pypirc"
            | ".netrc"
            | ".htpasswd"
            | "credentials.json"
            | "secrets.json"
    ) {
        return true;
    }
    if n.ends_with(".json") && (n.starts_with("service-account") || n.starts_with("service_account"))
    {
        return true;
    }
    let ext = n.rsplit_once('.').map_or("", |(_, e)| e);
    matches!(ext, "pem" | "key" | "pfx" | "p12" | "keystore" | "jks" | "kdbx")
}

pub fn is_binary_asset(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let ext = n.rsplit_once('.').map_or("", |(_, e)| e);
    matches!(
        ext,
        "gguf"
            | "safetensors"
            | "pt"
            | "pth"
            | "bin"
            | "onnx"
            | "sqlite"
            | "sqlite3"
            | "db"
            | "dll"
            | "exe"
            | "so"
            | "dylib"
            | "pyd"
            | "pyc"
            | "zip"
            | "7z"
            | "tar"
            | "gz"
            | "pdf"
            | "png"
            | "jpg"
            | "jpeg"
            | "webp"
            | "mp4"
            | "mp3"
            | "wav"
    )
}

#[allow(dead_code)]
pub fn is_excluded_path_component(name: &str) -> bool {
    is_ignored_dir(name) || is_secret_name(name) || is_binary_asset(name)
}

pub fn load_root_gitignore(root: &Path) -> Gitignore {
    let mut builder = GitignoreBuilder::new(root);
    let ignorefile = root.join(".gitignore");
    if let Ok(m) = fs::symlink_metadata(&ignorefile)
        && m.is_file()
        && !m.file_type().is_symlink()
        && m.len() <= 100_000
    {
        builder.add(ignorefile);
    }
    builder.build().unwrap_or_else(|_| Gitignore::empty())
}
