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
            && !matches!(n.as_str(), ".env.example" | ".env.sample" | ".env.template"))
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
            | ".git-credentials"
            | ".pypirc"
            | ".netrc"
            | ".htpasswd"
            | "credentials.json"
            | "secrets.json"
    ) {
        return true;
    }
    if n.ends_with(".json")
        && (n.starts_with("service-account") || n.starts_with("service_account"))
    {
        return true;
    }
    let ext = n.rsplit_once('.').map_or("", |(_, e)| e);
    matches!(
        ext,
        "pem" | "key" | "pfx" | "p12" | "keystore" | "jks" | "kdbx"
    )
}

pub fn is_binary_asset(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let ext = n.rsplit_once('.').map_or("", |(_, e)| e);
    matches!(
        ext,
        "gguf"
            | "gguf_file"
            | "imatrix"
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

pub fn is_excluded_path_component(name: &str) -> bool {
    is_ignored_dir(name) || is_secret_name(name) || is_binary_asset(name)
}

pub fn load_root_gitignore(root: &Path) -> anyhow::Result<Gitignore> {
    let mut builder = GitignoreBuilder::new(root);
    builder.case_insensitive(cfg!(windows))?;
    let path = root.join(".gitignore");
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Gitignore::empty()),
        Err(err) => return Err(err.into()),
    };
    #[cfg(windows)]
    let linked = crate::linked(&meta);
    #[cfg(not(windows))]
    let linked = meta.file_type().is_symlink();
    if meta.is_file() && !linked {
        anyhow::ensure!(
            meta.len() <= 2 * 1024 * 1024,
            "Root .gitignore exceeds 2 MiB"
        );
        if let Some(err) = builder.add(&path) {
            return Err(anyhow::anyhow!("Cannot load {}: {err}", path.display()));
        }
    }
    Ok(builder.build()?)
}
