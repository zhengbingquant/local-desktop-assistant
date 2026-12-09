use crate::{
    Options,
    model::{self, Model},
    safe,
};
use anyhow::{Context, Result, bail, ensure};
use clap::Subcommand;
use reqwest::blocking::Client;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    path::{Component, Path},
    process::Command,
    time::Duration,
};
use uuid::Uuid;

#[derive(Clone, Subcommand)]
pub enum Setup {
    /// Install the local llama.cpp Windows backend from a GitHub release
    InstallRuntime {
        #[arg(long, default_value = "b13023")]
        tag: String,
        #[arg(long,default_value="cuda-13",value_parser=["cuda-13","cuda-12","vulkan","cpu"])]
        backend: String,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Download and verify a GGUF. Interrupted transfers resume on the next invocation.
    Download {
        #[arg(value_parser=["35b","qwen4","27b","27b-q6","7b"])]
        variant: String,
        #[arg(long)]
        vision: bool,
        #[arg(long)]
        mtp: bool,
    },
    /// Install luma and local-assistant commands on the current user's PATH
    InstallCommand,
    /// Start llama.cpp plain offline chat without agent tools or saved sessions
    Chat,
}
impl Setup {
    pub fn run(&self, home: &Path, opt: &Options) -> Result<()> {
        match self {
            Self::InstallRuntime {
                tag,
                backend,
                force,
                dry_run,
            } => runtime(home, tag, backend, *force, *dry_run),
            Self::Download {
                variant,
                vision,
                mtp,
            } => weights(home, variant, *vision, *mtp),
            Self::InstallCommand => install_command(home),
            Self::Chat => plain(home, opt),
        }
    }
}
fn client() -> Result<Client> {
    Ok(Client::builder()
        .https_only(true)
        .user_agent("luma-local-assistant-installer")
        .connect_timeout(Duration::from_secs(20))
        .tcp_keepalive(Duration::from_secs(30))
        .timeout(Duration::from_secs(24 * 3600))
        .build()?)
}
fn lock(dir: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".install.lock"))?;
    file.try_lock()
        .context("Another install is running in this directory")?;
    Ok(file)
}
fn checksum(path: &Path) -> Result<String> {
    let mut sha = Sha256::new();
    let mut reader = BufReader::new(File::open(path)?);
    let mut buf = [0u8; 256 * 1024];
    loop {
        ensure!(!crate::interrupted(), "Verification interrupted");
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    Ok(format!("{:x}", sha.finalize()))
}
fn patterns(backend: &str) -> Vec<String> {
    let suffix = if backend.starts_with("cuda") {
        format!("{backend}*-x64.zip")
    } else {
        format!("{backend}-x64.zip")
    };
    let mut patterns = vec![format!("llama-*-bin-win-{suffix}")];
    if backend.starts_with("cuda") {
        patterns.push(format!("cudart-llama-bin-win-{suffix}"));
    }
    patterns
}
fn runtime(home: &Path, tag: &str, backend: &str, force: bool, dry: bool) -> Result<()> {
    let parent = home.join("runtime");
    let dir = parent.join("llama.cpp");
    if dir.join("llama-server.exe").is_file() && !force && !dry {
        println!(
            "Runtime already installed at {}. Use --force to replace it.",
            dir.display()
        );
        return Ok(());
    }
    if !dry {
        ensure!(
            force || !dir.exists(),
            "Existing runtime directory at {}. Use --force to replace it.",
            dir.display()
        );
    }
    ensure!(
        tag.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')),
        "Invalid release tag"
    );
    let api = "https://api.github.com/repos/ggml-org/llama.cpp/releases";
    let url = if tag == "latest" {
        format!("{api}?per_page=20")
    } else {
        format!("{api}/tags/{tag}")
    };
    println!("Looking up llama.cpp {tag} ({backend}) on GitHub…");
    let client = client()?;
    let response: Value = client.get(url).send()?.error_for_status()?.json()?;
    let releases = response
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(&response));
    let filters = patterns(backend)
        .iter()
        .map(|p| globset::Glob::new(p).map(|g| g.compile_matcher()))
        .collect::<Result<Vec<_>, _>>()?;
    let assets = releases
        .iter()
        .find_map(|release| {
            let assets = release["assets"].as_array()?;
            filters
                .iter()
                .map(|g| {
                    assets
                        .iter()
                        .find(|a| a["name"].as_str().is_some_and(|n| g.is_match(n)))
                })
                .collect::<Option<Vec<_>>>()
        })
        .context("No matching release assets")?;
    for a in &assets {
        println!(
            "  {} · {} MiB",
            safe(a["name"].as_str().unwrap_or("asset")),
            a["size"].as_u64().unwrap_or(0) >> 20
        );
    }
    if dry {
        return Ok(());
    }
    fs::create_dir_all(&parent)?;
    let _lock = lock(&parent)?;
    ensure!(
        force || !dir.exists(),
        "Existing runtime directory. Use --force to replace it."
    );
    let tmp = tempfile::tempdir_in(&parent)?;
    let staged = tmp.path().join("install");
    fs::create_dir(&staged)?;
    for (index, a) in assets.iter().enumerate() {
        let expected = a["digest"]
            .as_str()
            .and_then(|s| s.strip_prefix("sha256:"))
            .context("GitHub did not supply a SHA-256 digest")?;
        let archive = tmp.path().join("download.zip");
        let mut file = File::create(&archive)?;
        let mut response = client
            .get(
                a["browser_download_url"]
                    .as_str()
                    .context("Missing asset URL")?,
            )
            .send()?
            .error_for_status()?;
        let mut buf = vec![0; 256 * 1024];
        loop {
            ensure!(!crate::interrupted(), "Runtime download interrupted");
            let n = response.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
        }
        drop(file);
        ensure!(
            checksum(&archive)?.eq_ignore_ascii_case(expected),
            "Archive checksum mismatch"
        );
        let mut zip = zip::ZipArchive::new(BufReader::new(File::open(&archive)?))?;
        let prefix = if index == 0 {
            zip.file_names()
                .map(Path::new)
                .find(|p| p.file_name().is_some_and(|n| n == "llama-server.exe"))
                .context("Archive is missing llama-server.exe")?
                .parent()
                .unwrap_or(Path::new(""))
                .to_owned()
        } else {
            Default::default()
        };
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            if !entry.is_file() {
                continue;
            }
            let path = entry.enclosed_name().context("Unsafe archive entry")?;
            ensure!(
                path.components().all(|c| matches!(c, Component::Normal(_)))
                    && !path.to_string_lossy().contains(':'),
                "Invalid archive path"
            );
            let name = path.file_name().context("Invalid archive filename")?;
            let rel = if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
            {
                Path::new(name)
            } else {
                path.strip_prefix(&prefix).unwrap_or(&path)
            };
            let target = staged.join(rel);
            fs::create_dir_all(target.parent().unwrap())?;
            let mut out = File::create(target)?;
            io::copy(&mut entry, &mut out)?;
        }
    }
    ensure!(
        staged.join("llama-server.exe").is_file(),
        "Missing staged server"
    );
    let backup = if dir.exists() {
        let mut p = parent.join("llama.cpp.previous");
        if p.exists() {
            p = parent.join(format!("llama.cpp.previous-{}", Uuid::new_v4().simple()));
        }
        fs::rename(&dir, &p)?;
        Some(p)
    } else {
        None
    };
    if let Err(e) = fs::rename(&staged, &dir) {
        if let Some(p) = &backup {
            fs::rename(p, &dir).with_context(|| {
                format!("Install failed ({e}). Prior runtime is at {}", p.display())
            })?;
        }
        return Err(e.into());
    }
    println!("Installed to {}", dir.display());
    if let Some(p) = backup {
        println!("Previous runtime: {}", p.display());
    }
    Ok(())
}
struct Asset {
    repo: &'static str,
    file: &'static str,
    bytes: u64,
    hash: &'static str,
}
const QWEN4_CORE: Asset = Asset {
    repo: "unsloth/Qwen4-35B-A3B-GGUF",
    file: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    bytes: 24_719_106_144,
    hash: "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
};
const QWEN4_ENGRAM_Q8: Asset = Asset {
    repo: "unsloth/Qwen4-35B-A3B-GGUF",
    file: "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
    bytes: 21_760_487_616,
    hash: "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec",
};
const LARGE: Asset = Asset {
    repo: "blue1ambient/Qwen3.8-27B-Luma-GGUF",
    file: "Qwen3.8-27B-Q4_K_M-imatrix.gguf",
    bytes: 18_516_160_960,
    hash: "e5180db10c94c2a2a23b6b97793383d6ba0517283a31e26fdf842c1bc0290c90",
};
const LARGE_Q6: Asset = Asset {
    repo: "blue1ambient/Qwen3.8-27B-Luma-GGUF",
    file: "Qwen3.8-27B-Q6_K-imatrix.gguf",
    bytes: 23_211_160_000,
    hash: "933a092ee730f989c35cf3631ee2bbd43be19476128572292cec106e40269892",
};
const VISION: Asset = Asset {
    repo: "unsloth/Qwen3.8-27B-GGUF",
    file: "mmproj-F16.gguf",
    bytes: 927607488,
    hash: "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e",
};
const MTP: Asset = Asset {
    repo: "unsloth/Qwen3.8-27B-GGUF",
    file: "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
    bytes: 1369590656,
    hash: "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e",
};
const SMALL: Asset = Asset {
    repo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
    file: "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    bytes: 4683073536,
    hash: "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c",
};
fn weights(home: &Path, model: &str, vision: bool, mtp: bool) -> Result<()> {
    let is_27b = matches!(model, "27b" | "27b-q6");
    ensure!(
        is_27b || !vision && !mtp,
        "The vision and MTP options belong to the 27B model (Qwen4-35B-A3B includes MTP built in)"
    );
    let (folder, mut assets) = match model {
        "35b" | "qwen4" => ("Qwen4-35B-A3B", vec![QWEN4_ENGRAM_Q8, QWEN4_CORE]),
        "27b" => ("Qwen3.8-27B-Luma", vec![LARGE]),
        "27b-q6" => ("Qwen3.8-27B-Luma", vec![LARGE_Q6]),
        _ => ("Qwen2.5-Coder-7B", vec![SMALL]),
    };
    if vision {
        assets.push(VISION)
    }
    if mtp {
        assets.push(MTP)
    }
    let dir = home.join("models").join(folder);
    fs::create_dir_all(&dir)?;
    let _lock = lock(&dir)?;
    let client = client()?;
    for asset in assets {
        let path = dir.join(asset.file);
        fs::create_dir_all(path.parent().unwrap())?;
        let control = path.with_added_extension("aria2");
        ensure!(
            !control.try_exists()?,
            "An aria2 download is pending for {}",
            path.display()
        );
        let original = match fs::symlink_metadata(&path) {
            Ok(meta) => {
                ensure!(
                    meta.is_file() && !crate::linked(&meta),
                    "Expected a regular model file at {}",
                    path.display()
                );
                let digest = checksum(&path)?;
                if meta.len() == asset.bytes && digest == asset.hash {
                    println!("{} verified.", path.display());
                    continue;
                }
                ensure!(
                    crate::ui::confirm(&format!(
                        "Replace {} after verifying the new download?",
                        path.display()
                    ))?,
                    "Cancelled"
                );
                Some(digest)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(err.into()),
        };
        // Keep the existing partial filename so interrupted installations can resume.
        let partial = path.with_extension("gguf.part");
        if let Ok(meta) = fs::symlink_metadata(&partial) {
            ensure!(
                meta.is_file() && !crate::linked(&meta),
                "Expected a regular download file at {}",
                partial.display()
            );
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&partial)?;
        let start = file.metadata()?.len();
        if start > asset.bytes {
            file.set_len(0)?;
        }
        let offset = file.seek(SeekFrom::End(0))?;
        println!(
            "Downloading {} from Hugging Face · {} MiB already present",
            asset.file,
            offset >> 20
        );
        if offset < asset.bytes {
            let url = format!(
                "https://huggingface.co/{}/resolve/main/{}?download=true",
                asset.repo, asset.file
            );
            let mut req = client.get(&url);
            if offset > 0 {
                req = req.header("Range", format!("bytes={offset}-"));
            }
            let mut resp = req.send()?;
            if offset > 0 && resp.status().as_u16() == 416 {
                resp = client.get(&url).send()?;
                resp = resp.error_for_status()?;
                ensure!(
                    resp.status().as_u16() == 200,
                    "Expected a complete replacement download"
                );
            }
            resp = resp.error_for_status()?;
            if resp.status().as_u16() == 206 {
                ensure!(
                    resp.headers()
                        .get("content-range")
                        .and_then(|h| h.to_str().ok())
                        .is_some_and(|s| s.starts_with(&format!("bytes {offset}-"))),
                    "Server returned a different byte range"
                );
            } else {
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
            }
            let mut buf = vec![0; 256 * 1024];
            let mut downloaded = file.stream_position()?;
            let mut notice = std::time::Instant::now();
            loop {
                ensure!(
                    !crate::interrupted(),
                    "Download paused. Run the same command to resume."
                );
                let n = resp.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                downloaded += n as u64;
                ensure!(downloaded <= asset.bytes, "Download exceeds expected size");
                file.write_all(&buf[..n])?;
                if notice.elapsed() >= Duration::from_secs(10) {
                    println!(
                        "  {:.1}% · {} MiB",
                        downloaded as f64 * 100. / asset.bytes as f64,
                        downloaded >> 20
                    );
                    notice = std::time::Instant::now();
                }
            }
        }
        file.sync_all()?;
        ensure!(
            file.metadata()?.len() == asset.bytes,
            "Incomplete download; run again to resume"
        );
        drop(file);
        if checksum(&partial)? != asset.hash {
            fs::remove_file(partial)?;
            bail!("Model checksum mismatch. Run the download again.");
        }
        ensure!(
            !control.try_exists()?,
            "An aria2 download started for {}",
            path.display()
        );
        if let Some(digest) = original {
            let meta = fs::symlink_metadata(&path)?;
            ensure!(
                meta.is_file() && !crate::linked(&meta) && checksum(&path)? == digest,
                "Existing model changed during download. Verified download is at {}",
                partial.display()
            );
            fs::rename(&partial, &path)?;
        } else {
            let mut staged = tempfile::TempPath::try_from_path(&partial)?;
            staged.disable_cleanup(true);
            staged.persist_noclobber(&path).with_context(|| {
                format!(
                    "Could not install model. Verified download is at {}",
                    partial.display()
                )
            })?;
        }
        println!("Verified {}", path.display());
    }
    Ok(())
}
fn plain(home: &Path, opt: &Options) -> Result<()> {
    let model = Model::inspect(model::resolve(home, &opt.model)?, opt)?;
    let exe = home.join("runtime/llama.cpp/llama-cli.exe");
    ensure!(exe.is_file(), "Install llama.cpp with luma install-runtime");
    let reasoning_on = model.reasoning && !matches!(opt.reasoning_effort.as_str(), "none" | "off");
    let prompt = format!(
        "You are Luma, a local assistant powered by {:?}. When asked which model you are, give that name. Be clear, practical, and concise.",
        model.name
    );
    let mut cmd = Command::new(exe);
    crate::runtime::configure_model(&mut cmd, opt, &model);
    cmd.args([
        "--simple-io",
        "--system-prompt",
        &prompt,
        "--verbosity",
        "1",
        "--no-log-prefix",
        "--no-log-timestamps",
        "--log-colors",
        "off",
        "--no-display-prompt",
        "--reasoning",
        if reasoning_on { "on" } else { "off" },
        "--temp",
        &model.temp.to_string(),
        "--top-p",
        &model.top_p.to_string(),
        "--top-k",
        &model.top_k.to_string(),
    ]);
    if reasoning_on {
        cmd.args([
            "--reasoning-effort",
            model.template_effort(&opt.reasoning_effort),
        ]);
        let budget = opt.reasoning_budget();
        if budget > 0 {
            cmd.args(["--reasoning-budget", &budget.to_string()]);
        }
    }
    println!("{} · plain local chat", safe(&model.name));
    ensure!(cmd.status()?.success(), "Plain chat process stopped");
    Ok(())
}
#[cfg(windows)]
fn install_command(home: &Path) -> Result<()> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        HWND_BROADCAST, SMTO_ABORTIFHUNG, SendMessageTimeoutW, WM_SETTINGCHANGE,
    };
    use winreg::{
        RegKey, RegValue,
        enums::{HKEY_CURRENT_USER, REG_EXPAND_SZ, REG_SZ},
    };
    let bin =
        std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA").context("Missing LOCALAPPDATA")?)
            .join("Programs")
            .join("LocalAssistant")
            .join("bin");
    fs::create_dir_all(&bin)?;
    let _lock = lock(&bin)?;
    let exe = dunce::canonicalize(std::env::current_exe()?)?;
    let home = dunce::canonicalize(home)?;
    let shim = format!(
        "@echo off\r\n\"{}\" --home \"{}\" %*\r\nexit /b %ERRORLEVEL%\r\n",
        exe.display().to_string().replace('%', "%%"),
        home.display().to_string().replace('%', "%%")
    );
    for name in ["luma.cmd", "local-assistant.cmd"] {
        let path = bin.join(name);
        let replace = match fs::symlink_metadata(&path) {
            Ok(meta) => {
                ensure!(
                    meta.is_file() && !crate::linked(&meta),
                    "Expected a regular file at {}",
                    path.display()
                );
                if meta.len() == shim.len() as u64 && fs::read(&path)? == shim.as_bytes() {
                    continue;
                }
                ensure!(
                    crate::ui::confirm(&format!(
                        "Replace the existing command at {}?",
                        path.display()
                    ))?,
                    "Installation cancelled"
                );
                true
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        let mut staged = tempfile::NamedTempFile::new_in(&bin)?;
        staged.write_all(shim.as_bytes())?;
        staged.as_file().sync_all()?;
        if replace {
            staged.persist(&path)?;
        } else {
            staged.persist_noclobber(&path)?;
        }
    }
    let (env, _) = RegKey::predef(HKEY_CURRENT_USER).create_subkey("Environment")?;
    // Read the unexpanded registry data so existing %VARIABLE% entries survive.
    let (old, path_type) = match env.get_raw_value("Path") {
        Ok(v) => {
            ensure!(
                matches!(v.vtype, REG_SZ | REG_EXPAND_SZ) && v.bytes.len() % 2 == 0,
                "Unexpected registry type or encoding for the user PATH"
            );
            (
                String::from_utf16(
                    &v.bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| u16::from_le_bytes(*b))
                        .take_while(|n| *n != 0)
                        .collect::<Vec<_>>(),
                )?,
                v.vtype,
            )
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => (String::new(), REG_EXPAND_SZ),
        Err(e) => return Err(e.into()),
    };
    if !old
        .split(';')
        .any(|s| crate::same_path(Path::new(s.trim_end_matches('\\')), &bin))
    {
        let path = format!("{};{}", old.trim_end_matches(';'), bin.display())
            .trim_start_matches(';')
            .to_owned();
        let value = path
            .encode_utf16()
            .chain([0])
            .flat_map(u16::to_le_bytes)
            .collect();
        env.set_raw_value(
            "Path",
            &RegValue {
                vtype: path_type,
                bytes: value,
            },
        )?;
        let name: Vec<_> = "Environment".encode_utf16().chain([0]).collect();
        unsafe {
            SendMessageTimeoutW(
                HWND_BROADCAST,
                WM_SETTINGCHANGE,
                0,
                name.as_ptr() as isize,
                SMTO_ABORTIFHUNG,
                2000,
                std::ptr::null_mut(),
            );
        }
    }
    println!("Installed luma and local-assistant. Reopen your terminal to use them.");
    Ok(())
}
#[cfg(not(windows))]
fn install_command(_: &Path) -> Result<()> {
    bail!("The command installer is for Windows. Run the release binary directly.")
}
