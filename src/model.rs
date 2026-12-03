use crate::Options;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
};
use walkdir::WalkDir;

fn is_secondary_shard(name: &str) -> bool {
    // Match Hugging Face / llama.cpp multi-part suffixes like "-00002-of-00004.gguf".
    let Some(stem) = name.strip_suffix(".gguf") else {
        return false;
    };
    let Some((prefix, total)) = stem.rsplit_once("-of-") else {
        return false;
    };
    let Some((_, part)) = prefix.rsplit_once('-') else {
        return false;
    };
    total.len() == 5
        && part.len() == 5
        && total.bytes().all(|b| b.is_ascii_digit())
        && part.bytes().all(|b| b.is_ascii_digit())
        && part != "00001"
}
fn matches_needle(name: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let size_token = needle.ends_with('b')
        && needle.len() > 1
        && needle[..needle.len() - 1]
            .bytes()
            .all(|b| b.is_ascii_digit());
    if !size_token {
        return name.contains(needle);
    }
    name.match_indices(needle).any(|(idx, _)| {
        let prev_digit = idx > 0 && name.as_bytes()[idx - 1].is_ascii_digit();
        let next = idx + needle.len();
        let next_alnum = next < name.len() && name.as_bytes()[next].is_ascii_alphanumeric();
        !prev_digit && !next_alnum
    })
}
pub fn discover(home: &Path) -> Vec<PathBuf> {
    let mut models: Vec<_> = WalkDir::new(home.join("models"))
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.'))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| {
            let name = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            name.ends_with(".gguf")
                && !name.contains("mmproj")
                && !name.contains("mtp")
                && !is_secondary_shard(&name)
                && !p.with_extension("gguf.aria2").exists()
                && p.metadata().is_ok_and(|m| m.len() >= 100 * 1024 * 1024)
        })
        .collect();
    models.sort();
    models
}
pub fn resolve(home: &Path, target: &str) -> Result<PathBuf> {
    let target = target.trim_matches(['"', '\'']);
    let path = Path::new(target);
    if path.is_file() {
        ensure!(
            path.extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
                && !path.with_extension("gguf.aria2").exists(),
            "Choose a completed GGUF file"
        );
        return Ok(dunce::canonicalize(path)?);
    }
    let mut models = discover(home);
    let needle = match target.to_lowercase().as_str() {
        "auto" => String::new(),
        "qwen3" | "qwen3.8" | "3.8" | "qwen27b" => "27b".into(),
        "coder" | "qwen7b" | "qwen2.5" | "qwen2.5-coder" => "7b".into(),
        n => n.to_owned(),
    };
    models.sort_by_key(|p| {
        let n = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        if n == "qwen3.8-27b-ud-q4_k_xl.gguf" {
            0
        } else if n == "qwen2.5-coder-7b-instruct-q4_k_m.gguf" {
            1
        } else {
            2
        }
    });
    models
        .into_iter()
        .find(|p| {
            let n = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            matches_needle(&n, &needle)
        })
        .with_context(|| {
            format!("Model '{target}' unavailable. Download a GGUF or pass --model <path>.")
        })
}

#[derive(Clone)]
pub struct Model {
    pub path: PathBuf,
    pub name: String,
    pub ctx: usize,
    pub reasoning: bool,
    pub spec: String,
    pub threads: Option<usize>,
    pub resident: bool,
    pub temp: f64,
    pub top_p: f64,
    pub top_k: u64,
}
impl Model {
    pub fn inspect(path: PathBuf, opt: &Options) -> Result<Self> {
        let m = crate::gguf::metadata(&path, None)
            .with_context(|| format!("Cannot read {}", path.display()))?;
        let get = |key: &str| m.get(key).unwrap_or(&Value::Null);
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let name = get("general.name").as_str().unwrap_or(&stem).to_owned();
        let arch = get("general.architecture").as_str().unwrap_or("");
        let reasoning = get("tokenizer.chat_template").as_str().map_or_else(
            || {
                ["qwen3", "thinking", "reasoning", "deepseek-r1"]
                    .iter()
                    .any(|s| stem.to_lowercase().contains(s))
            },
            |t| t.contains("<think>") || t.contains("enable_thinking"),
        );
        let size = path.metadata()?.len();
        let smi = std::env::var_os("SystemRoot")
            .map(|root| PathBuf::from(root).join("System32/nvidia-smi.exe"))
            .filter(|p| p.is_file())
            .or_else(|| {
                std::env::var_os("ProgramFiles")
                    .map(|root| PathBuf::from(root).join("NVIDIA Corporation/NVSMI/nvidia-smi.exe"))
                    .filter(|p| p.is_file())
            });
        let vram = smi
            .and_then(|exe| {
                let mut cmd = Command::new(exe);
                cmd.args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    cmd.creation_flags(0x08000000);
                }
                cmd.output().ok()
            })
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter_map(|s| s.trim().parse::<u64>().ok())
                    .max()
            })
            .unwrap_or(0);
        let resident = size <= vram.saturating_mul(1024 * 1024) * 4 / 5;
        let trained = get(&format!("{arch}.context_length"))
            .as_u64()
            .filter(|n| *n > 0)
            .unwrap_or(u64::MAX);
        let ctx = (opt
            .context_length
            .unwrap_or(if resident { 8192 } else { 16384 }) as usize)
            .min(trained as usize);
        let mtp = get(&format!("{arch}.nextn_predict_layers"))
            .as_u64()
            .unwrap_or(0)
            > 0
            || opt.draft_model.is_some();
        let spec = match opt.speculative.as_str() {
            "auto" if mtp => "draft-mtp",
            "auto" => "none",
            "draft-mtp" if !mtp => bail!("This model needs an MTP draft file"),
            s => s,
        }
        .into();
        let threads = opt.cpu_threads.or_else(|| {
            (!resident).then(|| {
                (std::thread::available_parallelism().map_or(6, usize::from) * 2 / 3).max(1)
            })
        });
        Ok(Self {
            path,
            name,
            ctx,
            reasoning,
            spec,
            threads,
            resident,
            temp: get("general.sampling.temp")
                .as_f64()
                .unwrap_or(if reasoning { 1.0 } else { 0.2 }),
            top_p: get("general.sampling.top_p")
                .as_f64()
                .unwrap_or(if reasoning { 0.95 } else { 0.9 }),
            top_k: get("general.sampling.top_k")
                .as_u64()
                .unwrap_or(if reasoning { 20 } else { 40 }),
        })
    }
}
