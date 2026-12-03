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
    pub quant: String,
    pub bpw: f64,
    pub size_bytes: u64,
    pub block_count: u64,
    pub vram_mib: u64,
    pub supported_efforts: Vec<String>,
}

fn detect_quant(file_type: Option<u64>, file_name: &str) -> (String, f64) {
    let from_ft = file_type.and_then(|ft| match ft {
        0 => Some(("F32", 32.0)),
        1 => Some(("F16", 16.0)),
        2 => Some(("Q4_0", 4.5)),
        3 => Some(("Q4_1", 5.0)),
        7 => Some(("Q8_0", 8.5)),
        8 => Some(("Q5_0", 5.5)),
        9 => Some(("Q5_1", 6.0)),
        10 => Some(("Q2_K", 3.0)),
        11 => Some(("Q3_K_S", 3.5)),
        12 => Some(("Q3_K_M", 3.9)),
        13 => Some(("Q3_K_L", 4.3)),
        14 => Some(("Q4_K_S", 4.6)),
        15 => Some(("Q4_K_M", 4.95)),
        16 => Some(("Q5_K_S", 5.5)),
        17 => Some(("Q5_K_M", 5.7)),
        18 => Some(("Q6_K", 6.6)),
        25 => Some(("IQ4_NL", 4.5)),
        30 => Some(("IQ4_XS", 4.3)),
        32 => Some(("BF16", 16.0)),
        _ => None,
    });
    let upper = file_name.to_ascii_uppercase();
    let from_name = [
        ("UD-Q8_K_XL", 8.5),
        ("UD-Q6_K_XL", 6.7),
        ("UD-Q4_K_XL", 5.1),
        ("Q8_0", 8.5),
        ("Q6_K", 6.6),
        ("Q5_K_M", 5.7),
        ("Q4_K_M", 4.95),
        ("Q4_0", 4.5),
        ("Q3_K_M", 3.9),
        ("BF16", 16.0),
    ]
    .into_iter()
    .find(|(tag, _)| upper.contains(tag));
    match (from_name, from_ft) {
        (Some((t, b)), _) if t.starts_with("UD-") => (t.to_owned(), b),
        (_, Some((t, b))) => (t.to_owned(), b),
        (Some((t, b)), None) => (t.to_owned(), b),
        (None, None) => ("GGUF".to_owned(), 5.0),
    }
}

impl Model {
    pub fn estimate_tok_s(&self, kv_cache: &str) -> f64 {
        self.estimate_for_bytes(self.size_bytes, kv_cache)
    }

    pub fn estimate_quant_tok_s(&self, target_bpw: f64, kv_cache: &str) -> f64 {
        let ratio = (target_bpw / self.bpw.max(1.0)).clamp(0.25, 4.0);
        self.estimate_for_bytes(((self.size_bytes as f64) * ratio) as u64, kv_cache)
    }

    fn estimate_for_bytes(&self, bytes: u64, kv_cache: &str) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        let blocks = self.block_count.max(1) as f64;
        let size_gb = bytes as f64 / 1_000_000_000.0;
        let size_mib = bytes as f64 / (1024.0 * 1024.0);
        let gpu_layers = if self.vram_mib > 750 {
            let reserve = match kv_cache {
                "q4_0" => 680.0,
                "q8_0" => 850.0,
                _ => 1150.0,
            };
            let avail = (self.vram_mib as f64 - reserve).max(0.0);
            let per_layer = (size_mib / blocks).max(1.0);
            (avail / per_layer).floor().min(blocks)
        } else {
            0.0
        };
        let gpu_frac = (gpu_layers / blocks).clamp(0.0, 1.0);
        let cpu_bw = 54.0;
        let gpu_bw = if self.vram_mib >= 16_000 {
            420.0
        } else if self.vram_mib >= 10_000 {
            260.0
        } else {
            165.0
        };
        let sec = (size_gb * (1.0 - gpu_frac)) / cpu_bw + (size_gb * gpu_frac) / gpu_bw;
        if sec <= 0.0 {
            return 0.0;
        }
        let kv_factor = match kv_cache {
            "q4_0" => 1.03,
            "q8_0" => 1.00,
            _ => 0.96,
        };
        let mtp = if self.spec == "draft-mtp" { 1.28 } else { 1.0 };
        ((1.0 / sec) * kv_factor * mtp).clamp(0.2, 500.0)
    }

    pub fn template_effort(&self, effort: &str) -> &'static str {
        match effort {
            "low" => "low",
            "medium" => "medium",
            "high" => {
                if self.supported_efforts.iter().any(|s| s == "high") {
                    "high"
                } else if self.supported_efforts.iter().any(|s| s == "xhigh") {
                    "xhigh"
                } else {
                    "high"
                }
            }
            _ => "low",
        }
    }

    pub fn inspect(path: PathBuf, opt: &Options) -> Result<Self> {
        let m = crate::gguf::metadata(&path, None)
            .with_context(|| format!("Cannot read {}", path.display()))?;
        let get = |key: &str| m.get(key).unwrap_or(&Value::Null);
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let file_name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let name = get("general.name").as_str().unwrap_or(&stem).to_owned();
        let arch = get("general.architecture").as_str().unwrap_or("");
        let template = get("tokenizer.chat_template").as_str().unwrap_or("");
        let reasoning = if !template.is_empty() {
            template.contains("<think>") || template.contains("enable_thinking")
        } else {
            ["qwen3", "thinking", "reasoning", "deepseek-r1"]
                .iter()
                .any(|s| stem.to_lowercase().contains(s))
        };
        let mut supported_efforts = Vec::new();
        for level in ["low", "medium", "high", "xhigh", "max"] {
            if template.contains(&format!("'{level}'")) || template.contains(&format!("\"{level}\""))
            {
                supported_efforts.push(level.to_owned());
            }
        }
        let block_count = get(&format!("{arch}.block_count"))
            .as_u64()
            .filter(|n| *n > 0)
            .unwrap_or(32);
        let (quant, bpw) = detect_quant(get("general.file_type").as_u64(), &file_name);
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
            quant,
            bpw,
            size_bytes: size,
            block_count,
            vram_mib: vram,
            supported_efforts,
        })
    }
}
