use crate::Options;
use crate::gguf::{QuantInfo, QuantTier};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::LazyLock,
};
use walkdir::WalkDir;

// Total device memory is stable across model selections in a session.
static VRAM_MIB: LazyLock<u64> = LazyLock::new(|| {
    let smi = std::env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join("System32/nvidia-smi.exe"))
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::var_os("ProgramFiles")
                .map(|root| PathBuf::from(root).join("NVIDIA Corporation/NVSMI/nvidia-smi.exe"))
                .filter(|p| p.is_file())
        });
    smi.and_then(|exe| {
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
    .unwrap_or(0)
});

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
                && !name.contains("dflash")
                && !name.contains("draft")
                && !name.contains("engram")
                && !crate::gguf::is_secondary_shard(&name)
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
        "uncensored" | "abliterated" | "obliterated" | "heretic" | "dealignai" => {
            "uncensored".into()
        }
        "normal" | "standard" | "base" | "ud" => {
            models.retain(|p| !crate::gguf::is_uncensored_variant(p, ""));
            "ud-q4_k_xl".into()
        }
        "qwen4" | "35b" | "a3b" | "qwen35b" => "qwen4-35b-a3b".into(),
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
        if n.contains("qwen4-35b-a3b") && n.contains("ud-q4_k_xl") {
            0
        } else if n.contains("qwen4-35b-a3b") {
            1
        } else if n == "qwen3.8-27b-ud-q4_k_xl.gguf" || n == "qwen3.8-27b-q4_k_m-imatrix.gguf" {
            2
        } else if n == "qwen2.5-coder-7b-instruct-q4_k_m.gguf" {
            3
        } else {
            4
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
    pub ple_path: Option<PathBuf>,
    pub draft_path: Option<PathBuf>,
    pub name: String,
    pub arch: String,
    pub family: String,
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
    pub tier: QuantTier,
    pub size_bytes: u64,
    pub core_size_bytes: u64,
    pub block_count: u64,
    pub expert_count: u64,
    pub expert_used_count: u64,
    pub vram_mib: u64,
    pub gpu_reserve_mib: u32,
    pub supported_efforts: Vec<String>,
}

impl Model {
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }

    pub fn estimate_tok_s(&self, kv_cache: &str) -> f64 {
        self.estimate_for_bytes(self.core_size_bytes, kv_cache)
    }

    pub fn estimate_quant_tok_s(&self, target_bpw: f64, kv_cache: &str) -> f64 {
        let ratio = (target_bpw / self.bpw.max(1.0)).clamp(0.25, 4.0);
        self.estimate_for_bytes(((self.core_size_bytes as f64) * ratio) as u64, kv_cache)
    }

    fn estimate_for_bytes(&self, bytes: u64, kv_cache: &str) -> f64 {
        if self.is_moe() {
            let mtp_draft = if self.spec == "draft-mtp" {
                if self.arch == "qwen4exp" { 2 } else { 3 }
            } else {
                0
            };
            return crate::gguf::estimate_moe_decode_tps(
                bytes,
                self.expert_count,
                self.expert_used_count,
                self.vram_mib,
                self.gpu_reserve_mib as u64,
                self.threads.unwrap_or(6) as u16,
                kv_cache,
                mtp_draft,
                &self.arch,
                self.ctx,
            );
        }
        let mtp_draft = if self.spec == "draft-mtp" {
            if self.resident { 3 } else { 1 }
        } else {
            0
        };
        crate::gguf::estimate_decode_tps(
            bytes,
            self.block_count,
            self.vram_mib,
            self.gpu_reserve_mib as u64,
            None,
            self.threads.unwrap_or(8) as u16,
            kv_cache,
            mtp_draft,
        )
    }

    pub fn template_effort(&self, effort: &str) -> &'static str {
        crate::gguf::map_effort_for_template(effort, &self.supported_efforts)
    }

    pub fn inspect(path: PathBuf, opt: &Options) -> Result<Self> {
        let metadata = crate::gguf::inspect(&path)
            .with_context(|| format!("Cannot read {}", path.display()))?;
        let get = |key: &str| metadata.fields.get(key).unwrap_or(&Value::Null);
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let file_name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let mut name: String = get("general.name")
            .as_str()
            .unwrap_or(&stem)
            .chars()
            .filter(|c| !c.is_control())
            .take(128)
            .collect();
        let uncensored = crate::gguf::is_uncensored_variant(&path, &name);
        if uncensored
            && !name.to_ascii_lowercase().contains("uncensored")
            && !name.to_ascii_lowercase().contains("abliterat")
        {
            name.push_str(" Uncensored");
        }
        let basename = get("general.basename").as_str().unwrap_or("").trim();
        let size_label = get("general.size_label").as_str().unwrap_or("").trim();
        let mut family = if !basename.is_empty() && !size_label.is_empty() {
            format!("{basename}-{size_label}").to_ascii_lowercase()
        } else {
            name.to_ascii_lowercase()
        };
        if uncensored && !family.contains("uncensored") {
            family.push_str("-uncensored");
        }
        let arch = get("general.architecture")
            .as_str()
            .unwrap_or("")
            .to_owned();
        let template = get("tokenizer.chat_template").as_str().unwrap_or("");
        let reasoning = if !template.is_empty() {
            template.contains("<think>") || template.contains("enable_thinking")
        } else {
            ["qwen3", "qwen4", "thinking", "reasoning", "deepseek-r1"]
                .iter()
                .any(|s| stem.to_lowercase().contains(s))
        };
        let supported_efforts = crate::gguf::detect_supported_efforts(template);
        let block_count = get(&format!("{arch}.block_count"))
            .as_u64()
            .filter(|n| *n > 0)
            .unwrap_or(32);
        let expert_count = get(&format!("{arch}.expert_count")).as_u64().unwrap_or(0);
        let expert_used_count = get(&format!("{arch}.expert_used_count"))
            .as_u64()
            .unwrap_or(0);
        let quant_info = QuantInfo::detect(get("general.file_type").as_u64(), &file_name);
        let ple_path = metadata.ple_path;
        let core_size_bytes = metadata.core_bytes;
        let size = core_size_bytes.saturating_add(metadata.engram_bytes);
        let vram = *VRAM_MIB;
        let resident = core_size_bytes <= vram.saturating_mul(1024 * 1024) * 4 / 5;
        let trained = get(&format!("{arch}.context_length"))
            .as_u64()
            .filter(|n| *n > 0)
            .unwrap_or(u64::MAX);
        let default_ctx = if arch == "qwen4exp" {
            32768
        } else if resident {
            8192
        } else {
            16384
        };
        let ctx = (opt.context_length.unwrap_or(default_ctx) as usize).min(trained as usize);
        let builtin_mtp = get(&format!("{arch}.nextn_predict_layers"))
            .as_u64()
            .unwrap_or(0)
            > 0;
        let draft_path = opt.draft_model.clone();
        let mtp = builtin_mtp || draft_path.is_some();
        let spec = match opt.speculative.as_str() {
            "auto" if mtp => "draft-mtp",
            "auto" => "none",
            "draft-mtp" if !mtp => bail!("This model needs an MTP draft file"),
            s => s,
        }
        .into();
        let threads = opt.cpu_threads.or_else(|| {
            (!resident).then(|| {
                let logical = std::thread::available_parallelism().map_or(8, usize::from);
                if expert_count > 1 {
                    (logical / 2).max(4)
                } else {
                    (logical * 2 / 3).max(1)
                }
            })
        });
        Ok(Self {
            path,
            ple_path,
            draft_path,
            name,
            arch,
            family,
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
            quant: quant_info.label,
            bpw: quant_info.bpw,
            tier: quant_info.tier,
            size_bytes: size,
            core_size_bytes,
            block_count,
            expert_count,
            expert_used_count,
            vram_mib: vram,
            gpu_reserve_mib: opt.gpu_reserve_mib,
            supported_efforts,
        })
    }
}

pub fn installed(home: &Path, opt: &Options) -> Vec<Model> {
    discover(home)
        .into_iter()
        .filter_map(|p| Model::inspect(p, opt).ok())
        .collect()
}

/// Auto-select the best installed GGUF in the active model's family for the requested effort tier.
pub fn model_for_effort(
    home: &Path,
    effort: &str,
    current: &Model,
    opt: &Options,
) -> Option<Model> {
    let mut family: Vec<Model> = installed(home, opt)
        .into_iter()
        .filter(|m| m.family == current.family)
        .collect();
    if family.len() <= 1 {
        return None;
    }
    let imat_rank = |m: &Model| {
        let lower = m
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        usize::from(!(lower.contains("imat") || lower.contains("ud-")))
    };
    let chosen_idx = match effort {
        "off" | "none" | "low" => family
            .iter()
            .enumerate()
            .filter(|(_, m)| m.tier == QuantTier::Low)
            .min_by(|(_, a), (_, b)| {
                imat_rank(a)
                    .cmp(&imat_rank(b))
                    .then_with(|| (a.bpw - 4.95).abs().total_cmp(&(b.bpw - 4.95).abs()))
            })
            .map(|(i, _)| i),
        "high" => family
            .iter()
            .enumerate()
            .filter(|(_, m)| m.tier == QuantTier::High)
            .min_by(|(_, a), (_, b)| {
                let rank = |m: &Model| {
                    let q = m.quant.to_ascii_uppercase();
                    if q.contains("Q8") {
                        0
                    } else if q.contains("Q6") {
                        1
                    } else {
                        2
                    }
                };
                rank(a)
                    .cmp(&rank(b))
                    .then_with(|| imat_rank(a).cmp(&imat_rank(b)))
                    .then_with(|| b.bpw.total_cmp(&a.bpw))
            })
            .map(|(i, _)| i),
        "medium" => family
            .iter()
            .enumerate()
            .filter(|(_, m)| m.tier == QuantTier::Medium)
            .min_by(|(_, a), (_, b)| {
                imat_rank(a)
                    .cmp(&imat_rank(b))
                    .then_with(|| b.bpw.total_cmp(&a.bpw))
            })
            .map(|(i, _)| i),
        _ => None,
    }?;
    Some(family.swap_remove(chosen_idx))
}
