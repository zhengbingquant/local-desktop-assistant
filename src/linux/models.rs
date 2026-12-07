//! Local GGUF discovery, quantization metadata, effort profiles, and throughput estimation.
pub use crate::gguf::{QuantInfo, QuantTier};
use crate::settings::{Settings, data_dir};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, ValueEnum, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    #[default]
    Off,
    Low,
    Medium,
    High,
}

impl Effort {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" | "disabled" => Ok(Self::Off),
            "low" | "l" | "fast" | "q4" => Ok(Self::Low),
            "medium" | "med" | "m" | "balanced" => Ok(Self::Medium),
            "high" | "h" | "xhigh" | "max" | "deep" | "q8" => Ok(Self::High),
            other => bail!("Unknown effort {other:?}. Choose off, low, medium, or high."),
        }
    }

    pub fn thinking_enabled(self) -> bool {
        self != Self::Off
    }

    pub fn kv_cache_type(self) -> &'static str {
        // q8_0 preserves attention and long-context quality while fitting the same GPU layers
        // on hybrid models (e.g. Qwen3.8-27B) and avoiding unnecessary server reloads across efforts.
        let _ = self;
        "q8_0"
    }

    /// Map our user-facing effort level onto the exact token accepted by the GGUF's Jinja template.
    pub fn template_value(self, supported: &[String]) -> Option<&'static str> {
        match self {
            Self::Off => None,
            other => Some(crate::gguf::map_effort_for_template(other.label(), supported)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub size_bytes: u64,
    pub core_size_bytes: u64,
    pub engram_size_bytes: u64,
    pub ple_path: Option<PathBuf>,
    pub draft_path: Option<PathBuf>,
    pub name: String,
    pub arch: String,
    pub family: String,
    pub block_count: u64,
    pub expert_count: u64,
    pub expert_used_count: u64,
    pub context_length: u64,
    pub has_mtp: bool,
    pub supports_thinking: bool,
    pub supported_efforts: Vec<String>,
    pub quant: QuantInfo,
    pub sampling_temp: Option<f64>,
    pub sampling_top_p: Option<f64>,
    pub sampling_top_k: Option<u64>,
}

impl ModelInfo {
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }

    pub fn inspect(path: &Path) -> Result<Self> {
        let _meta = fs::metadata(path)
            .with_context(|| format!("Cannot inspect model {}", path.display()))?;
        let file_name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let fields = crate::gguf::metadata(path, None)
            .with_context(|| format!("Cannot read GGUF metadata from {}", path.display()))?;
        let get = |k: &str| fields.get(k).unwrap_or(&Value::Null);

        let mut name: String = get("general.name")
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&stem)
            .chars()
            .filter(|c| !c.is_control())
            .take(128)
            .collect();
        let uncensored = crate::gguf::is_uncensored_variant(path, &name);
        if uncensored && !name.to_ascii_lowercase().contains("uncensored") && !name.to_ascii_lowercase().contains("abliterat") {
            name.push_str(" Uncensored");
        }
        let arch = get("general.architecture")
            .as_str()
            .unwrap_or("")
            .to_owned();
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

        let block_count = get(&format!("{arch}.block_count"))
            .as_u64()
            .filter(|&n| n > 0)
            .unwrap_or(32);
        let expert_count = get(&format!("{arch}.expert_count")).as_u64().unwrap_or(0);
        let expert_used_count = get(&format!("{arch}.expert_used_count"))
            .as_u64()
            .unwrap_or(0);
        let context_length = get(&format!("{arch}.context_length"))
            .as_u64()
            .filter(|&n| n > 0)
            .unwrap_or(16384);
        let has_mtp = get(&format!("{arch}.nextn_predict_layers"))
            .as_u64()
            .unwrap_or(0)
            > 0;
        let draft_path = None;

        let template = get("tokenizer.chat_template").as_str().unwrap_or("");
        let supports_thinking = if !template.is_empty() {
            template.contains("<think>") || template.contains("enable_thinking")
        } else {
            let lower = stem.to_ascii_lowercase();
            ["qwen3", "qwen4", "thinking", "reasoning", "deepseek-r1"]
                .iter()
                .any(|k| lower.contains(k))
        };

        let supported_efforts = crate::gguf::detect_supported_efforts(template);
        let file_type = get("general.file_type").as_u64();
        let quant = QuantInfo::detect(file_type, &file_name);
        let sampling_temp = get("general.sampling.temp").as_f64();
        let sampling_top_p = get("general.sampling.top_p").as_f64();
        let sampling_top_k = get("general.sampling.top_k").as_u64();
        let ple_path = crate::gguf::find_external_ple(path, &arch);
        let (core_size_bytes, engram_size_bytes) =
            crate::gguf::model_byte_breakdown(path, &arch, ple_path.as_deref());
        let size_bytes = core_size_bytes.saturating_add(engram_size_bytes);

        Ok(Self {
            path: path.to_path_buf(),
            file_name,
            size_bytes,
            core_size_bytes,
            engram_size_bytes,
            ple_path,
            draft_path,
            name,
            arch,
            family,
            block_count,
            expert_count,
            expert_used_count,
            context_length,
            has_mtp,
            supports_thinking,
            supported_efforts,
            quant,
            sampling_temp,
            sampling_top_p,
            sampling_top_k,
        })
    }

    pub fn size_gib(&self) -> f64 {
        self.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn fallback(path: &Path) -> Self {
        let file_name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let quant = QuantInfo::detect(None, &file_name);
        let len = fs::metadata(path).map_or(0, |m| m.len());
        Self {
            path: path.to_path_buf(),
            file_name,
            size_bytes: len,
            core_size_bytes: len,
            engram_size_bytes: 0,
            ple_path: None,
            draft_path: None,
            name: stem.clone(),
            arch: String::new(),
            family: stem.to_ascii_lowercase(),
            block_count: 32,
            expert_count: 0,
            expert_used_count: 0,
            context_length: 16384,
            has_mtp: false,
            supports_thinking: true,
            supported_efforts: vec!["low".into(), "high".into(), "xhigh".into()],
            quant,
            sampling_temp: None,
            sampling_top_p: None,
            sampling_top_k: None,
        }
    }
}

fn collect_ggufs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() && depth > 0 {
            collect_ggufs(&path, depth - 1, out);
        } else if meta.is_file() {
            let lower = name.to_ascii_lowercase();
            let mut aria2 = path.as_os_str().to_os_string();
            aria2.push(".aria2");
            let mut partial = path.as_os_str().to_os_string();
            partial.push(".partial");
            if lower.ends_with(".gguf")
                && !lower.contains("mmproj")
                && !lower.contains("mtp")
                && !lower.contains("dflash")
                && !lower.contains("draft")
                && !lower.contains("engram")
                && !crate::gguf::is_secondary_shard(&lower)
                && !Path::new(&aria2).exists()
                && !Path::new(&partial).exists()
                && meta.len() >= 100 * 1024 * 1024
            {
                out.push(path);
            }
        }
    }
}

/// Discover all usable local GGUF models from `<data_dir>/models` and the configured model's directory.
pub fn discover(settings: &Settings) -> Vec<ModelInfo> {
    let mut dirs = Vec::new();
    if let Ok(data) = data_dir() {
        dirs.push(data.join("models"));
    }
    if let Some(parent) = settings.model_file.parent() {
        dirs.push(parent.to_path_buf());
    }
    let mut paths = Vec::new();
    let mut seen_dirs = HashSet::new();
    for dir in dirs {
        let key = fs::canonicalize(&dir).unwrap_or(dir.clone());
        if seen_dirs.insert(key) {
            collect_ggufs(&dir, 2, &mut paths);
        }
    }
    if settings.model_file.is_file() {
        paths.push(settings.model_file.clone());
    }
    for extra in [&settings.low_effort_model, &settings.high_effort_model]
        .into_iter()
        .flatten()
    {
        if extra.is_file() {
            paths.push(extra.clone());
        }
    }

    let mut seen_files = HashSet::new();
    let mut models = Vec::new();
    for path in paths {
        let canonical = fs::canonicalize(&path).unwrap_or(path);
        if !seen_files.insert(canonical.clone()) {
            continue;
        }
        if let Ok(info) = ModelInfo::inspect(&canonical) {
            models.push(info);
        }
    }
    models.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then_with(|| a.quant.bpw.total_cmp(&b.quant.bpw))
            .then_with(|| a.file_name.cmp(&b.file_name))
    });
    models
}

pub fn resolve_arg(arg: &str, models: &[ModelInfo]) -> Result<ModelInfo> {
    let clean = arg.trim().trim_matches(['"', '\'']);
    let candidate = Path::new(clean);
    if candidate.is_file() {
        ensure!(
            candidate
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
            "Choose a .gguf weights file"
        );
        let canonical = fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
        return ModelInfo::inspect(&canonical);
    }
    let lower_clean = clean.to_ascii_lowercase();
    if matches!(
        lower_clean.as_str(),
        "uncensored" | "abliterated" | "obliterated" | "heretic" | "dealignai" | "sc117"
    ) {
        if let Some(found) = models
            .iter()
            .find(|m| crate::gguf::is_uncensored_variant(&m.path, &m.name))
        {
            return Ok(found.clone());
        }
    }
    if matches!(lower_clean.as_str(), "normal" | "standard" | "base" | "ud") {
        if let Some(found) = models
            .iter()
            .find(|m| !crate::gguf::is_uncensored_variant(&m.path, &m.name))
        {
            return Ok(found.clone());
        }
    }
    let needle = match lower_clean.as_str() {
        "qwen4" | "35b" | "a3b" => "qwen4-35b-a3b".to_owned(),
        "qwen3" | "qwen3.8" | "27b" => "qwen3.8-27b".to_owned(),
        other => other.to_owned(),
    };
    if let Some(exact) = models.iter().find(|m| {
        let fname = m.file_name.to_ascii_lowercase();
        let stem = m
            .path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        fname == needle || stem == needle
    }) {
        return Ok(exact.clone());
    }
    let matches: Vec<&ModelInfo> = models
        .iter()
        .filter(|m| {
            m.file_name.to_ascii_lowercase().contains(&needle)
                || m.name.to_ascii_lowercase().contains(&needle)
                || m.quant.label.to_ascii_lowercase() == needle
        })
        .collect();
    match matches.as_slice() {
        [only] => Ok((*only).clone()),
        [] => bail!("No local GGUF model matches {clean:?}. Run /model to pick from installed models."),
        many => {
            let names = many
                .iter()
                .map(|m| m.file_name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            bail!("Multiple models match {clean:?}: {names}");
        }
    }
}

/// Choose the best installed GGUF for a requested effort level (keeping within the active model family).
pub fn model_for_effort<'a>(
    effort: Effort,
    current: &'a ModelInfo,
    all: &'a [ModelInfo],
    settings: &Settings,
) -> Option<&'a ModelInfo> {
    let explicit = match effort {
        Effort::Low | Effort::Off => settings.low_effort_model.as_deref(),
        Effort::High => settings.high_effort_model.as_deref(),
        Effort::Medium => None,
    };
    if let Some(target) = explicit {
        let canon = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
        if let Some(found) = all.iter().find(|m| m.path == canon) {
            return Some(found);
        }
    }

    let family: Vec<&ModelInfo> = all.iter().filter(|m| m.family == current.family).collect();
    if family.len() <= 1 {
        return None;
    }

    match effort {
        Effort::Low | Effort::Off => {
            // Prefer fast Q4-class quantizations (preferring imatrix/dynamic builds on ties).
            family
                .iter()
                .filter(|m| m.quant.tier == QuantTier::Low)
                .min_by(|a, b| {
                    let score = |bpw: f64| (bpw - 4.95).abs();
                    let imat = |m: &ModelInfo| {
                        let l = m.file_name.to_ascii_lowercase();
                        usize::from(!(l.contains("imat") || l.contains("ud-")))
                    };
                    imat(a)
                        .cmp(&imat(b))
                        .then_with(|| score(a.quant.bpw).total_cmp(&score(b.quant.bpw)))
                })
                .or_else(|| {
                    family
                        .iter()
                        .min_by(|a, b| a.quant.bpw.total_cmp(&b.quant.bpw))
                })
                .copied()
        }
        Effort::High => {
            // Prefer Q8_0 / Q6_K high-precision quantizations (preferring imatrix builds within a rank).
            family
                .iter()
                .filter(|m| m.quant.tier == QuantTier::High)
                .min_by(|a, b| {
                    let rank = |m: &ModelInfo| {
                        let q = m.quant.label.to_ascii_uppercase();
                        if q.contains("Q8") {
                            0
                        } else if q.contains("Q6") {
                            1
                        } else {
                            2
                        }
                    };
                    let imat = |m: &ModelInfo| {
                        let l = m.file_name.to_ascii_lowercase();
                        usize::from(!(l.contains("imat") || l.contains("ud-")))
                    };
                    rank(a)
                        .cmp(&rank(b))
                        .then_with(|| imat(a).cmp(&imat(b)))
                        .then_with(|| b.quant.bpw.total_cmp(&a.quant.bpw))
                })
                .copied()
        }
        Effort::Medium => {
            // Prefer a medium-tier quant (e.g. Q5_K_M), else the configured default model.
            let default_canon =
                fs::canonicalize(&settings.model_file).unwrap_or_else(|_| settings.model_file.clone());
            family
                .iter()
                .filter(|m| m.quant.tier == QuantTier::Medium)
                .min_by(|a, b| {
                    let imat = |m: &ModelInfo| {
                        let l = m.file_name.to_ascii_lowercase();
                        usize::from(!(l.contains("imat") || l.contains("ud-")))
                    };
                    imat(a)
                        .cmp(&imat(b))
                        .then_with(|| b.quant.bpw.total_cmp(&a.quant.bpw))
                })
                .copied()
                .or_else(|| family.iter().find(|m| m.path == default_canon).copied())
                .or(Some(current))
        }
    }
}

#[derive(Clone, Debug)]
pub struct HardwareProfile {
    pub vram_mib: u64,
    pub ram_mib: u64,
    pub calibration: f64,
}

impl HardwareProfile {
    pub fn detect() -> Self {
        let vram_mib = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter_map(|line| line.trim().parse::<u64>().ok())
                    .max()
            })
            .unwrap_or(0);

        let ram_mib = fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| {
                text.lines().find_map(|line| {
                    let rest = line.strip_prefix("MemTotal:")?;
                    let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                    Some(kb / 1024)
                })
            })
            .unwrap_or(16_384);

        Self {
            vram_mib,
            ram_mib,
            calibration: 1.0,
        }
    }

    pub fn estimate_tok_s(&self, model: &ModelInfo, settings: &Settings, kv_cache: &str) -> f64 {
        if model.is_moe() {
            let draft = if model.has_mtp {
                if model.arch == "qwen4exp" {
                    settings.draft_tokens.min(2)
                } else {
                    settings.draft_tokens
                }
            } else {
                0
            };
            let ctx = settings.context.min(model.context_length as usize);
            return crate::gguf::estimate_moe_decode_tps(
                model.core_size_bytes,
                model.expert_count,
                model.expert_used_count,
                self.vram_mib,
                settings.gpu_reserve_mib as u64,
                settings.threads,
                kv_cache,
                draft,
                &model.arch,
                ctx,
            ) * self.calibration;
        }
        let fixed_ngl = if settings.auto_fit_gpu {
            None
        } else {
            let default_canon =
                fs::canonicalize(&settings.model_file).unwrap_or_else(|_| settings.model_file.clone());
            (model.path == default_canon).then_some(settings.gpu_layers as u64)
        };
        self.estimate_raw(
            model.core_size_bytes,
            model.block_count,
            model.has_mtp,
            fixed_ngl,
            settings,
            kv_cache,
        ) * self.calibration
    }

    /// Estimate throughput for a hypothetical quantization of `base` (e.g. Q8_0 at 8.5 bpw).
    pub fn estimate_quant_tok_s(
        &self,
        base: &ModelInfo,
        target_bpw: f64,
        settings: &Settings,
        kv_cache: &str,
    ) -> f64 {
        let ratio = (target_bpw / base.quant.bpw.max(1.0)).clamp(0.25, 4.0);
        let scaled_bytes = ((base.core_size_bytes as f64) * ratio) as u64;
        if base.is_moe() {
            let draft = if base.has_mtp {
                if base.arch == "qwen4exp" {
                    settings.draft_tokens.min(2)
                } else {
                    settings.draft_tokens
                }
            } else {
                0
            };
            let ctx = settings.context.min(base.context_length as usize);
            return crate::gguf::estimate_moe_decode_tps(
                scaled_bytes,
                base.expert_count,
                base.expert_used_count,
                self.vram_mib,
                settings.gpu_reserve_mib as u64,
                settings.threads,
                kv_cache,
                draft,
                &base.arch,
                ctx,
            ) * self.calibration;
        }
        self.estimate_raw(
            scaled_bytes,
            base.block_count,
            base.has_mtp,
            None,
            settings,
            kv_cache,
        ) * self.calibration
    }

    pub fn calibrate(
        &mut self,
        model: &ModelInfo,
        settings: &Settings,
        kv_cache: &str,
        measured_tok_s: f64,
    ) {
        if !(0.2..=500.0).contains(&measured_tok_s) {
            return;
        }
        let raw = if model.is_moe() {
            let draft = if model.has_mtp {
                if model.arch == "qwen4exp" {
                    settings.draft_tokens.min(2)
                } else {
                    settings.draft_tokens
                }
            } else {
                0
            };
            let ctx = settings.context.min(model.context_length as usize);
            crate::gguf::estimate_moe_decode_tps(
                model.core_size_bytes,
                model.expert_count,
                model.expert_used_count,
                self.vram_mib,
                settings.gpu_reserve_mib as u64,
                settings.threads,
                kv_cache,
                draft,
                &model.arch,
                ctx,
            )
        } else {
            let default_canon =
                fs::canonicalize(&settings.model_file).unwrap_or_else(|_| settings.model_file.clone());
            let fixed_ngl = (!settings.auto_fit_gpu && model.path == default_canon)
                .then_some(settings.gpu_layers as u64);
            self.estimate_raw(
                model.core_size_bytes,
                model.block_count,
                model.has_mtp,
                fixed_ngl,
                settings,
                kv_cache,
            )
        };
        if raw > 0.1 {
            let sample = (measured_tok_s / raw).clamp(0.35, 2.8);
            self.calibration = if (self.calibration - 1.0).abs() < 1e-6 {
                sample
            } else {
                0.7 * self.calibration + 0.3 * sample
            };
        }
    }

    fn estimate_raw(
        &self,
        size_bytes: u64,
        block_count: u64,
        has_mtp: bool,
        fixed_ngl: Option<u64>,
        settings: &Settings,
        kv_cache: &str,
    ) -> f64 {
        crate::gguf::estimate_decode_tps(
            size_bytes,
            block_count,
            self.vram_mib,
            settings.gpu_reserve_mib as u64,
            fixed_ngl,
            settings.threads,
            kv_cache,
            if has_mtp { settings.draft_tokens } else { 0 },
        )
    }
}
