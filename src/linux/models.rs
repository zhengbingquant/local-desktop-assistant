//! Local GGUF discovery, quantization metadata, effort profiles, and throughput estimation.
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
        match self {
            Self::Off | Self::Low => "q4_0",
            Self::Medium | Self::High => "q8_0",
        }
    }

    /// Map our user-facing effort level onto the exact token accepted by the GGUF's Jinja template.
    pub fn template_value(self, supported: &[String]) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => {
                if supported.iter().any(|s| s == "high") {
                    Some("high")
                } else if supported.iter().any(|s| s == "xhigh") {
                    Some("xhigh")
                } else {
                    Some("high")
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantTier {
    Low,
    Medium,
    High,
}

impl QuantTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "fast / low-bit",
            Self::Medium => "balanced",
            Self::High => "high precision",
        }
    }
}

#[derive(Clone, Debug)]
pub struct QuantInfo {
    pub label: String,
    pub bpw: f64,
    pub tier: QuantTier,
}

impl QuantInfo {
    pub fn detect(file_type: Option<u64>, file_name: &str) -> Self {
        let from_ftype = file_type.and_then(|ft| match ft {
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
            19 => Some(("IQ2_XXS", 2.1)),
            20 => Some(("IQ2_XS", 2.3)),
            21 => Some(("Q2_K_S", 2.6)),
            22 => Some(("IQ3_XS", 3.3)),
            23 => Some(("IQ3_XXS", 3.1)),
            24 => Some(("IQ1_S", 1.6)),
            25 => Some(("IQ4_NL", 4.5)),
            26 => Some(("IQ3_S", 3.4)),
            27 => Some(("IQ3_M", 3.7)),
            28 => Some(("IQ2_S", 2.5)),
            29 => Some(("IQ2_M", 2.7)),
            30 => Some(("IQ4_XS", 4.3)),
            31 => Some(("IQ1_M", 1.75)),
            32 => Some(("BF16", 16.0)),
            36 => Some(("TQ1_0", 1.7)),
            37 => Some(("TQ2_0", 2.1)),
            38 => Some(("MXFP4", 4.3)),
            _ => None,
        });

        let upper = file_name.to_ascii_uppercase();
        let from_name = [
            ("UD-Q8_K_XL", 8.5),
            ("UD-Q6_K_XL", 6.7),
            ("UD-Q5_K_XL", 5.8),
            ("UD-Q4_K_XL", 5.1),
            ("UD-Q3_K_XL", 4.1),
            ("UD-Q2_K_XL", 3.1),
            ("Q8_0", 8.5),
            ("Q6_K", 6.6),
            ("Q5_K_M", 5.7),
            ("Q5_K_S", 5.5),
            ("Q5_1", 6.0),
            ("Q5_0", 5.5),
            ("Q4_K_M", 4.95),
            ("Q4_K_S", 4.6),
            ("Q4_1", 5.0),
            ("Q4_0", 4.5),
            ("IQ4_NL", 4.5),
            ("IQ4_XS", 4.3),
            ("Q3_K_L", 4.3),
            ("Q3_K_M", 3.9),
            ("Q3_K_S", 3.5),
            ("Q2_K", 3.0),
            ("BF16", 16.0),
            ("F16", 16.0),
        ]
        .into_iter()
        .find(|(tag, _)| upper.contains(tag));

        let (label, bpw) = match (from_name, from_ftype) {
            (Some((tag, b)), _) if tag.starts_with("UD-") => (tag.to_owned(), b),
            (_, Some((tag, b))) => (tag.to_owned(), b),
            (Some((tag, b)), None) => (tag.to_owned(), b),
            (None, None) => ("GGUF".to_owned(), 5.0),
        };
        let tier = if bpw > 6.2 {
            QuantTier::High
        } else if bpw > 5.2 {
            QuantTier::Medium
        } else {
            QuantTier::Low
        };
        Self { label, bpw, tier }
    }
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub size_bytes: u64,
    pub name: String,
    pub family: String,
    pub block_count: u64,
    pub context_length: u64,
    pub has_mtp: bool,
    pub supports_thinking: bool,
    pub supported_efforts: Vec<String>,
    pub quant: QuantInfo,
}

impl ModelInfo {
    pub fn inspect(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path)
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
        let fields = crate::gguf::metadata(path, None).unwrap_or_default();
        let get = |k: &str| fields.get(k).unwrap_or(&Value::Null);

        let name: String = get("general.name")
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&stem)
            .chars()
            .filter(|c| !c.is_control())
            .take(128)
            .collect();
        let arch = get("general.architecture").as_str().unwrap_or("");
        let basename = get("general.basename").as_str().unwrap_or("").trim();
        let size_label = get("general.size_label").as_str().unwrap_or("").trim();
        let family = if !basename.is_empty() && !size_label.is_empty() {
            format!("{basename}-{size_label}").to_ascii_lowercase()
        } else {
            name.to_ascii_lowercase()
        };

        let block_count = get(&format!("{arch}.block_count"))
            .as_u64()
            .filter(|&n| n > 0)
            .unwrap_or(32);
        let context_length = get(&format!("{arch}.context_length"))
            .as_u64()
            .filter(|&n| n > 0)
            .unwrap_or(16384);
        let has_mtp = get(&format!("{arch}.nextn_predict_layers"))
            .as_u64()
            .unwrap_or(0)
            > 0;

        let template = get("tokenizer.chat_template").as_str().unwrap_or("");
        let supports_thinking = if !template.is_empty() {
            template.contains("<think>") || template.contains("enable_thinking")
        } else {
            let lower = stem.to_ascii_lowercase();
            ["qwen3", "thinking", "reasoning", "deepseek-r1"]
                .iter()
                .any(|k| lower.contains(k))
        };

        let mut supported_efforts = Vec::new();
        for level in ["low", "medium", "high", "xhigh", "max"] {
            let single = format!("'{level}'");
            let double = format!("\"{level}\"");
            if template.contains(&single) || template.contains(&double) {
                supported_efforts.push(level.to_owned());
            }
        }
        let file_type = get("general.file_type").as_u64();
        let quant = QuantInfo::detect(file_type, &file_name);

        Ok(Self {
            path: path.to_path_buf(),
            file_name,
            size_bytes: meta.len(),
            name,
            family,
            block_count,
            context_length,
            has_mtp,
            supports_thinking,
            supported_efforts,
            quant,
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
        Self {
            path: path.to_path_buf(),
            file_name,
            size_bytes: fs::metadata(path).map_or(0, |m| m.len()),
            name: stem.clone(),
            family: stem.to_ascii_lowercase(),
            block_count: 32,
            context_length: 16384,
            has_mtp: false,
            supports_thinking: true,
            supported_efforts: vec!["low".into(), "medium".into(), "xhigh".into()],
            quant,
        }
    }
}

fn is_secondary_shard(name: &str) -> bool {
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
            if lower.ends_with(".gguf")
                && !lower.contains("mmproj")
                && !lower.contains("mtp")
                && !is_secondary_shard(&lower)
                && !path.with_extension("gguf.aria2").exists()
                && !path.with_extension("gguf.partial").exists()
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
    let needle = clean.to_ascii_lowercase();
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
            // Prefer fast Q4-class quantizations (highest accuracy within low tier, or lowest overall).
            family
                .iter()
                .filter(|m| m.quant.tier == QuantTier::Low)
                .min_by(|a, b| {
                    let score = |bpw: f64| (bpw - 4.8).abs();
                    score(a.quant.bpw).total_cmp(&score(b.quant.bpw))
                })
                .or_else(|| {
                    family
                        .iter()
                        .min_by(|a, b| a.quant.bpw.total_cmp(&b.quant.bpw))
                })
                .copied()
        }
        Effort::High => {
            // Prefer Q8_0 first, then Q6_K / other high-precision quantizations.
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
                    rank(a)
                        .cmp(&rank(b))
                        .then_with(|| b.quant.bpw.total_cmp(&a.quant.bpw))
                })
                .copied()
        }
        Effort::Medium => {
            // Prefer the user's configured default or balanced quant.
            let default_canon =
                fs::canonicalize(&settings.model_file).unwrap_or_else(|_| settings.model_file.clone());
            family
                .iter()
                .find(|m| m.path == default_canon)
                .copied()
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
        let default_canon =
            fs::canonicalize(&settings.model_file).unwrap_or_else(|_| settings.model_file.clone());
        let fixed_ngl = (!settings.auto_fit_gpu && model.path == default_canon)
            .then_some(settings.gpu_layers as u64);
        self.estimate_raw(
            model.size_bytes,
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
        let scaled_bytes = ((base.size_bytes as f64) * ratio) as u64;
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
        let default_canon =
            fs::canonicalize(&settings.model_file).unwrap_or_else(|_| settings.model_file.clone());
        let fixed_ngl = (!settings.auto_fit_gpu && model.path == default_canon)
            .then_some(settings.gpu_layers as u64);
        let raw = self.estimate_raw(
            model.size_bytes,
            model.block_count,
            model.has_mtp,
            fixed_ngl,
            settings,
            kv_cache,
        );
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
        if size_bytes == 0 {
            return 0.0;
        }
        let blocks = block_count.max(1) as f64;
        let size_gb = size_bytes as f64 / 1_000_000_000.0;
        let size_mib = size_bytes as f64 / (1024.0 * 1024.0);

        let gpu_layers = if let Some(ngl) = fixed_ngl {
            (ngl as f64).min(blocks)
        } else if self.vram_mib > 750 {
            let reserve_mib = match kv_cache {
                "q4_0" | "q4_1" | "iq4_nl" => 680.0,
                "q8_0" => 850.0,
                _ => 1150.0,
            };
            let avail = (self.vram_mib as f64 - reserve_mib).max(0.0);
            let per_layer = (size_mib / blocks).max(1.0);
            (avail / per_layer).floor().min(blocks)
        } else {
            0.0
        };

        let gpu_frac = (gpu_layers / blocks).clamp(0.0, 1.0);
        let cpu_bw_gb_s = match settings.threads {
            0..=4 => 42.0,
            5..=8 => 54.0,
            _ => 64.0,
        };
        let gpu_bw_gb_s = if self.vram_mib >= 16_000 {
            420.0
        } else if self.vram_mib >= 10_000 {
            260.0
        } else {
            165.0
        };

        let sec_per_tok =
            (size_gb * (1.0 - gpu_frac)) / cpu_bw_gb_s + (size_gb * gpu_frac) / gpu_bw_gb_s;
        if sec_per_tok <= 0.0 {
            return 0.0;
        }
        let kv_factor = match kv_cache {
            "q4_0" | "q4_1" | "iq4_nl" => 1.03,
            "q8_0" => 1.00,
            _ => 0.96,
        };
        let mtp_factor = if has_mtp && settings.draft_tokens > 0 {
            match settings.draft_tokens {
                1 => 1.28,
                2 => 1.52,
                _ => 1.72,
            }
        } else {
            1.0
        };
        ((1.0 / sec_per_tok) * kv_factor * mtp_factor).clamp(0.2, 500.0)
    }
}
