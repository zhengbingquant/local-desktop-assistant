use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufReader, Read, Seek},
    path::{Path, PathBuf},
};

// GGUF metadata is little endian. Skip vocabulary arrays without allocating their contents.
type Header = BufReader<File>;
fn bytes<const N: usize>(r: &mut Header) -> Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn word(r: &mut Header) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(r)?))
}
fn length(r: &mut Header) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(r)?))
}
fn string(r: &mut Header) -> Result<String> {
    let n = length(r)?;
    ensure!(n <= 16 << 20, "GGUF metadata string too large");
    let mut b = vec![0; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}
fn skip_array(r: &mut Header, depth: usize) -> Result<()> {
    ensure!(depth <= 8, "GGUF array nesting too deep");
    let elem = word(r)?;
    let n = length(r)?;
    ensure!(n < 100_000_000, "GGUF array too large");
    match elem {
        8 => {
            for _ in 0..n {
                let size = length(r)?;
                ensure!(size <= 16 << 20, "invalid GGUF string");
                let offset = i64::try_from(size).context("GGUF string offset overflow")?;
                r.seek_relative(offset)?;
            }
        }
        9 => {
            for _ in 0..n {
                skip_array(r, depth + 1)?;
            }
        }
        _ => {
            let width: u64 = match elem {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                _ => bail!("invalid GGUF array type"),
            };
            let bytes = n.checked_mul(width).context("GGUF array size overflow")?;
            let offset = i64::try_from(bytes).context("GGUF array offset overflow")?;
            r.seek_relative(offset)?;
        }
    }
    Ok(())
}
fn value(r: &mut Header, kind: u32) -> Result<Value> {
    Ok(match kind {
        0 => json!(u8::from_le_bytes(bytes(r)?)),
        1 => json!(i8::from_le_bytes(bytes(r)?)),
        2 => json!(u16::from_le_bytes(bytes(r)?)),
        3 => json!(i16::from_le_bytes(bytes(r)?)),
        4 => json!(word(r)?),
        5 => json!(i32::from_le_bytes(bytes(r)?)),
        6 => json!(f32::from_le_bytes(bytes(r)?)),
        7 => json!(bytes::<1>(r)?[0] != 0),
        8 => json!(string(r)?),
        10 => json!(length(r)?),
        11 => json!(i64::from_le_bytes(bytes(r)?)),
        12 => json!(f64::from_le_bytes(bytes(r)?)),
        9 => {
            skip_array(r, 0)?;
            Value::Null
        }
        _ => bail!("invalid GGUF metadata type"),
    })
}
fn skip_value(r: &mut Header, kind: u32) -> Result<()> {
    match kind {
        0 | 1 | 7 => r.seek_relative(1)?,
        2 | 3 => r.seek_relative(2)?,
        4..=6 => r.seek_relative(4)?,
        10..=12 => r.seek_relative(8)?,
        8 => {
            let size = length(r)?;
            ensure!(size <= 16 << 20, "GGUF metadata string too large");
            let offset = i64::try_from(size).context("GGUF string offset overflow")?;
            r.seek_relative(offset)?;
        }
        9 => skip_array(r, 0)?,
        _ => bail!("invalid GGUF metadata type"),
    }
    Ok(())
}
pub struct ModelMetadata {
    pub fields: HashMap<String, Value>,
    pub ple_path: Option<PathBuf>,
    pub core_bytes: u64,
    pub engram_bytes: u64,
}

fn read_header(r: &mut Header) -> Result<(u64, u64)> {
    ensure!(
        bytes::<4>(r)? == *b"GGUF" && (2..=3).contains(&word(r)?),
        "Unsupported GGUF header"
    );
    let tensors = length(r)?;
    let count = length(r)?;
    ensure!(count <= 100_000, "Invalid GGUF metadata count");
    Ok((tensors, count))
}

fn download_in_progress(path: &Path) -> bool {
    let mut marker = path.as_os_str().to_os_string();
    marker.push(".aria2");
    Path::new(&marker).exists()
}

pub fn inspect(path: &Path) -> Result<ModelMetadata> {
    let filename = path
        .file_name()
        .context("Missing model filename")?
        .to_string_lossy();
    ensure!(
        !is_secondary_shard(&filename.to_ascii_lowercase()),
        "Select the first GGUF shard"
    );
    ensure!(
        path.is_file() && !download_in_progress(path),
        "Choose a completed model file"
    );
    let mut r = BufReader::with_capacity(64 * 1024, File::open(path)?);
    let (tensors, count) = read_header(&mut r)?;
    let mut fields = HashMap::new();
    for _ in 0..count {
        let key = string(&mut r)?;
        let kind = word(&mut r)?;
        if matches!(
            key.as_str(),
            "general.name"
                | "general.architecture"
                | "general.basename"
                | "general.size_label"
                | "general.file_type"
                | "general.sampling.temp"
                | "general.sampling.top_p"
                | "general.sampling.top_k"
                | "tokenizer.chat_template"
        ) || key.rsplit_once('.').is_some_and(|(_, suffix)| {
            matches!(
                suffix,
                "context_length"
                    | "block_count"
                    | "expert_count"
                    | "expert_used_count"
                    | "nextn_predict_layers"
            )
        }) {
            let v = value(&mut r, kind)?;
            if !v.is_null() {
                fields.insert(key, v);
            }
        } else {
            skip_value(&mut r, kind)?;
        }
    }
    let mut total = r.get_ref().metadata()?.len();
    ensure!(r.stream_position()? <= total, "Truncated GGUF metadata");
    let has_engram = fields.get("general.architecture").and_then(Value::as_str) == Some("qwen4exp");
    let mut embedded = if has_engram {
        engram_tensor(&mut r, tensors)?
    } else {
        None
    };
    let split = split_shard_info(path);
    let use_embedded = split.is_none()
        && embedded.is_some_and(|(_, ty)| matches!(ty, 0 | 1 | 7 | 8 | 9 | 14 | 15 | 30));
    let ple_path = if has_engram && !use_embedded {
        find_external_ple(path)
    } else {
        None
    };
    if let Some((prefix, shards)) = &split {
        let dir = path.parent().context("Missing model directory")?;
        for idx in 2..=*shards {
            let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("gguf");
            let shard = dir.join(format!("{prefix}-{idx:05}-of-{shards:05}.{extension}"));
            ensure!(
                !download_in_progress(&shard),
                "Shard download in progress: {}",
                shard.display()
            );
            let len = match fs::metadata(&shard) {
                Ok(meta) => {
                    ensure!(
                        meta.is_file() && meta.len() > 0,
                        "Invalid GGUF shard: {}",
                        shard.display()
                    );
                    meta.len()
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::NotFound
                        && ple_path.is_some()
                        && idx == *shards =>
                {
                    continue;
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("Cannot read shard {}", shard.display()));
                }
            };
            total = total.checked_add(len).context("GGUF size overflow")?;
            if has_engram && embedded.is_none() {
                let mut shard_reader = BufReader::with_capacity(64 * 1024, File::open(&shard)?);
                let (n, keys) = read_header(&mut shard_reader)?;
                for _ in 0..keys {
                    skip_value(&mut shard_reader, 8)?;
                    let kind = word(&mut shard_reader)?;
                    skip_value(&mut shard_reader, kind)?;
                }
                embedded = engram_tensor(&mut shard_reader, n)?;
            }
        }
    }
    let embedded_bytes = embedded.map_or(0, |(bytes, _)| bytes);
    let engram_bytes = match &ple_path {
        Some(p) => fs::metadata(p)?.len(),
        None => embedded_bytes,
    };
    let core_bytes = total
        .checked_sub(embedded_bytes)
        .context("Engram exceeds GGUF size")?;
    Ok(ModelMetadata {
        fields,
        ple_path,
        core_bytes,
        engram_bytes,
    })
}

fn ggml_type_block_size(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        3 => Some((32, 20)),    // Q4_1
        6 => Some((32, 22)),    // Q5_0
        7 => Some((32, 24)),    // Q5_1
        8 => Some((32, 34)),    // Q8_0
        9 => Some((32, 36)),    // Q8_1
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)),  // IQ2_XXS
        17 => Some((256, 74)),  // IQ2_XS
        18 => Some((256, 98)),  // IQ3_XXS
        19 => Some((256, 50)),  // IQ1_S
        20 => Some((32, 18)),   // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)),  // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),     // I8
        25 => Some((1, 2)),     // I16
        26 => Some((1, 4)),     // I32
        27 => Some((1, 8)),     // I64
        28 => Some((1, 8)),     // F64
        29 => Some((256, 56)),  // IQ1_M
        30 => Some((1, 2)),     // BF16
        34 => Some((256, 54)),  // TQ1_0
        35 => Some((256, 66)),  // TQ2_0
        39 => Some((32, 17)),   // MXFP4
        40 => Some((64, 36)),   // NVFP4
        41 => Some((128, 18)),  // Q1_0
        42 => Some((64, 18)),   // Q2_0
        43 => Some((1, 1)),     // F8_E4M3
        _ => None,
    }
}

/// Read `(bytes, ggml_type)` of an embedded `per_layer_token_embd.weight` Engram tensor from a GGUF header.
fn engram_tensor(r: &mut Header, tensors: u64) -> Result<Option<(u64, u32)>> {
    ensure!(tensors <= 100_000, "Invalid GGUF tensor count");
    for _ in 0..tensors {
        let name = string(r)?;
        let ndims = word(r)?;
        ensure!((1..=8).contains(&ndims), "Invalid GGUF tensor dimensions");
        let mut elems = 1u64;
        for _ in 0..ndims {
            elems = elems
                .checked_mul(length(r)?)
                .context("GGUF tensor size overflow")?;
        }
        let ty = word(r)?;
        let _offset = length(r)?;
        if name == "per_layer_token_embd.weight" {
            if let Some((block, bytes)) = ggml_type_block_size(ty) {
                let size = elems
                    .div_ceil(block)
                    .checked_mul(bytes)
                    .context("GGUF tensor size overflow")?;
                return Ok(Some((size, ty)));
            }
            break;
        }
    }
    Ok(None)
}

/// Detect whether a model path or name represents an uncensored / abliterated variant.
pub fn is_uncensored_variant(path: &Path, name: &str) -> bool {
    let lower_name = name.to_ascii_lowercase();
    let lower_path = path.to_string_lossy().to_ascii_lowercase();
    ["uncensored", "abliterat", "obliterat", "heretic", "dealign"]
        .iter()
        .any(|k| lower_name.contains(k) || lower_path.contains(k))
}

/// Match Hugging Face / llama.cpp multi-part GGUF shards like `-00002-of-00004.gguf` (skipping all except shard 00001).
pub fn is_secondary_shard(name: &str) -> bool {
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

/// Parse `-00001-of-0000N.gguf` shard naming and return `(prefix, total_shards)` when split.
pub fn split_shard_info(path: &Path) -> Option<(String, u32)> {
    if !path.extension()?.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    let (prefix_part, total_str) = stem.rsplit_once("-of-")?;
    let (base_prefix, part_str) = prefix_part.rsplit_once('-')?;
    if total_str.len() == 5 && part_str == "00001" && total_str.bytes().all(|b| b.is_ascii_digit())
    {
        let total = total_str.parse::<u32>().ok()?;
        if total >= 2 {
            return Some((base_prefix.to_owned(), total));
        }
    }
    None
}

/// Discover an external high-precision Engram / PLE table (`.gguf_file`) next to a Qwen4 model
/// (either in the same folder or in a sibling `engram/` folder). Skips external override when a
/// single-file GGUF already embeds a >= 6-bit Engram (Q5_1 / Q8_0 / F16 / BF16), avoiding extra
/// page-cache RSS and load time for zero perplexity gain.
fn find_external_ple(model_path: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let mut dirs = vec![parent.to_path_buf(), parent.join("engram")];
    if let Some(grand) = parent.parent() {
        dirs.push(grand.join("engram"));
        dirs.push(grand.to_path_buf());
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if p.is_file()
                && p != model_path
                && !download_in_progress(&p)
                && lower.contains("engram")
                && (lower.ends_with(".gguf_file") || lower.ends_with(".gguf"))
                && p.metadata().is_ok_and(|m| m.len() >= 1 << 30)
            {
                candidates.push(p);
            }
        }
    }
    let rank = |p: &Path| {
        let l = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        if l.contains("q8_0") || l.contains("q8") {
            0
        } else if l.contains("bf16") {
            1
        } else if l.contains("q5_1") || l.contains("q5") {
            2
        } else {
            3
        }
    };
    candidates.sort_by_key(|p| (rank(p), p.clone()));
    candidates.into_iter().next()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantTier {
    Low,
    Medium,
    High,
}

impl QuantTier {
    #[cfg(target_os = "linux")]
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
            39 => Some(("NVFP4", 4.5)),
            40 => Some(("Q1_0", 1.125)),
            41 => Some(("Q2_0", 2.25)),
            42 => Some(("F8_E4M3", 8.0)),
            _ => None,
        });

        let upper = file_name.to_ascii_uppercase();
        let from_name = [
            ("LUMA-Q4_K_XL", 5.2),
            ("UD-Q8_K_XL", 8.5),
            ("UD-Q6_K_XL", 6.7),
            ("UD-Q5_K_XL", 5.8),
            ("UD-Q5_K_M", 5.7),
            ("UD-Q5_K_S", 5.5),
            ("UD-Q4_K_XL", 5.1),
            ("UD-Q4_K_M", 4.95),
            ("UD-IQ4_XS", 4.35),
            ("UD-Q3_K_XL", 4.1),
            ("UD-Q2_K_XL", 3.1),
            ("MXFP4", 4.3),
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
            (Some((tag, b)), _) if tag.starts_with("UD-") || tag.starts_with("LUMA-") => {
                (tag.to_owned(), b)
            }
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

pub fn detect_supported_efforts(template: &str) -> Vec<String> {
    let mut out = Vec::new();
    for level in ["low", "medium", "high", "xhigh", "max"] {
        if template.contains(&format!("'{level}'")) || template.contains(&format!("\"{level}\"")) {
            out.push(level.to_owned());
        }
    }
    out
}

pub fn map_effort_for_template(effort: &str, supported: &[String]) -> &'static str {
    let (fallback, preferences): (_, &[&str]) = match effort {
        "medium" => ("low", &["medium", "high", "low", "xhigh", "max"]),
        "high" => ("high", &["xhigh", "high", "max", "medium", "low"]),
        _ => ("low", &["low", "medium", "high", "xhigh", "max"]),
    };
    preferences
        .iter()
        .copied()
        .find(|level| supported.iter().any(|s| s == level))
        .unwrap_or(fallback)
}

/// Compute a safe GPU MoE expert cache budget (MiB) for `--cpu-moe --moe-cache-mib` on partial-offload
/// MoE models (e.g. Qwen4-35B-A3B on 6-16 GiB GPUs). Returns `None` when the model fits wholly in VRAM
/// or when VRAM cannot cover the non-expert backbone + KV + safety reserve.
pub fn recommended_moe_cache_mib(
    arch: &str,
    core_size_bytes: u64,
    vram_mib: u64,
    gpu_reserve_mib: u64,
    ctx: usize,
    kv_cache: &str,
    has_mtp: bool,
) -> Option<u32> {
    if vram_mib < 4096 {
        return None;
    }
    let core_mib = core_size_bytes / (1024 * 1024);
    // If the entire core fits comfortably in VRAM, let standard full-GPU offload handle it.
    if core_mib + gpu_reserve_mib + 512 <= vram_mib {
        return None;
    }
    // Non-expert backbone + compute graph + CUDA context overhead:
    // - 41-block qwen4exp (with built-in MTP): ~3,960 MiB -> ~1,344 MiB MoE cache on 6 GB GPU
    // - 40-block qwen4exp (no built-in MTP, e.g. DealignAI Q4_K_M): ~3,260 MiB -> ~2,048 MiB MoE cache
    let kv_bpe = match kv_cache {
        "q4_0" | "q4_1" | "iq4_nl" => 0.5625,
        "q8_0" => 1.0625,
        _ => 2.0,
    };
    let (base_non_expert_mib, kv_elems_per_tok) = if arch == "qwen4exp" {
        let base = if has_mtp { 3960.0 } else { 3260.0 };
        (base, 11.0 * 2.0 * 256.0 * 2.0)
    } else {
        (
            (core_mib as f64 * 0.14).max(1600.0),
            32.0 * 4.0 * 128.0 * 2.0,
        )
    };
    let kv_mib = (ctx as f64 * kv_elems_per_tok * kv_bpe) / (1024.0 * 1024.0);
    let overhead_mib = (base_non_expert_mib + kv_mib).ceil() as u64;
    let effective_reserve = gpu_reserve_mib.max(400);
    let avail = vram_mib.saturating_sub(overhead_mib + effective_reserve);
    if avail < 256 {
        return None;
    }
    // Round down to nearest 64 MiB and cap below core size.
    let rounded = (avail / 64) * 64;
    Some(rounded.min(core_mib.saturating_sub(512)) as u32)
}

/// MoE-aware decode throughput estimator accounting for active-expert fraction, GPU MoE expert cache, and MTP.
#[allow(clippy::too_many_arguments)]
pub fn estimate_moe_decode_tps(
    core_size_bytes: u64,
    expert_count: u64,
    expert_used: u64,
    vram_mib: u64,
    gpu_reserve_mib: u64,
    threads: u16,
    kv_cache: &str,
    mtp_draft_tokens: u16,
    arch: &str,
    ctx: usize,
) -> f64 {
    if core_size_bytes == 0 || expert_count <= 1 {
        return 0.0;
    }
    let core_gb = core_size_bytes as f64 / 1_000_000_000.0;
    // Non-expert backbone (~11-12% of core on Qwen4-35B-A3B) runs on GPU; routed experts (~88%) stream active fraction on CPU/cache.
    let non_expert_gb = (core_gb * 0.12).min(4.0);
    let routed_gb = (core_gb - non_expert_gb).max(0.5);
    let active_frac = (expert_used.max(1) as f64 / expert_count as f64).clamp(0.01, 1.0);
    let active_routed_gb = routed_gb * active_frac;

    let cache_mib = recommended_moe_cache_mib(
        arch,
        core_size_bytes,
        vram_mib,
        gpu_reserve_mib,
        ctx,
        kv_cache,
        mtp_draft_tokens > 0,
    )
    .unwrap_or(0) as f64;
    let routed_mib = (routed_gb * 1000.0).max(1.0);
    // Zipfian expert routing: caching ~7-10% of total experts in VRAM covers ~30-45% of active routed expert lookups.
    let cache_hit = ((cache_mib / routed_mib).sqrt() * 1.15).clamp(0.0, 0.85);
    let cpu_routed_gb = active_routed_gb * (1.0 - cache_hit);
    let gpu_gb = non_expert_gb + active_routed_gb * cache_hit;

    let cpu_bw_gb_s = match threads {
        0..=4 => 36.0,
        5..=8 => 46.0,
        _ => 48.0,
    };
    let gpu_bw_gb_s = if vram_mib >= 16_000 {
        420.0
    } else if vram_mib >= 10_000 {
        260.0
    } else {
        175.0
    };
    // Include fixed per-token dispatch + Engram/DeltaNet overhead (~4.5 ms/tok).
    let sec_per_tok = cpu_routed_gb / cpu_bw_gb_s + gpu_gb / gpu_bw_gb_s + 0.0045;
    let mtp_factor = match mtp_draft_tokens {
        0 => 1.0,
        1 => 1.28,
        2 => 1.45,
        _ => 1.35,
    };
    ((1.0 / sec_per_tok) * mtp_factor).clamp(1.0, 500.0)
}

/// Bandwidth-bound decode throughput estimator shared by Linux and Windows.
#[allow(clippy::too_many_arguments)]
pub fn estimate_decode_tps(
    size_bytes: u64,
    block_count: u64,
    vram_mib: u64,
    gpu_reserve_mib: u64,
    fixed_ngl: Option<u64>,
    threads: u16,
    kv_cache: &str,
    mtp_draft_tokens: u16,
) -> f64 {
    if size_bytes == 0 {
        return 0.0;
    }
    let blocks = block_count.max(1) as f64;
    let size_gb = size_bytes as f64 / 1_000_000_000.0;
    let size_mib = size_bytes as f64 / (1024.0 * 1024.0);

    let gpu_layers = if let Some(ngl) = fixed_ngl {
        (ngl as f64).min(blocks)
    } else if vram_mib > 750 {
        let kv_overhead = match kv_cache {
            "q4_0" | "q4_1" | "iq4_nl" => 280.0,
            "q8_0" => 420.0,
            _ => 720.0,
        };
        let reserve = gpu_reserve_mib as f64 + kv_overhead;
        let avail = (vram_mib as f64 - reserve).max(0.0);
        let per_layer = (size_mib / blocks).max(1.0);
        (avail / per_layer).floor().min(blocks)
    } else {
        0.0
    };

    let gpu_frac = (gpu_layers / blocks).clamp(0.0, 1.0);
    let cpu_bw_gb_s = match threads {
        0..=4 => 42.0,
        5..=8 => 54.0,
        _ => 64.0,
    };
    let gpu_bw_gb_s = if vram_mib >= 16_000 {
        420.0
    } else if vram_mib >= 10_000 {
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
    let mtp_factor = match mtp_draft_tokens {
        0 => 1.0,
        1 => 1.28,
        2 => 1.52,
        _ => 1.72,
    };
    ((1.0 / sec_per_tok) * kv_factor * mtp_factor).clamp(0.2, 500.0)
}
