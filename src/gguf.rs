use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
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
pub fn metadata(path: &Path, only: Option<&str>) -> Result<HashMap<String, Value>> {
    let mut r = BufReader::with_capacity(64 * 1024, File::open(path)?);
    ensure!(
        bytes::<4>(&mut r)? == *b"GGUF" && (2..=3).contains(&word(&mut r)?),
        "Unsupported GGUF header"
    );
    let _tensors = length(&mut r)?;
    let count = length(&mut r)?;
    ensure!(count <= 100_000, "Invalid GGUF metadata count");
    let mut fields = HashMap::new();
    for _ in 0..count {
        let key = string(&mut r)?;
        let kind = word(&mut r)?;
        if let Some(target) = only {
            if key == target {
                let v = value(&mut r, kind)?;
                fields.insert(key, v);
                break;
            }
            skip_value(&mut r, kind)?;
        } else {
            let v = value(&mut r, kind)?;
            if !v.is_null() {
                fields.insert(key, v);
            }
        }
    }
    Ok(fields)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantTier {
    Low,
    Medium,
    High,
}

impl QuantTier {
    #[allow(dead_code)]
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
    match effort {
        "low" => "low",
        "medium" => "medium",
        "high" => {
            if supported.iter().any(|s| s == "high") {
                "high"
            } else if supported.iter().any(|s| s == "xhigh") {
                "xhigh"
            } else {
                "high"
            }
        }
        _ => "low",
    }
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
