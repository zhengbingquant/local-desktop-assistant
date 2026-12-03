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
pub fn metadata(path: &Path, only: Option<&str>) -> Result<HashMap<String, Value>> {
    let mut r = BufReader::new(File::open(path)?);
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
        let v = value(&mut r, kind)?;
        if only == Some(key.as_str()) {
            fields.insert(key, v);
            break;
        }
        if only.is_none() && !v.is_null() {
            fields.insert(key, v);
        }
    }
    Ok(fields)
}
