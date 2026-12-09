use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::settings::{data_dir, lock, private_dir};

#[derive(Serialize, Deserialize)]
struct Transcript<M = Vec<Value>> {
    version: u8,
    workspace: PathBuf,
    messages: M,
}

pub struct Session {
    path: PathBuf,
    workspace: PathBuf,
    _lock: File,
}
impl Session {
    fn dir(root: &Path) -> Result<PathBuf> {
        let key = Sha256::digest(root.as_os_str().as_encoded_bytes());
        let dir = data_dir()?.join("sessions").join(format!("{key:x}"));
        private_dir(&dir)?;
        Ok(dir)
    }

    pub fn list(root: &Path) -> Result<Vec<String>> {
        let mut items = Vec::new();
        for entry in fs::read_dir(Self::dir(root)?)? {
            let entry = entry?;
            if entry.path().extension() == Some(OsStr::new("json"))
                && let Some(id) = entry.path().file_stem().and_then(OsStr::to_str)
            {
                items.push((entry.metadata()?.modified()?, id.to_owned()));
            }
        }
        items.sort_unstable_by(|a, b| b.cmp(a));
        Ok(items.into_iter().map(|(_, id)| id).collect())
    }

    pub fn title(root: &Path, id: &str) -> Result<String> {
        let file = File::open(Self::dir(root)?.join(format!("{id}.json")))?;
        let saved: Transcript = serde_json::from_reader(BufReader::new(file))?;
        let title = saved
            .messages
            .iter()
            .find(|m| m["role"] == "user")
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        Ok(title.chars().filter(|c| !c.is_control()).take(64).collect())
    }
    pub fn open(root: &Path, resume: Option<&str>) -> Result<(Self, Vec<Value>)> {
        let dir = Self::dir(root)?;
        let path = match resume {
            None => {
                let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
                dir.join(format!("{now}-{}.json", std::process::id()))
            }
            Some("latest") => {
                let latest = Self::list(root)?
                    .into_iter()
                    .next()
                    .context("No saved session for this workspace")?;
                dir.join(format!("{latest}.json"))
            }
            Some(id) => {
                ensure!(
                    !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit() || b == b'-'),
                    "Invalid session ID"
                );
                dir.join(format!("{id}.json"))
            }
        };
        if resume.is_some() {
            ensure!(path.is_file(), "No saved session at {}", path.display());
        }
        let guard = lock(&path.with_extension("lock"))?;
        let messages = if resume.is_some() {
            let f = File::open(&path).with_context(|| format!("Cannot open {}", path.display()))?;
            let saved: Transcript = serde_json::from_reader(BufReader::new(f))?;
            if saved.version != 1 || saved.workspace != root {
                bail!("Session is incompatible with this workspace");
            }
            saved.messages
        } else {
            Vec::new()
        };
        Ok((
            Self {
                path,
                workspace: root.to_owned(),
                _lock: guard,
            },
            messages,
        ))
    }

    pub fn id(&self) -> &str {
        self.path
            .file_stem()
            .and_then(OsStr::to_str)
            .unwrap_or_default()
    }

    pub fn save(&self, messages: &[Value]) -> Result<()> {
        let tmp = self.path.with_extension("tmp");
        let f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        let mut writer = BufWriter::new(f);
        let saved = Transcript {
            version: 1,
            workspace: self.workspace.clone(),
            messages,
        };
        serde_json::to_writer(&mut writer, &saved)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        fs::rename(tmp, &self.path)?;
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Avoid leaking empty .lock files when a fresh session exits without saving any messages.
        if !self.path.exists() {
            let _ = fs::remove_file(self.path.with_extension("lock"));
        }
    }
}
