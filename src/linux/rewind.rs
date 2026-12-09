//! Reconstruct inverse file-tool operations from the saved calls and their receipts.
//! Validate all files before offering the rewind. Never replay a shell command.
use crate::tools::{digest, load_text, publish, resolve};
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};

pub struct Changes(BTreeMap<PathBuf, Change>);
struct Change {
    current: Option<String>,
    restored: Option<String>,
}

fn contents(path: &Path) -> Result<Option<String>> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(Some(load_text(path).map_err(anyhow::Error::msg)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn file_calls(messages: &[Value]) -> Vec<(&Value, &str)> {
    let mut calls = HashMap::new();
    let mut edits = Vec::new();
    for message in messages {
        if message["role"] == "assistant" {
            calls.clear();
            for call in message["tool_calls"].as_array().into_iter().flatten() {
                calls.insert(call["id"].as_str(), &call["function"]);
            }
        } else if message["role"] == "tool"
            && let Some(func) = calls.get(&message["tool_call_id"].as_str())
            && matches!(func["name"].as_str(), Some("edit_file" | "write_file"))
            && let Some(result) = message["content"].as_str()
        {
            edits.push((*func, result));
        }
    }
    edits
}

impl Changes {
    pub fn inspect(root: &Path, messages: &[Value]) -> Result<Self> {
        let mut edits = Vec::new();
        for (func, result) in file_calls(messages) {
            if result.starts_with("Tool error:") {
                continue;
            }
            let receipt: Value =
                serde_json::from_str(result).context("This edit predates file rewind")?;
            if receipt["undone"] == true {
                continue;
            }
            edits.push((func, receipt));
        }
        let mut changes = BTreeMap::<PathBuf, Change>::new();
        for (func, receipt) in edits.into_iter().rev() {
            let args: Value = serde_json::from_str(
                func["arguments"]
                    .as_str()
                    .context("Missing file arguments")?,
            )?;
            let name = args["path"].as_str().context("Missing file path")?;
            ensure!(
                receipt["saved"] == name,
                "File receipt does not match the requested path"
            );
            let path = resolve(root, name).map_err(anyhow::Error::msg)?;
            let change = match changes.entry(path.clone()) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    let current = contents(&path)?;
                    e.insert(Change {
                        restored: current.clone(),
                        current,
                    })
                }
            };
            let rewind = &receipt["rewind"];
            let text = change
                .restored
                .as_mut()
                .with_context(|| format!("File {name:?} is missing"))?;
            ensure!(
                rewind["after"] == digest(text),
                "File {name:?} has changed since Luma edited it"
            );
            if func["name"] == "write_file" {
                ensure!(rewind["before"].is_null(), "Invalid creation receipt");
                change.restored = None;
            } else {
                let start = rewind["offset"]
                    .as_u64()
                    .and_then(|n| n.try_into().ok())
                    .context("Invalid edit offset")?;
                let old = args["old_text"].as_str().context("Missing previous text")?;
                let new = args["new_text"]
                    .as_str()
                    .context("Missing replacement text")?;
                ensure!(
                    text.get(start..).is_some_and(|tail| tail.starts_with(new)),
                    "Invalid edit range"
                );
                text.replace_range(start..start + new.len(), old);
                ensure!(
                    rewind["before"] == digest(text),
                    "Cannot reconstruct the previous contents of {name:?}"
                );
            }
        }
        Ok(Self(changes))
    }

    pub fn paths(&self) -> impl Iterator<Item = &PathBuf> {
        self.0.keys()
    }

    pub fn rollback(mut self, root: &Path) -> Result<()> {
        for change in self.0.values_mut() {
            std::mem::swap(&mut change.current, &mut change.restored);
        }
        self.apply(root)
    }

    pub fn apply(&self, root: &Path) -> Result<()> {
        for (path, change) in &self.0 {
            let relative = path
                .strip_prefix(root)?
                .to_str()
                .context("Invalid file path")?;
            ensure!(
                resolve(root, relative).map_err(anyhow::Error::msg)? == *path
                    && contents(path)? == change.current,
                "File {} changed during review",
                path.display()
            );
        }
        let mut applied: Vec<(&Path, &Change)> = Vec::new();
        for (path, change) in &self.0 {
            if change.current == change.restored {
                continue;
            }
            if let Err(err) = apply_one(path, change.current.as_deref(), change.restored.as_deref())
            {
                for (prior, change) in applied.into_iter().rev() {
                    apply_one(prior, change.restored.as_deref(), change.current.as_deref())
                        .with_context(|| {
                            format!(
                                "Rewind failed ({err}); rollback also failed at {}",
                                prior.display()
                            )
                        })?;
                }
                return Err(err);
            }
            applied.push((path, change));
        }
        Ok(())
    }
}
fn apply_one(path: &Path, from: Option<&str>, to: Option<&str>) -> Result<()> {
    if let Some(text) = to {
        return publish(path, from, text).map_err(anyhow::Error::msg);
    }
    ensure!(
        contents(path)?.as_deref() == from,
        "File changed before removal"
    );
    fs::remove_file(path).map_err(|e| anyhow!("Removing {}: {e}", path.display()))
}
