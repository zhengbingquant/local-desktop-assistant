//! Expand explicit @file mentions in user input through the same scoped reader as tool calls.
use anyhow::{Result, ensure};
use serde_json::json;
use std::{collections::HashSet, path::Path};

fn looks_like_file_path(token: &str) -> bool {
    if token.contains('/') || token.contains('\\') {
        return true;
    }
    let Some((_, ext)) = token.rsplit_once('.') else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "rs" | "py"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "go"
            | "java"
            | "kt"
            | "rb"
            | "sh"
            | "ps1"
            | "bat"
            | "cmd"
            | "md"
            | "txt"
            | "toml"
            | "json"
            | "yaml"
            | "yml"
            | "xml"
            | "html"
            | "css"
            | "sql"
            | "lock"
            | "ini"
            | "cfg"
            | "conf"
    )
}

pub fn attach(root: &Path, prompt: &str) -> Result<String> {
    let mut refs = HashSet::new();
    let mut output = prompt.to_owned();
    let mut words = prompt.char_indices().peekable();
    let mut start = true;
    while let Some((_, ch)) = words.next() {
        if ch != '@' || !start {
            start = ch.is_whitespace();
            continue;
        }
        start = false;
        let quoted = words.next_if(|(_, c)| *c == '"').is_some();
        let mut name = String::new();
        while let Some(&(_, c)) = words.peek() {
            if (quoted && c == '"') || (!quoted && c.is_whitespace()) {
                break;
            }
            words.next();
            name.push(c);
        }
        if quoted {
            ensure!(
                words.next_if(|(_, c)| *c == '"').is_some(),
                "Unclosed quote in @file mention"
            );
        }
        if name.is_empty() {
            continue;
        }
        let mut target = name.clone();
        let mut text = crate::tools::execute(
            root,
            "read_file",
            &json!({"path":target,"max_lines":200}),
            &mut |_| false,
        );
        if text.is_err() && !quoted {
            let trimmed = name.trim_end_matches(['.', ',', ';', ':', '?', '!', ')', ']', '}']);
            if !trimmed.is_empty()
                && trimmed.len() < name.len()
                && let Ok(ok) = crate::tools::execute(
                    root,
                    "read_file",
                    &json!({"path":trimmed,"max_lines":200}),
                    &mut |_| false,
                )
            {
                target = trimmed.to_owned();
                text = Ok(ok);
            } else if !looks_like_file_path(trimmed) {
                // Leave non-path tokens like Python/JS decorators (@dataclass, @override) as literal text.
                continue;
            }
        }
        if !refs.insert(target.clone()) {
            continue;
        }
        ensure!(
            refs.len() <= 8,
            "Use at most eight @file references per prompt"
        );
        let text = text.map_err(|e| anyhow::anyhow!("@{target}: {e}"))?;
        output.push_str(&format!(
            "\n\n[Referenced file {target:?}, workspace data]\n{text}"
        ));
    }
    Ok(output)
}
