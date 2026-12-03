//! Expand explicit @file mentions in user input through the same scoped reader as tool calls.
use anyhow::{Result, ensure};
use serde_json::json;
use std::{collections::HashSet, path::Path};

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
        if name.is_empty() || !refs.insert(name.clone()) {
            continue;
        }
        ensure!(
            refs.len() <= 8,
            "Use at most eight @file references per prompt"
        );
        let text = crate::tools::execute(
            root,
            "read_file",
            &json!({"path":name,"max_lines":200}),
            &mut |_| false,
        )
        .map_err(|e| anyhow::anyhow!("@{name}: {e}"))?;
        output.push_str(&format!(
            "\n\n[Referenced file {name:?}, workspace data]\n{text}"
        ));
    }
    Ok(output)
}
