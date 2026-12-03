use clap::ValueEnum;
use rustyline::{
    Cmd, CompletionType, ConditionalEventHandler, Config, Context, Editor, Event, EventContext,
    EventHandler, Helper, Highlighter, KeyCode, KeyEvent, Modifiers, RepeatCount, Validator,
    completion::Completer, hint::Hinter, history::DefaultHistory,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Mode {
    #[default]
    Default,
    #[value(name = "acceptEdits")]
    AcceptEdits,
    Plan,
}
impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "ask",
            Self::AcceptEdits => "accept edits",
            Self::Plan => "plan",
        }
    }
    fn next(self) -> Self {
        match self {
            Self::Default => Self::AcceptEdits,
            Self::AcceptEdits => Self::Plan,
            Self::Plan => Self::Default,
        }
    }
}

pub const COMMANDS: &[(&str, &str)] = &[
    ("/help", "Show commands and shortcuts"),
    ("/permissions", "Show or set default, acceptEdits, plan"),
    ("/plan", "Switch to read-only planning"),
    ("/context", "Show input token usage"),
    ("/diff", "Review session edits or /diff git"),
    ("/rewind", "Choose a turn to restore files and conversation"),
    ("/resume", "List saved sessions or continue an ID"),
    ("/history", "Print this conversation"),
    ("/compact", "Summarize this conversation into a new session"),
    ("/clear", "Start a fresh session"),
    ("/status", "Show active session and workspace"),
    ("/model", "Show the selected model and exact weights file"),
    ("/config", "Show Luma settings and their file location"),
    ("/think", "Toggle Qwen reasoning"),
    ("/quit", "Exit"),
];

#[derive(Helper, Highlighter, Validator)]
pub struct Input {
    pub mode: Arc<Mutex<Mode>>,
    pub locked: bool,
    root: PathBuf,
}
impl Completer for Input {
    type Candidate = String;
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<String>)> {
        let prefix = &line[..pos];
        if let Some(word) = prefix.split_whitespace().last()
            && prefix.ends_with(word)
            && let Some(path) = word.strip_prefix('@')
        {
            let (folder, name) = path
                .rsplit_once('/')
                .map_or((".", path), |(dir, name)| (dir, name));
            if let Ok(dir) = crate::tools::resolve(&self.root, folder)
                && let Ok(entries) = std::fs::read_dir(dir)
            {
                let mut choices = Vec::new();
                for entry in entries.flatten() {
                    let filename = entry.file_name().to_string_lossy().into_owned();
                    if !filename.starts_with(name)
                        || filename
                            .chars()
                            .any(|c| c.is_whitespace() || c.is_control())
                    {
                        continue;
                    }
                    let relative = if folder == "." {
                        filename
                    } else {
                        format!("{folder}/{filename}")
                    };
                    if let Ok(path) = crate::tools::resolve(&self.root, &relative) {
                        choices.push(format!(
                            "@{relative}{}",
                            if path.is_dir() { "/" } else { "" }
                        ));
                    }
                    if choices.len() >= 100 {
                        break;
                    }
                }
                choices.sort_unstable();
                return Ok((pos - word.len(), choices));
            }
        }
        Ok((
            0,
            COMMANDS
                .iter()
                .map(|(c, _)| *c)
                .filter(|c| prefix.starts_with('/') && c.starts_with(prefix))
                .map(str::to_owned)
                .collect(),
        ))
    }
}
pub struct Hint {
    text: String,
    completes: bool,
}
impl rustyline::hint::Hint for Hint {
    fn display(&self) -> &str {
        &self.text
    }
    fn completion(&self) -> Option<&str> {
        self.completes.then_some(&self.text)
    }
}
impl Hinter for Input {
    type Hint = Hint;
    fn hint(&self, line: &str, pos: usize, _: &Context<'_>) -> Option<Hint> {
        if pos != line.len() {
            return None;
        }
        if line.starts_with('/') {
            let found: Vec<_> = COMMANDS
                .iter()
                .filter(|(cmd, _)| cmd.starts_with(line))
                .collect();
            if let [(cmd, _)] = found.as_slice() {
                return Some(Hint {
                    text: cmd[pos..].to_string(),
                    completes: true,
                });
            }
            if !found.is_empty() {
                return Some(Hint {
                    text: format!(
                        "   {}",
                        found
                            .iter()
                            .take(5)
                            .map(|(cmd, _)| *cmd)
                            .collect::<Vec<_>>()
                            .join("  ")
                    ),
                    completes: false,
                });
            }
        }
        let mode = *self.mode.lock().unwrap();
        if line.is_empty() || mode != Mode::Default {
            return Some(Hint {
                text: format!(
                    "   [{}{}]",
                    mode.label(),
                    if self.locked || !line.is_empty() {
                        ""
                    } else {
                        " · shift+tab"
                    }
                ),
                completes: false,
            });
        }
        None
    }
}
struct Cycle(Arc<Mutex<Mode>>);
impl ConditionalEventHandler for Cycle {
    fn handle(&self, _: &Event, _: RepeatCount, _: bool, _: &EventContext<'_>) -> Option<Cmd> {
        let mut mode = self.0.lock().unwrap();
        *mode = mode.next();
        Some(Cmd::Repaint)
    }
}
pub fn editor(
    mode: Arc<Mutex<Mode>>,
    locked: bool,
    root: &Path,
) -> rustyline::Result<Editor<Input, DefaultHistory>> {
    let mut editor = Editor::with_config(
        Config::builder()
            .completion_type(CompletionType::List)
            .build(),
    )?;
    if !locked {
        editor.bind_sequence(
            KeyEvent(KeyCode::BackTab, Modifiers::NONE),
            EventHandler::Conditional(Box::new(Cycle(mode.clone()))),
        );
    }
    editor.bind_sequence(KeyEvent(KeyCode::Enter, Modifiers::ALT), Cmd::Newline);
    editor.set_helper(Some(Input {
        mode,
        locked,
        root: root.to_owned(),
    }));
    Ok(editor)
}
