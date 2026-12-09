//! Claude Code-style interactive terminal UI: filterable `/` command palette,
//! `@file` completion, interactive pickers, status bar, colored diffs, and spinners.
use anyhow::Result;
use clap::ValueEnum;
use crossterm::{
    cursor::{Hide, MoveToColumn, MoveUp, Show},
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEventKind,
        KeyModifiers,
    },
    execute, queue,
    terminal::{self, Clear, ClearType},
};
use serde::{Deserialize, Serialize};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU8, Ordering},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthChar;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Mode {
    #[default]
    Default,
    #[value(name = "acceptEdits")]
    AcceptEdits,
    Plan,
    #[value(name = "bypassPermissions")]
    BypassPermissions,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "ask",
            Self::AcceptEdits => "accept edits",
            Self::Plan => "plan",
            Self::BypassPermissions => "bypass permissions",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "default" | "ask" => Ok(Self::Default),
            "acceptedits" | "accept-edits" | "accept_edits" | "workspace" | "edit" | "edits" => {
                Ok(Self::AcceptEdits)
            }
            "plan" | "readonly" | "read-only" => Ok(Self::Plan),
            "bypasspermissions" | "bypass-permissions" | "bypass" | "full" => {
                Ok(Self::BypassPermissions)
            }
            other => anyhow::bail!(
                "Unknown mode {other:?}. Choose default, acceptEdits, plan, or bypassPermissions."
            ),
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Default => Self::AcceptEdits,
            Self::AcceptEdits => Self::Plan,
            Self::Plan | Self::BypassPermissions => Self::Default,
        }
    }
}

pub struct CommandDef {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub args: &'static str,
    pub desc: &'static str,
    pub group: &'static str,
}

pub const COMMANDS: &[CommandDef] = &[
    CommandDef {
        name: "/help",
        aliases: &["/?"],
        args: "",
        desc: "Show commands and keyboard shortcuts",
        group: "General",
    },
    CommandDef {
        name: "/effort",
        aliases: &["/reasoning"],
        args: "[off|low|medium|high]",
        desc: "Set thinking effort & quantization with est. tok/s",
        group: "Model & Thinking",
    },
    CommandDef {
        name: "/think",
        aliases: &["/thinking", "/verbose"],
        args: "[on|off]",
        desc: "Toggle showing thinking process vs Thinking…",
        group: "Model & Thinking",
    },
    CommandDef {
        name: "/model",
        aliases: &[],
        args: "[name|path]",
        desc: "Select a local GGUF model or quantization",
        group: "Model & Thinking",
    },
    CommandDef {
        name: "/permissions",
        aliases: &["/mode"],
        args: "[mode]",
        desc: "Switch approval mode (default, acceptEdits, plan)",
        group: "Modes & Tools",
    },
    CommandDef {
        name: "/plan",
        aliases: &[],
        args: "[task]",
        desc: "Enter read-only plan mode (optionally with a task)",
        group: "Modes & Tools",
    },
    CommandDef {
        name: "/diff",
        aliases: &[],
        args: "[git]",
        desc: "Review session edits or tracked git diff",
        group: "Modes & Tools",
    },
    CommandDef {
        name: "/clear",
        aliases: &["/reset", "/new"],
        args: "",
        desc: "Clear conversation and start a fresh session",
        group: "Session & Context",
    },
    CommandDef {
        name: "/compact",
        aliases: &["/compress"],
        args: "[focus]",
        desc: "Summarize conversation to free context space",
        group: "Session & Context",
    },
    CommandDef {
        name: "/context",
        aliases: &["/tokens"],
        args: "",
        desc: "Visualize context window token usage",
        group: "Session & Context",
    },
    CommandDef {
        name: "/rewind",
        aliases: &["/checkpoint", "/undo"],
        args: "[N] [both|files|chat]",
        desc: "Restore files and/or chat to an earlier turn",
        group: "Session & Context",
    },
    CommandDef {
        name: "/resume",
        aliases: &["/restore", "/continue"],
        args: "[ID|N]",
        desc: "Resume a saved session in this workspace",
        group: "Session & Context",
    },
    CommandDef {
        name: "/btw",
        aliases: &[],
        args: "<question>",
        desc: "Ask a side question without adding to history",
        group: "Session & Context",
    },
    CommandDef {
        name: "/history",
        aliases: &["/transcript"],
        args: "[all]",
        desc: "Show formatted conversation transcript",
        group: "Session & Context",
    },
    CommandDef {
        name: "/status",
        aliases: &[],
        args: "",
        desc: "Show model, effort, quant, speed, and session info",
        group: "System",
    },
    CommandDef {
        name: "/config",
        aliases: &["/settings"],
        args: "",
        desc: "Configure settings or save defaults to settings.toml",
        group: "System",
    },
    CommandDef {
        name: "/cost",
        aliases: &["/stats", "/usage"],
        args: "",
        desc: "Show local token totals and generation throughput",
        group: "System",
    },
    CommandDef {
        name: "/memory",
        aliases: &[],
        args: "",
        desc: "Inspect project instructions (AGENTS.md / CLAUDE.md)",
        group: "System",
    },
    CommandDef {
        name: "/init",
        aliases: &[],
        args: "",
        desc: "Inspect workspace and propose an AGENTS.md file",
        group: "System",
    },
    CommandDef {
        name: "/cls",
        aliases: &["/clear-screen"],
        args: "",
        desc: "Clear terminal screen without clearing chat",
        group: "General",
    },
    CommandDef {
        name: "/exit",
        aliases: &["/quit"],
        args: "",
        desc: "Exit Luma",
        group: "General",
    },
];

pub fn interactive() -> bool {
    io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && !std::env::var("TERM").is_ok_and(|v| v == "dumb")
}

pub fn color_enabled() -> bool {
    interactive() && std::env::var_os("NO_COLOR").is_none()
}

pub fn printable(s: &str) -> String {
    s.chars()
        .filter(|c| *c == '\n' || *c == '\t' || !c.is_control())
        .collect()
}

fn paint(s: &str, code: &str) -> String {
    if color_enabled() {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_owned()
    }
}

pub fn accent(s: &str) -> String {
    paint(s, "1;38;2;126;208;211")
}

pub fn bold(s: &str) -> String {
    paint(s, "1")
}

pub fn muted(s: &str) -> String {
    paint(s, "38;5;245")
}

pub fn dim_italic(s: &str) -> String {
    paint(s, "2;3;38;5;245")
}

pub fn green(s: &str) -> String {
    paint(s, "38;5;114")
}

pub fn red(s: &str) -> String {
    paint(s, "38;5;203")
}

pub fn yellow(s: &str) -> String {
    paint(s, "38;5;221")
}

pub fn width() -> usize {
    terminal::size()
        .map_or(80, |(w, _)| w as usize)
        .saturating_sub(1)
        .clamp(20, 140)
}

pub fn clear_screen() -> Result<()> {
    if interactive() {
        execute!(
            io::stdout(),
            Clear(ClearType::All),
            crossterm::cursor::MoveTo(0, 0)
        )?;
    }
    Ok(())
}

pub fn print_help() {
    let mut current_group = "";
    for cmd in COMMANDS {
        if cmd.group != current_group {
            if !current_group.is_empty() {
                println!();
            }
            println!("  {}", bold(cmd.group));
            current_group = cmd.group;
        }
        let alias_hint = if cmd.aliases.is_empty() {
            String::new()
        } else {
            format!(" {}", muted(&format!("({})", cmd.aliases.join(", "))))
        };
        let label = if cmd.args.is_empty() {
            accent(cmd.name)
        } else {
            format!("{} {}", accent(cmd.name), muted(cmd.args))
        };
        let label_len = cmd.name.len()
            + if cmd.args.is_empty() {
                0
            } else {
                1 + cmd.args.len()
            };
        let pad = 28usize.saturating_sub(label_len).max(2);
        println!("    {}{}{}{}", label, " ".repeat(pad), cmd.desc, alias_hint);
    }
    println!("\n  {}", bold("Keyboard shortcuts"));
    for (keys, desc) in SHORTCUTS {
        let pad = 16usize.saturating_sub(display_width(keys)).max(2);
        println!("    {}{}{}", accent(keys), " ".repeat(pad), desc);
    }
    println!(
        "\n  {}",
        muted("Tip: type / to open the live command palette, @ to pick workspace files, or !cmd to run a shell command.")
    );
}

const SHORTCUTS: &[(&str, &str)] = &[
    ("Shift+Tab", "Cycle permission modes (ask → accept edits → plan)"),
    ("Ctrl+O", "Toggle thinking process display (show vs Thinking…)"),
    ("Esc Esc", "Open /rewind checkpoint picker (on empty prompt)"),
    ("Ctrl+L", "Clear terminal screen without clearing conversation"),
    ("Ctrl+R", "Reverse-search prompt history"),
    ("Alt+Enter", "Insert newline (also Ctrl+J / Shift+Enter)"),
    ("Tab", "Autocomplete slash command or @file path"),
    ("?", "Show shortcuts on empty prompt"),
    ("Ctrl+C", "Interrupt generation or clear draft (twice to exit)"),
    ("Ctrl+D", "Exit on empty prompt"),
];

pub fn print_colored_diff(text: &str) {
    for line in printable(text).lines() {
        if line.starts_with("+ ") || (line.starts_with('+') && !line.starts_with("+++")) {
            println!("  {}", green(line));
        } else if line.starts_with("- ") || (line.starts_with('-') && !line.starts_with("---")) {
            println!("  {}", red(line));
        } else if line.starts_with("@@") || line.starts_with("diff ") {
            println!("  {}", accent(line));
        } else {
            println!("  {}", muted(line));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Approval {
    AllowOnce,
    AcceptEdits,
    Decline,
}

pub fn approve_action(
    header: &str,
    body: &str,
    enabled: bool,
    offer_accept_edits: bool,
) -> Approval {
    if !enabled {
        println!("  {} Action declined (plan mode).", muted("⎿"));
        return Approval::Decline;
    }
    println!();
    println!("  {} {}", yellow("●"), bold(&printable(header)));
    if !body.is_empty() {
        print_colored_diff(body);
    }
    if !interactive() {
        eprint!("  Allow this action? [y/N] ");
        let _ = io::stderr().flush();
        let mut answer = String::new();
        if io::stdin().read_line(&mut answer).is_ok()
            && matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
        {
            return Approval::AllowOnce;
        }
        return Approval::Decline;
    }

    let prompt_line = if offer_accept_edits {
        format!(
            "  {} {}  {}  {}",
            yellow("?"),
            accent("[y] Allow"),
            muted("[a] Allow & accept edits"),
            muted("[n/Esc/Enter] Decline")
        )
    } else {
        format!(
            "  {} {}  {}",
            yellow("?"),
            accent("[y] Allow"),
            muted("[n/Esc/Enter] Decline")
        )
    };
    print!("{prompt_line} ");
    let _ = io::stdout().flush();

    let Ok(_raw) = RawGuard::start() else {
        println!();
        return Approval::Decline;
    };
    let decision = loop {
        match event::read() {
            Ok(Event::Key(k)) if k.kind != KeyEventKind::Release => match k.code {
                KeyCode::Char('y' | 'Y') => break Approval::AllowOnce,
                KeyCode::Char('a' | 'A') if offer_accept_edits => break Approval::AcceptEdits,
                KeyCode::Char('n' | 'N') | KeyCode::Esc | KeyCode::Enter => {
                    break Approval::Decline;
                }
                KeyCode::Char('c' | 'C') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                    break Approval::Decline;
                }
                _ => {}
            },
            Ok(_) => {}
            Err(_) => break Approval::Decline,
        }
    };
    drop(_raw);
    let label = match decision {
        Approval::AllowOnce => green("Allowed"),
        Approval::AcceptEdits => green("Allowed (mode → accept edits)"),
        Approval::Decline => muted("Declined"),
    };
    println!("\r\x1b[2K  {} {label}", muted("⎿"));
    decision
}

struct RawGuard;

impl RawGuard {
    fn start() -> Result<Self> {
        terminal::enable_raw_mode()?;
        let guard = Self;
        if let Err(e) = execute!(io::stdout(), EnableBracketedPaste)
            && e.kind() != io::ErrorKind::Unsupported
        {
            return Err(e.into());
        }
        Ok(guard)
    }
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), DisableBracketedPaste, Show);
        let _ = terminal::disable_raw_mode();
    }
}

fn fit(s: &str, max_cols: usize) -> String {
    let mut used = 0;
    let mut out = String::new();
    for c in s.chars() {
        let cw = c.width().unwrap_or(0);
        if used + cw > max_cols {
            break;
        }
        used += cw;
        out.push(c);
    }
    out
}

fn display_width(s: &str) -> usize {
    s.chars().map(|c| c.width().unwrap_or(0)).sum()
}

fn window(selected: usize, count: usize, max_rows: usize) -> std::ops::Range<usize> {
    let rows = terminal::size().map_or(max_rows, |(_, h)| {
        (h as usize).saturating_sub(8).clamp(2, max_rows)
    });
    let start = selected.saturating_sub(rows.saturating_sub(1));
    start..(start + rows).min(count)
}

pub struct PickerOption {
    pub label: String,
    pub detail: String,
    pub badge: String,
}

pub fn choose(
    title: &str,
    subtitle: Option<&str>,
    options: &[PickerOption],
    current: usize,
) -> Result<Option<usize>> {
    if options.is_empty() {
        return Ok(None);
    }
    if !interactive() {
        println!("{title}");
        for (i, opt) in options.iter().enumerate() {
            let mark = if i == current { "*" } else { " " };
            println!(
                " {mark}{:>2}. {}  {}  {}",
                i + 1,
                printable(&opt.label),
                printable(&opt.detail),
                printable(&opt.badge)
            );
        }
        return Ok(None);
    }

    let _raw = RawGuard::start()?;
    let mut out = io::stdout();
    let mut idx = current.min(options.len() - 1);
    let mut filter = String::new();
    let label_col = options
        .iter()
        .map(|o| display_width(&o.label))
        .max()
        .unwrap_or(10)
        .clamp(8, 34);

    loop {
        let needle = filter.to_ascii_lowercase();
        let matches: Vec<(usize, &PickerOption)> = options
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                needle.is_empty()
                    || o.label.to_ascii_lowercase().contains(&needle)
                    || o.detail.to_ascii_lowercase().contains(&needle)
                    || o.badge.to_ascii_lowercase().contains(&needle)
            })
            .collect();
        idx = idx.min(matches.len().saturating_sub(1));
        let w = width();
        queue!(out, Hide, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;

        let header = if filter.is_empty() {
            title.to_owned()
        } else {
            format!("{title}  /{}", printable(&filter))
        };
        write!(out, "  {}", accent(&fit(&header, w.saturating_sub(2))))?;
        let mut rows: u16 = 0;

        if let Some(sub) = subtitle {
            write!(out, "\r\n  {}", muted(&fit(sub, w.saturating_sub(2))))?;
            rows += 1;
        }

        if matches.is_empty() {
            write!(out, "\r\n  {}", muted("No matching options"))?;
            rows += 1;
        } else {
            let range = window(idx, matches.len(), 9);
            if range.start > 0 {
                write!(
                    out,
                    "\r\n  {}",
                    muted(&format!("  ↑ {} more above", range.start))
                )?;
                rows += 1;
            }
            for i in range.clone() {
                let (orig_i, opt) = matches[i];
                let pointer = if i == idx { "❯" } else { " " };
                let mark = if orig_i == current { "✓" } else { " " };
                let clean_label = printable(&opt.label);
                let pad = label_col.saturating_sub(display_width(&clean_label)) + 2;
                let suffix = if opt.badge.is_empty() {
                    printable(&opt.detail)
                } else if opt.detail.is_empty() {
                    printable(&opt.badge)
                } else {
                    format!("{}  ·  {}", printable(&opt.detail), printable(&opt.badge))
                };
                let full_line = format!(
                    " {pointer} {mark} {clean_label}{}{suffix}",
                    " ".repeat(pad)
                );
                let clipped = fit(&full_line, w);
                write!(
                    out,
                    "\r\n{}",
                    if i == idx {
                        accent(&clipped)
                    } else if orig_i == current {
                        bold(&clipped)
                    } else {
                        muted(&clipped)
                    }
                )?;
                rows += 1;
            }
            if range.end < matches.len() {
                write!(
                    out,
                    "\r\n  {}",
                    muted(&format!("  ↓ {} more below", matches.len() - range.end))
                )?;
                rows += 1;
            }
        }

        write!(
            out,
            "\r\n  {}",
            muted(&fit(
                "type to filter · ↑↓ select · enter confirm · esc cancel",
                w.saturating_sub(2)
            ))
        )?;
        rows += 1;

        queue!(out, MoveUp(rows), MoveToColumn(0))?;
        out.flush()?;

        let Event::Key(k) = event::read()? else {
            continue;
        };
        if k.kind == KeyEventKind::Release {
            continue;
        }
        let done = match k.code {
            KeyCode::Esc => Some(None),
            KeyCode::Char('c' | 'C') if k.modifiers.contains(KeyModifiers::CONTROL) => Some(None),
            KeyCode::Enter if !matches.is_empty() => Some(matches.get(idx).map(|(orig, _)| *orig)),
            KeyCode::Up => {
                if !matches.is_empty() {
                    idx = if idx == 0 { matches.len() - 1 } else { idx - 1 };
                }
                None
            }
            KeyCode::Down => {
                if !matches.is_empty() {
                    idx = (idx + 1) % matches.len();
                }
                None
            }
            KeyCode::Backspace => {
                filter.pop();
                idx = 0;
                None
            }
            KeyCode::Char(c)
                if !c.is_control() && !k.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                filter.push(c);
                idx = 0;
                None
            }
            _ => None,
        };
        if let Some(result) = done {
            execute!(out, MoveToColumn(0), Clear(ClearType::FromCursorDown), Show)?;
            return Ok(result);
        }
    }
}

pub struct PromptState {
    pub mode: Mode,
    pub locked: bool,
    pub model_badge: String,
    pub effort_badge: String,
    pub show_thinking: bool,
    pub context_badge: String,
    pub server_state: Option<Arc<AtomicU8>>,
    pub notice: Option<String>,
}

pub enum PromptAction {
    Submit(String),
    ToggleThinkingDisplay,
    Rewind,
    ClearScreen,
    Exit,
}

fn match_commands(query: &str) -> Vec<(&'static CommandDef, Option<&'static str>)> {
    let lower = query.to_ascii_lowercase();
    if lower == "/" {
        return COMMANDS.iter().map(|c| (c, None)).collect();
    }
    let needle = lower.trim_start_matches('/');
    let mut prefix_name = Vec::new();
    let mut prefix_alias = Vec::new();
    let mut fuzzy = Vec::new();

    for cmd in COMMANDS {
        if cmd.name.starts_with(&lower) {
            prefix_name.push((cmd, None));
        } else if let Some(alias) = cmd.aliases.iter().find(|a| a.starts_with(&lower)) {
            prefix_alias.push((cmd, Some(*alias)));
        } else if !needle.is_empty()
            && (cmd.name.contains(needle) || cmd.desc.to_ascii_lowercase().contains(needle))
        {
            fuzzy.push((cmd, None));
        }
    }
    prefix_name.extend(prefix_alias);
    prefix_name.extend(fuzzy);
    prefix_name
}

fn active_at_mention(buf: &[char], cursor: usize) -> Option<(usize, String)> {
    if cursor == 0 || cursor > buf.len() {
        return None;
    }
    let mut start = cursor;
    while start > 0 && !buf[start - 1].is_whitespace() {
        start -= 1;
    }
    if start < cursor && buf[start] == '@' {
        let raw: String = buf[start + 1..cursor].iter().collect();
        if !raw.starts_with('"') {
            return Some((start, raw));
        }
    }
    None
}

fn list_at_candidates(root: &Path, partial: &str) -> Vec<(String, bool)> {
    let (folder, prefix) = partial
        .rsplit_once('/')
        .map_or((".", partial), |(d, n)| (d, n));
    let Ok(ignore) = crate::policy::load_root_gitignore(root) else { return Vec::new(); };
    let Ok(dir) = crate::tools::resolve_with_ignore(root, folder, &ignore) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let lower_prefix = prefix.to_ascii_lowercase();
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.')
            || crate::policy::is_ignored_dir(&name)
            || crate::policy::is_secret_name(&name)
            || name.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            continue;
        }
        if !name.to_ascii_lowercase().starts_with(&lower_prefix)
            && !(lower_prefix.len() >= 2 && name.to_ascii_lowercase().contains(&lower_prefix))
        {
            continue;
        }
        let rel = if folder == "." {
            name
        } else {
            format!("{folder}/{name}")
        };
        let Ok(path) = crate::tools::resolve_with_ignore(root, &rel, &ignore) else {
            continue;
        };
        if path.is_dir() {
            dirs.push((format!("{rel}/"), true));
        } else {
            files.push((rel, false));
        }
        if dirs.len() + files.len() >= 64 {
            break;
        }
    }
    dirs.sort_unstable();
    files.sort_unstable();
    dirs.extend(files);
    dirs
}

pub fn prompt(
    state: &mut PromptState,
    root: &Path,
    history: &[String],
    draft_carry: &mut String,
) -> Result<PromptAction> {
    if !interactive() {
        let mut s = String::new();
        let n = io::stdin().read_line(&mut s)?;
        if n == 0 {
            return Ok(PromptAction::Exit);
        }
        return Ok(PromptAction::Submit(s.trim_end().to_owned()));
    }

    let _raw = RawGuard::start()?;
    let mut out = io::stdout();
    let w0 = width();
    write!(out, "\r\n{}\r\n", muted(&"─".repeat(w0)))?;

    let mut buf: Vec<char> = draft_carry.chars().collect();
    let mut cursor = buf.len();
    let mut selected: usize = 0;
    let mut dismissed = false;
    let mut hi = history.len();
    let mut saved_draft = String::new();
    let mut show_shortcuts = false;
    let mut search_mode = false;
    let mut search_query = String::new();
    let mut last_esc: Option<Instant> = None;
    let mut last_ctrl_c: Option<Instant> = None;
    let mut cached_at_key: Option<String> = None;
    let mut cached_at_matches: Vec<(String, bool)> = Vec::new();

    loop {
        let input: String = buf.iter().collect();
        let w = width();

        let slash_mode = !dismissed
            && !search_mode
            && input.starts_with('/')
            && !input.contains(char::is_whitespace);
        let cmd_matches = if slash_mode {
            match_commands(&input)
        } else {
            Vec::new()
        };

        let at_ctx = if !dismissed && !search_mode && !slash_mode {
            active_at_mention(&buf, cursor)
        } else {
            None
        };
        if let Some((_, partial)) = &at_ctx {
            if cached_at_key.as_deref() != Some(partial.as_str()) {
                cached_at_matches = list_at_candidates(root, partial);
                cached_at_key = Some(partial.clone());
            }
        } else if cached_at_key.is_some() {
            cached_at_key = None;
            cached_at_matches.clear();
        }
        let at_matches = &cached_at_matches;

        let menu_len = if !cmd_matches.is_empty() {
            cmd_matches.len()
        } else {
            at_matches.len()
        };
        selected = selected.min(menu_len.saturating_sub(1));

        // Reverse search match
        let search_hit: Option<&str> = if search_mode {
            let q = search_query.to_ascii_lowercase();
            history
                .iter()
                .rev()
                .find(|h| q.is_empty() || h.to_ascii_lowercase().contains(&q))
                .map(String::as_str)
        } else {
            None
        };

        // Compute visible horizontal window of input
        let mut start = cursor;
        let mut pos = 0;
        let max_input_w = w.saturating_sub(4);
        while start > 0 {
            let cw = if buf[start - 1] == '\n' {
                1
            } else {
                buf[start - 1].width().unwrap_or(1).max(1)
            };
            if pos + cw >= max_input_w {
                break;
            }
            pos += cw;
            start -= 1;
        }
        let visible: String = buf[start..]
            .iter()
            .map(|&c| {
                if c == '\n' {
                    '↵'
                } else if c.is_control() {
                    ' '
                } else {
                    c
                }
            })
            .collect();
        let displayed = fit(&visible, w.saturating_sub(2));

        queue!(out, Hide, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;

        if search_mode {
            let preview = search_hit.unwrap_or("(no match)");
            let line = fit(
                &format!("(reverse-i-search)`{search_query}': {}", printable(preview)),
                w.saturating_sub(2),
            );
            write!(out, "{} {}", accent("⌕"), line)?;
        } else {
            write!(
                out,
                "{} {}",
                accent("❯"),
                if input.is_empty() {
                    muted(&fit(
                        "Ask about this project, / for commands, @ for files, ? for shortcuts",
                        w.saturating_sub(2),
                    ))
                } else {
                    displayed
                }
            )?;
        }

        let mut rows: u16 = 0;

        // Render slash command dropdown
        if !cmd_matches.is_empty() {
            let range = window(selected, cmd_matches.len(), 8);
            if range.start > 0 {
                write!(
                    out,
                    "\r\n{}",
                    muted(&format!("   ↑ {} more", range.start))
                )?;
                rows += 1;
            }
            for i in range.clone() {
                let (cmd, alias) = cmd_matches[i];
                let extra_alias = alias.map_or(String::new(), |a| format!(" ({a})"));
                let name_col = format!("{}{extra_alias}", cmd.name);
                let pad = 16usize.saturating_sub(display_width(&name_col)).max(1);
                let line = fit(
                    &format!(
                        " {} {name_col}{}{}",
                        if i == selected { "❯" } else { " " },
                        " ".repeat(pad),
                        cmd.desc
                    ),
                    w,
                );
                write!(
                    out,
                    "\r\n{}",
                    if i == selected {
                        accent(&line)
                    } else {
                        muted(&line)
                    }
                )?;
                rows += 1;
            }
            if range.end < cmd_matches.len() {
                write!(
                    out,
                    "\r\n{}",
                    muted(&format!(
                        "   ↓ {} more  ·  ↑↓ select · Tab complete · Enter run · Esc close",
                        cmd_matches.len() - range.end
                    ))
                )?;
                rows += 1;
            } else {
                write!(
                    out,
                    "\r\n{}",
                    muted(&fit(
                        "   ↑↓ select · Tab complete · Enter run · Esc close",
                        w
                    ))
                )?;
                rows += 1;
            }
        } else if !at_matches.is_empty() {
            let range = window(selected, at_matches.len(), 7);
            for i in range {
                let (path, is_dir) = &at_matches[i];
                let tag = if *is_dir { "dir" } else { "file" };
                let line = fit(
                    &format!(
                        " {} @{:<32} {}",
                        if i == selected { "❯" } else { " " },
                        path,
                        tag
                    ),
                    w,
                );
                write!(
                    out,
                    "\r\n{}",
                    if i == selected {
                        accent(&line)
                    } else {
                        muted(&line)
                    }
                )?;
                rows += 1;
            }
            write!(
                out,
                "\r\n{}",
                muted(&fit("   ↑↓ select file · Tab/Enter insert · Esc close", w))
            )?;
            rows += 1;
        } else if show_shortcuts {
            for (keys, desc) in SHORTCUTS.iter().take(8) {
                let line = fit(&format!("   {keys:<14} {desc}"), w);
                write!(out, "\r\n{}", muted(&line))?;
                rows += 1;
            }
        }

        // Bottom rule + Claude Code-style status bar
        let mode_badge = if state.locked {
            format!("{} (locked)", state.mode.label())
        } else if state.mode == Mode::BypassPermissions {
            "⚠ bypass permissions (shift+tab to exit)".to_owned()
        } else {
            format!("{} (shift+tab)", state.mode.label())
        };
        let think_badge = if state.show_thinking {
            "thinking: show (ctrl+o)"
        } else {
            "thinking: hidden (ctrl+o)"
        };
        let server_status = state
            .server_state
            .as_ref()
            .map(|flag| flag.load(Ordering::Acquire));
        let still_loading = server_status == Some(crate::backend::STATE_LOADING);
        let server_part = match server_status {
            Some(crate::backend::STATE_LOADING) => " · loading…",
            Some(crate::backend::STATE_READY) => " · ready",
            Some(_) => " · stopped",
            None => "",
        };
        let tail = format!(
            "  ·  {}{server_part}  ·  {}  ·  {}  ·  {}",
            printable(&state.model_badge),
            printable(&state.effort_badge),
            think_badge,
            printable(&state.context_badge)
        );
        let status_line = if state.mode == Mode::BypassPermissions {
            let head = fit(&format!(" {mode_badge}"), w);
            let rem = w.saturating_sub(display_width(&head));
            format!("{}{}", red(&head), muted(&fit(&tail, rem)))
        } else {
            muted(&fit(&format!(" {mode_badge}{tail}"), w))
        };
        write!(out, "\r\n{}\r\n{}", muted(&"─".repeat(w)), status_line)?;
        rows += 2;

        if let Some(notice) = &state.notice {
            write!(out, "\r\n {}", muted(&fit(notice, w.saturating_sub(1))))?;
            rows += 1;
        }

        let col: usize = if search_mode {
            (21 + display_width(&search_query)).min(w)
        } else {
            let input_cols: usize = buf[start..cursor]
                .iter()
                .map(|&c| {
                    if c == '\n' || c.is_control() {
                        1
                    } else {
                        c.width().unwrap_or(0)
                    }
                })
                .sum();
            (2 + input_cols).min(w)
        };
        queue!(out, MoveUp(rows), MoveToColumn(col as u16), Show)?;
        out.flush()?;

        // While preloading in the background, wake briefly so the footer flips from
        // "loading…" to "ready" automatically as soon as llama-server is healthy.
        if still_loading && !event::poll(Duration::from_millis(200))? {
            continue;
        }
        // Clear one-shot notices after next keypress
        let ev = event::read()?;
        state.notice = None;

        let mut finish: Option<PromptAction> = None;
        match ev {
            Event::Paste(s) => {
                let chars: Vec<char> = s
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .chars()
                    .filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
                    .collect();
                let n = chars.len();
                buf.splice(cursor..cursor, chars);
                cursor += n;
                dismissed = true;
                show_shortcuts = false;
                search_mode = false;
                last_esc = None;
                last_ctrl_c = None;
            }
            Event::Key(k) if k.kind != KeyEventKind::Release => {
                if search_mode {
                    match k.code {
                        KeyCode::Esc => {
                            search_mode = false;
                            search_query.clear();
                        }
                        KeyCode::Enter => {
                            if let Some(hit) = search_hit {
                                buf = hit.chars().collect();
                                cursor = buf.len();
                            }
                            search_mode = false;
                            search_query.clear();
                            dismissed = true;
                        }
                        KeyCode::Backspace => {
                            search_query.pop();
                        }
                        KeyCode::Char('c' | 'C') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                            search_mode = false;
                            search_query.clear();
                        }
                        KeyCode::Char(c)
                            if !c.is_control() && !k.modifiers.contains(KeyModifiers::CONTROL) =>
                        {
                            search_query.push(c);
                        }
                        _ => {}
                    }
                } else {
                    let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
                    let alt = k.modifiers.contains(KeyModifiers::ALT);
                    let shift = k.modifiers.contains(KeyModifiers::SHIFT);

                    // Reset double-tap trackers on unrelated keys
                    if k.code != KeyCode::Esc {
                        last_esc = None;
                    }
                    if !(ctrl && matches!(k.code, KeyCode::Char('c' | 'C'))) {
                        last_ctrl_c = None;
                    }

                    match k.code {
                        KeyCode::BackTab => {
                            if !state.locked {
                                state.mode = state.mode.next();
                            }
                        }
                        KeyCode::Tab if shift => {
                            if !state.locked {
                                state.mode = state.mode.next();
                            }
                        }
                        KeyCode::Tab if !cmd_matches.is_empty() => {
                            let mut completed: Vec<char> =
                                cmd_matches[selected].0.name.chars().collect();
                            completed.push(' ');
                            buf = completed;
                            cursor = buf.len();
                            selected = 0;
                        }
                        KeyCode::Tab if !at_matches.is_empty() => {
                            if let Some((start_idx, _)) = &at_ctx {
                                let (path, is_dir) = &at_matches[selected];
                                let mut replacement: Vec<char> = format!("@{path}").chars().collect();
                                if !is_dir {
                                    replacement.push(' ');
                                }
                                let len = replacement.len();
                                buf.splice(*start_idx..cursor, replacement);
                                cursor = *start_idx + len;
                                selected = 0;
                            }
                        }
                        KeyCode::Char('o' | 'O') if ctrl => {
                            *draft_carry = buf.iter().collect();
                            finish = Some(PromptAction::ToggleThinkingDisplay);
                        }
                        KeyCode::Char('l' | 'L') if ctrl => {
                            *draft_carry = buf.iter().collect();
                            finish = Some(PromptAction::ClearScreen);
                        }
                        KeyCode::Char('r' | 'R') if ctrl => {
                            search_mode = true;
                            search_query.clear();
                            show_shortcuts = false;
                        }
                        KeyCode::Char('j' | 'J') if ctrl => {
                            buf.insert(cursor, '\n');
                            cursor += 1;
                            dismissed = true;
                        }
                        KeyCode::Char('a' | 'A') if ctrl => cursor = 0,
                        KeyCode::Char('e' | 'E') if ctrl => cursor = buf.len(),
                        KeyCode::Char('u' | 'U') if ctrl => {
                            buf.drain(..cursor);
                            cursor = 0;
                            dismissed = false;
                            selected = 0;
                        }
                        KeyCode::Char('k' | 'K') if ctrl => {
                            buf.truncate(cursor);
                        }
                        KeyCode::Char('w' | 'W') if ctrl => {
                            let orig = cursor;
                            while cursor > 0 && buf[cursor - 1].is_whitespace() {
                                cursor -= 1;
                            }
                            while cursor > 0 && !buf[cursor - 1].is_whitespace() {
                                cursor -= 1;
                            }
                            buf.drain(cursor..orig);
                            dismissed = false;
                            selected = 0;
                        }
                        KeyCode::Char('c' | 'C') if ctrl => {
                            if !buf.is_empty() {
                                buf.clear();
                                cursor = 0;
                                dismissed = false;
                                selected = 0;
                                show_shortcuts = false;
                            } else if last_ctrl_c
                                .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
                            {
                                draft_carry.clear();
                                finish = Some(PromptAction::Exit);
                            } else {
                                last_ctrl_c = Some(Instant::now());
                                state.notice =
                                    Some("Press Ctrl+C again (or Ctrl+D) to exit".to_owned());
                            }
                        }
                        KeyCode::Char('d' | 'D') if ctrl && buf.is_empty() => {
                            draft_carry.clear();
                            finish = Some(PromptAction::Exit);
                        }
                        KeyCode::Esc => {
                            if show_shortcuts {
                                show_shortcuts = false;
                            } else if !cmd_matches.is_empty() || !at_matches.is_empty() {
                                dismissed = true;
                            } else if !buf.is_empty() {
                                if last_esc
                                    .is_some_and(|t| t.elapsed() < Duration::from_millis(700))
                                {
                                    buf.clear();
                                    cursor = 0;
                                    last_esc = None;
                                } else {
                                    last_esc = Some(Instant::now());
                                    state.notice =
                                        Some("Press Esc again to clear input".to_owned());
                                }
                            } else if last_esc
                                .is_some_and(|t| t.elapsed() < Duration::from_millis(700))
                            {
                                draft_carry.clear();
                                finish = Some(PromptAction::Rewind);
                            } else {
                                last_esc = Some(Instant::now());
                                state.notice =
                                    Some("Press Esc again to open /rewind".to_owned());
                            }
                        }
                        KeyCode::Enter if alt || shift => {
                            buf.insert(cursor, '\n');
                            cursor += 1;
                            dismissed = true;
                            show_shortcuts = false;
                        }
                        KeyCode::Enter => {
                            if !at_matches.is_empty() {
                                if let Some((start_idx, _)) = &at_ctx {
                                    let (path, is_dir) = &at_matches[selected];
                                    let mut replacement: Vec<char> =
                                        format!("@{path}").chars().collect();
                                    if !is_dir {
                                        replacement.push(' ');
                                    }
                                    let len = replacement.len();
                                    buf.splice(*start_idx..cursor, replacement);
                                    cursor = *start_idx + len;
                                    selected = 0;
                                }
                            } else if !cmd_matches.is_empty() {
                                draft_carry.clear();
                                finish = Some(PromptAction::Submit(
                                    cmd_matches[selected].0.name.to_owned(),
                                ));
                            } else {
                                draft_carry.clear();
                                finish = Some(PromptAction::Submit(input));
                            }
                        }
                        KeyCode::Up | KeyCode::Down if menu_len > 0 => {
                            if k.code == KeyCode::Up {
                                selected = (selected + menu_len - 1) % menu_len;
                            } else {
                                selected = (selected + 1) % menu_len;
                            }
                        }
                        KeyCode::Up | KeyCode::Down => {
                            if hi == history.len() {
                                saved_draft = input;
                            }
                            hi = if k.code == KeyCode::Up {
                                hi.saturating_sub(1)
                            } else {
                                (hi + 1).min(history.len())
                            };
                            buf = history.get(hi).unwrap_or(&saved_draft).chars().collect();
                            cursor = buf.len();
                            dismissed = true;
                            show_shortcuts = false;
                        }
                        KeyCode::Left if ctrl || alt => {
                            while cursor > 0 && buf[cursor - 1].is_whitespace() {
                                cursor -= 1;
                            }
                            while cursor > 0 && !buf[cursor - 1].is_whitespace() {
                                cursor -= 1;
                            }
                        }
                        KeyCode::Right if ctrl || alt => {
                            while cursor < buf.len() && !buf[cursor].is_whitespace() {
                                cursor += 1;
                            }
                            while cursor < buf.len() && buf[cursor].is_whitespace() {
                                cursor += 1;
                            }
                        }
                        KeyCode::Left => cursor = cursor.saturating_sub(1),
                        KeyCode::Right => cursor = (cursor + 1).min(buf.len()),
                        KeyCode::Home => cursor = 0,
                        KeyCode::End => cursor = buf.len(),
                        KeyCode::Backspace if cursor > 0 => {
                            cursor -= 1;
                            buf.remove(cursor);
                            dismissed = false;
                            selected = 0;
                            show_shortcuts = false;
                        }
                        KeyCode::Delete if cursor < buf.len() => {
                            buf.remove(cursor);
                            dismissed = false;
                            selected = 0;
                        }
                        KeyCode::Char('?') if buf.is_empty() && !ctrl => {
                            show_shortcuts = !show_shortcuts;
                        }
                        KeyCode::Char(c) if !c.is_control() && (!ctrl || alt) => {
                            buf.insert(cursor, c);
                            cursor += 1;
                            selected = 0;
                            dismissed = false;
                            show_shortcuts = false;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if let Some(action) = finish {
            match &action {
                PromptAction::Submit(text) => {
                    queue!(out, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;
                    if !text.trim().is_empty() {
                        write!(
                            out,
                            "{} {}\r\n",
                            accent("❯"),
                            printable(text).replace('\n', "\r\n  ")
                        )?;
                    } else {
                        queue!(out, MoveUp(1), MoveToColumn(0), Clear(ClearType::FromCursorDown))?;
                    }
                }
                _ => {
                    queue!(out, MoveUp(1), MoveToColumn(0), Clear(ClearType::FromCursorDown))?;
                }
            }
            out.flush()?;
            return Ok(action);
        }
    }
}

/// Non-blocking single-line spinner for model loading, prompt prefill, and collapsed `Thinking…`.
pub struct Spinner {
    stop: Arc<AtomicBool>,
    label: Arc<Mutex<String>>,
    handle: Option<JoinHandle<()>>,
    tty: bool,
}

impl Spinner {
    pub fn start(initial: impl Into<String>) -> Self {
        let initial = initial.into();
        let tty = interactive();
        let stop = Arc::new(AtomicBool::new(false));
        let label = Arc::new(Mutex::new(initial.clone()));
        if !tty {
            eprintln!("  {initial}");
            return Self {
                stop,
                label,
                handle: None,
                tty,
            };
        }
        let stop_bg = stop.clone();
        let label_bg = label.clone();
        let started = Instant::now();
        let handle = thread::spawn(move || {
            const FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let mut idx = 0usize;
            while !stop_bg.load(Ordering::Relaxed) {
                let text = label_bg.lock().map(|g| g.clone()).unwrap_or_default();
                let secs = started.elapsed().as_secs_f32();
                let line = if secs >= 1.0 {
                    format!("  {} {text} ({secs:.1}s)", FRAMES[idx % FRAMES.len()])
                } else {
                    format!("  {} {text}", FRAMES[idx % FRAMES.len()])
                };
                let mut err = io::stderr().lock();
                let _ = write!(err, "\r\x1b[2K{}", muted(&fit(&line, width())));
                let _ = err.flush();
                idx = idx.wrapping_add(1);
                for _ in 0..8 {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(12));
                }
            }
        });
        Self {
            stop,
            label,
            handle: Some(handle),
            tty,
        }
    }

    pub fn set_label(&self, next: impl Into<String>) {
        if let Ok(mut g) = self.label.lock() {
            *g = next.into();
        }
    }

    pub fn clear(mut self) {
        self.shutdown(true);
    }

    fn shutdown(&mut self, erase_line: bool) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        if self.tty && erase_line {
            let mut err = io::stderr().lock();
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.shutdown(true);
    }
}
