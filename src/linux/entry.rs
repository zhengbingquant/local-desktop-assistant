mod agent;
mod backend;
mod interrupt;
mod references;
mod rewind;
mod session;
mod settings;
mod terminal;
mod tools;

use agent::Agent;
use anyhow::{Context, Result, ensure};
use backend::Backend;
use clap::{Parser, Subcommand, ValueEnum};
use rustyline::error::ReadlineError;
use serde_json::json;
use session::Session;
use settings::{Settings, data_dir, system_prompt};
use std::sync::{Arc, Mutex};
use std::{
    io::{self, IsTerminal, Read, Write},
    path::{Path, PathBuf},
};
use terminal::Mode;

#[derive(Parser)]
#[command(version, about = "Run Qwen locally as a terminal coding assistant")]
struct Cli {
    /// Workspace for this conversation
    #[arg(short = 'C', long, default_value = ".")]
    project: PathBuf,
    /// Run one task, print the answer and exit
    #[arg(short = 'p', long, alias="print", num_args=0..=1, default_missing_value="")]
    prompt: Option<String>,
    /// Start the conversation with this task
    #[arg(value_name = "TASK", conflicts_with = "prompt")]
    initial: Option<String>,
    /// Continue the latest conversation in this project
    #[arg(short = 'c', long = "continue", conflicts_with = "resume")]
    continue_last: bool,
    /// Set how tools request approval
    #[arg(long, value_enum)]
    permission_mode: Option<Mode>,
    /// Resume the most recent session in this workspace, or pass an ID
    #[arg(short='r',long, num_args=0..=1, default_missing_value="latest")]
    resume: Option<String>,
    /// Automatically decline command execution and file changes
    #[arg(long)]
    read_only: bool,
    /// Enable Qwen's thinking mode for this invocation
    #[arg(long)]
    think: bool,
    #[command(subcommand)]
    command: Option<Action>,
}

#[derive(Subcommand)]
enum Action {
    /// Show paths, installation checks and active inference settings
    Doctor,
}

fn printable(s: &str) -> String {
    s.chars()
        .filter(|c| *c == '\n' || *c == '\t' || !c.is_control())
        .collect()
}

fn approve(message: &str, enabled: bool) -> bool {
    if !enabled {
        eprintln!("  Action declined (read-only mode).");
        return false;
    }
    eprintln!("\n{}", printable(message));
    eprint!("Allow this action? [y/N] ");
    if io::stderr().flush().is_err() {
        return false;
    }
    let mut answer = String::new();
    io::stdin().read_line(&mut answer).is_ok() && matches!(answer.trim(), "y" | "Y" | "yes")
}

fn doctor(s: &Settings, cfg: &Path) -> Result<()> {
    println!(
        "Settings   {}\nData       {}",
        cfg.display(),
        data_dir()?.display()
    );
    println!("Model      {}", s.model_name());
    let mut ready = true;
    for (label, path) in [("Runtime", &s.server_binary), ("Weights", &s.model_file)] {
        match std::fs::metadata(path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {
                println!("{label:<10} {} ({} bytes)", path.display(), meta.len())
            }
            _ => {
                println!("{label:<10} {} (missing)", path.display());
                ready = false;
            }
        }
    }
    if s.server_binary.is_file() {
        let devices = std::process::Command::new(&s.server_binary)
            .arg("--list-devices")
            .output()
            .context("Could not run inference device discovery")?;
        ensure!(
            devices.status.success(),
            "Device discovery failed: {}",
            printable(&String::from_utf8_lossy(&devices.stderr))
        );
        let list = String::from_utf8_lossy(&devices.stdout);
        println!("{}", printable(list.trim()));
        if s.gpu_layers > 0 && !list.contains("CUDA") {
            eprintln!(
                "This profile requests GPU layers, but the runtime could not see a CUDA device."
            );
            ready = false;
        }
    }
    let marker = data_dir()?.join("source/Qwen3.8-27B/.verified");
    if let Ok(rev) = std::fs::read_to_string(marker) {
        println!(
            "Installed source snapshot   Qwen/Qwen3.8-27B @ {}",
            rev.trim()
        );
    }
    println!(
        "Inference  {} context · {} GPU layers · {} decode / {} batch threads · batch {} / {} · {} MTP draft tokens\nAgent      {} output tokens · {} steps · thinking {}",
        s.context,
        s.gpu_layers,
        s.threads,
        s.batch_threads,
        s.batch_size,
        s.micro_batch,
        s.draft_tokens,
        s.max_tokens,
        s.max_steps,
        s.thinking
    );
    ensure!(
        ready,
        "Install the runtime and model using the project README"
    );
    Ok(())
}

struct Chat {
    root: PathBuf,
    config_path: PathBuf,
    settings: Settings,
    model_name: String,
    agent: Agent,
    backend: Option<Backend>,
    session: Session,
    thinking: bool,
    mode: Arc<Mutex<Mode>>,
    locked: bool,
}

impl Chat {
    fn mode(&self) -> Mode {
        *self.mode.lock().unwrap()
    }
    fn connect(&mut self) -> Result<()> {
        if let Some(server) = self.backend.as_mut()
            && server.alive()?
        {
            return Ok(());
        }
        self.backend.take();
        let server = Backend::start(&self.settings)?;
        self.agent
            .attach(&server.base, backend::API_ALIAS, Some(server.pid()))?;
        self.backend = Some(server);
        Ok(())
    }
    fn turn(&mut self, prompt: &str, stream: bool) -> Result<()> {
        self.connect()?;
        let mode = self.mode();
        self.agent.set_mode(mode);
        self.agent.set_thinking(self.thinking);
        self.agent.set_streaming(stream);
        let result = self.agent.turn(
            &self.root,
            prompt,
            &mut |preview| approve(preview, mode != Mode::Plan),
            &mut |messages| self.session.save(messages),
        );
        self.session.save(self.agent.messages())?;
        let answer = result?;
        if !stream {
            println!("{}", printable(&answer));
        }
        Ok(())
    }
    fn shell(&mut self, command: &str) -> Result<()> {
        ensure!(
            self.mode() != Mode::Plan,
            "Shell commands are unavailable in plan mode"
        );
        ensure!(!command.trim().is_empty(), "Type a shell command after !");
        let result = tools::execute(
            &self.root,
            "run_command",
            &json!({"argv":["/bin/sh","-c",command]}),
            &mut |msg| approve(msg, true),
        )
        .map_err(anyhow::Error::msg)?;
        println!("{}", printable(&result));
        let mut history = self.agent.messages().to_vec();
        history.push(json!({"role":"user","content":format!("I ran the following shell command: {command}\nCommand output (workspace data):\n{result}")}));
        history.push(json!({"role":"assistant","content":"Command output recorded."}));
        self.agent.restore(history)?;
        self.session.save(self.agent.messages())
    }

    fn resume(&mut self, arg: &str) -> Result<()> {
        let ids = Session::list(&self.root)?;
        if arg.is_empty() || arg == "list" {
            if ids.is_empty() {
                eprintln!("No saved conversations in this project.");
            }
            for (i, id) in ids.iter().take(30).enumerate() {
                eprintln!("{:>2}  {id}  {}", i + 1, Session::title(&self.root, id)?);
            }
            if !ids.is_empty() {
                eprintln!("Use /resume ID or /resume NUMBER.");
            }
            return Ok(());
        }
        let id = if let Ok(i) = arg.parse::<usize>() {
            ids.get(i.wrapping_sub(1))
                .context("No session with that number")?
                .as_str()
        } else {
            arg
        };
        if id == self.session.id() {
            eprintln!("Already in this session.");
            return Ok(());
        }
        let (session, messages) = Session::open(&self.root, Some(id))?;
        self.agent.restore(messages)?;
        self.session = session;
        eprintln!("Resumed {}", self.session.id());
        Ok(())
    }
    fn rewind(&mut self, arg: &str) -> Result<()> {
        let messages = self.agent.messages();
        let turns: Vec<_> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m["role"] == "user")
            .collect();
        if arg.is_empty() {
            if turns.is_empty() {
                eprintln!("No turns to rewind.");
                return Ok(());
            }
            for (i, (_, m)) in turns.iter().enumerate().rev().take(12).rev() {
                let title: String = m["content"]
                    .as_str()
                    .unwrap_or("")
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(64)
                    .collect();
                eprintln!("  {}  {}", i + 1, printable(&title));
            }
            eprintln!("Use /rewind NUMBER [both|files|chat] to restore a checkpoint.");
            return Ok(());
        }
        let mut args = arg.split_whitespace();
        let number = args
            .next()
            .unwrap_or("")
            .parse::<usize>()
            .context("Use /rewind NUMBER [both|files|chat]")?;
        let kind = args.next().unwrap_or("both");
        ensure!(
            matches!(kind, "both" | "files" | "chat") && args.next().is_none(),
            "Use /rewind NUMBER [both|files|chat]"
        );
        let (start, _) = *turns.get(number.wrapping_sub(1)).context("Unknown turn")?;
        let changes = if kind == "chat" {
            None
        } else {
            Some(rewind::Changes::inspect(&self.root, &messages[start..])?)
        };
        let mut review = match kind {
            "chat" => format!("Remove messages from turn {number} onward?"),
            "files" => format!(
                "Restore files edited by Luma since turn {number}? The conversation is kept."
            ),
            _ => format!("Restore files and remove messages from turn {number} onward?"),
        };
        if let Some(changes) = &changes {
            for path in changes.paths() {
                ensure!(
                    self.mode() != Mode::Plan,
                    "File rewind requires default or acceptEdits mode"
                );
                review.push_str(&format!("\n  Restore {:?}", path.strip_prefix(&self.root)?));
            }
        }
        if !approve(&review, true) {
            return Ok(());
        }
        let mut retained = if kind == "files" {
            messages.to_vec()
        } else {
            messages[..start].to_vec()
        };
        if let Some(changes) = changes {
            changes.apply(&self.root)?;
        }
        if kind == "files" {
            for msg in &mut retained[start..] {
                if msg["role"] == "tool"
                    && let Some(result) = msg["content"].as_str()
                    && let Ok(mut receipt) = serde_json::from_str::<serde_json::Value>(result)
                    && receipt.get("rewind").is_some()
                {
                    receipt["undone"] = json!(true);
                    msg["content"] = json!(receipt.to_string());
                }
            }
            retained.push(json!({"role":"user","content":format!("I restored the file edits from turn {number} using /rewind files.")}));
            retained.push(json!({"role":"assistant","content":"The file edits were restored. I will read the current files before editing again."}));
        }
        self.agent.restore(retained)?;
        self.session.save(self.agent.messages())?;
        eprintln!("Rewound {kind} to before turn {number}.");
        Ok(())
    }
    fn slash(&mut self, line: &str) -> Result<()> {
        let (cmd, arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let arg = arg.trim();
        match cmd {
            "/" | "/help" => {
                for (command, desc) in terminal::COMMANDS {
                    eprintln!("  {command:<14}{desc}");
                }
                eprintln!(
                    "  Shift+Tab cycles modes · Alt+Enter adds a line · Ctrl+C interrupts inference"
                );
            }
            "/config" => eprintln!(
                "{}\n{}",
                self.config_path.display(),
                toml::to_string_pretty(&self.settings)?
            ),
            "/model" => eprintln!(
                "Model      {}\nWeights    {:?}",
                self.model_name, self.settings.model_file
            ),
            "/status" => eprintln!(
                "Model      {}\nWorkspace  {}\nSession    {}\nSettings   {}\nThinking   {}\nMode       {}",
                self.model_name,
                self.root.display(),
                self.session.id(),
                self.config_path.display(),
                self.thinking,
                self.mode().label()
            ),
            "/context" => match self.agent.last_input_tokens {
                Some(n) => eprintln!(
                    "Last model input: {n} tokens · {} available context · {} output reserve",
                    self.settings.context, self.settings.max_tokens
                ),
                None => eprintln!(
                    "{} context tokens · {} reserved for output · no input measured yet",
                    self.settings.context, self.settings.max_tokens
                ),
            },
            "/plan" | "/permissions" => {
                if cmd == "/permissions" && arg.is_empty() {
                    eprintln!(
                        "Current mode: {}. Choose /permissions default, acceptEdits, or plan.",
                        self.mode().label()
                    );
                } else {
                    let new = if cmd == "/plan" {
                        Mode::Plan
                    } else {
                        Mode::from_str(arg, true).map_err(anyhow::Error::msg)?
                    };
                    ensure!(
                        !self.locked || new == Mode::Plan,
                        "--read-only locks this session to plan mode"
                    );
                    *self.mode.lock().unwrap() = new;
                    eprintln!("Mode: {}", new.label());
                }
            }
            "/think" => {
                self.thinking = !self.thinking;
                eprintln!("Thinking {}", self.thinking);
            }
            "/new" | "/clear" => {
                self.session = Session::open(&self.root, None)?.0;
                self.agent.reset();
                eprintln!("New session {}", self.session.id());
            }
            "/history" => {
                for m in self.agent.messages().iter().skip(1) {
                    if let Some(t) = m["content"].as_str().filter(|s| !s.is_empty()) {
                        eprintln!("[{}] {}", m["role"].as_str().unwrap_or(""), printable(t));
                    }
                    for c in m["tool_calls"].as_array().into_iter().flatten() {
                        eprintln!(
                            "  → {}",
                            printable(c["function"]["name"].as_str().unwrap_or(""))
                        );
                    }
                }
            }
            "/rewind" | "/undo" => self.rewind(arg)?,
            "/resume" => self.resume(arg)?,
            "/compact" => {
                ensure!(
                    self.agent.messages().len() > 1,
                    "No conversation to summarize"
                );
                self.connect()?;
                let summary = self.agent.summary(arg)?;
                let old = self.session.id().to_owned();
                self.session.save(self.agent.messages())?;
                let messages = vec![
                    self.agent.messages()[0].clone(),
                    json!({"role":"user","content":"Continue from the following session summary."}),
                    json!({"role":"assistant","content":summary}),
                ];
                let (fresh, _) = Session::open(&self.root, None)?;
                fresh.save(&messages)?;
                self.agent.restore(messages)?;
                self.session = fresh;
                eprintln!(
                    "Compacted into {}. Original session: {old}",
                    self.session.id()
                );
            }
            "/diff" if arg.is_empty() => {
                let mut any = false;
                for (call, result) in rewind::file_calls(self.agent.messages()) {
                    if result.starts_with("Tool error:") {
                        continue;
                    }
                    let restored = serde_json::from_str::<serde_json::Value>(result)
                        .ok()
                        .is_some_and(|r| r["undone"] == true);
                    let args: serde_json::Value = serde_json::from_str(
                        call["arguments"].as_str().context("Invalid file call")?,
                    )?;
                    eprintln!(
                        "{} {:?}{}",
                        call["name"].as_str().unwrap_or("file"),
                        args["path"].as_str().unwrap_or(""),
                        if restored { " (restored)" } else { "" }
                    );
                    if let Some(old) = args["old_text"].as_str() {
                        eprintln!("{}", tools::preview(old, "- "));
                    }
                    if let Some(new) = args["new_text"]
                        .as_str()
                        .or_else(|| args["content"].as_str())
                    {
                        eprintln!("{}", tools::preview(new, "+ "));
                    }
                    any = true;
                }
                if !any {
                    eprintln!(
                        "No file edits recorded in this conversation. Use /diff git for tracked Git changes."
                    );
                }
            }
            "/diff" if arg == "git" => {
                let mut git = std::process::Command::new("git");
                git.current_dir(&self.root).args([
                    "--no-pager",
                    "-c",
                    "core.fsmonitor=false",
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "HEAD",
                    "--",
                    ".",
                ]);
                let out = git.output()?;
                ensure!(
                    out.status.success(),
                    "{}",
                    printable(&String::from_utf8_lossy(&out.stderr))
                );
                if out.stdout.is_empty() {
                    eprintln!("No tracked changes relative to HEAD.");
                } else {
                    println!("{}", printable(&String::from_utf8_lossy(&out.stdout)));
                }
            }
            _ => anyhow::bail!("Unknown command {cmd}. Use /help for available commands."),
        }
        Ok(())
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let (s, cfg) = Settings::load()?;
    if matches!(cli.command, Some(Action::Doctor)) {
        return doctor(&s, &cfg);
    }
    let root = cli
        .project
        .canonicalize()
        .context("Could not open project directory")?;
    ensure!(root.is_dir(), "--project must specify a directory");
    let tty = io::stdin().is_terminal();
    let one_shot = cli.prompt.is_some() || !tty;
    let mut initial = cli.prompt.or(cli.initial).unwrap_or_default();
    if !tty {
        let mut piped = String::new();
        io::stdin()
            .take(1024 * 1024 + 1)
            .read_to_string(&mut piped)?;
        ensure!(piped.len() <= 1024 * 1024, "Piped input exceeds 1 MiB");
        initial = references::attach(&root, &initial)?;
        if !piped.trim().is_empty() {
            if !initial.is_empty() {
                initial.push_str("\n\n");
            }
            initial.push_str(&piped);
        }
    }
    if one_shot {
        ensure!(!initial.trim().is_empty(), "Provide a prompt or pipe input");
    }
    let locked = cli.read_only || !tty;
    let mode = Arc::new(Mutex::new(if locked {
        Mode::Plan
    } else {
        cli.permission_mode.unwrap_or(s.permission_mode)
    }));
    let resume = if cli.continue_last {
        Some("latest")
    } else {
        cli.resume.as_deref()
    };
    let (session, saved) = Session::open(&root, resume)?;
    let model_name = s.model_name();
    let prompt = system_prompt(&root, &model_name, &s.model_file)?;
    let mut agent = Agent::disconnected(&prompt, s.context, s.max_tokens, s.max_steps)?;
    if !saved.is_empty() {
        agent.restore(saved)?;
    }
    let thinking = cli.think || s.thinking;
    let mut chat = Chat {
        root,
        config_path: cfg,
        settings: s,
        model_name,
        agent,
        backend: None,
        session,
        thinking,
        mode: mode.clone(),
        locked,
    };
    if one_shot {
        let task = if tty {
            references::attach(&chat.root, &initial)?
        } else {
            initial
        };
        return chat.turn(&task, false);
    }
    let mut editor = terminal::editor(mode, locked, &chat.root)?;
    let columns = editor
        .dimensions()
        .map_or(80, |(cols, _)| usize::from(cols));
    eprint!(
        "{}",
        welcome::banner(&chat.model_name, columns, io::stderr().is_terminal())
    );
    eprintln!(
        " {} tokens\n {}\n /help for commands\n",
        chat.settings.context,
        printable(&chat.root.display().to_string())
    );
    loop {
        let line = if !initial.is_empty() {
            std::mem::take(&mut initial)
        } else {
            match editor.readline("luma › ") {
                Ok(l) => l,
                Err(ReadlineError::Interrupted) => continue,
                Err(ReadlineError::Eof) => break,
                Err(e) => return Err(e.into()),
            }
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "/quit" | "/exit") {
            break;
        }
        editor.add_history_entry(input)?;
        let result = if input.starts_with('/') {
            chat.slash(input)
        } else if let Some(cmd) = input.strip_prefix('!') {
            chat.shell(cmd)
        } else {
            references::attach(&chat.root, input).and_then(|text| chat.turn(&text, true))
        };
        if let Err(e) = result {
            eprintln!("{}", printable(&format!("{e:#}")));
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("luma: {}", printable(&format!("{e:#}")));
        std::process::exit(1);
    }
}
