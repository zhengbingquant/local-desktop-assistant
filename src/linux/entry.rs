mod agent;
mod backend;
mod interrupt;
mod models;
mod references;
mod rewind;
mod session;
mod settings;
mod terminal;
mod tools;

use agent::Agent;
use anyhow::{Context, Result, bail, ensure};
use backend::Backend;
use clap::{Parser, Subcommand};
use models::{Effort, HardwareProfile, ModelInfo};
use serde_json::json;
use session::Session;
use settings::{Settings, data_dir, system_prompt};
use std::{
    fs,
    io::{self, IsTerminal, Read},
    path::{Path, PathBuf},
};
use terminal::{
    Approval, Mode, PickerOption, PromptAction, PromptState, accent, bold, muted, printable, red,
    yellow,
};

#[derive(Parser)]
#[command(version, about = "Local-first terminal coding assistant")]
struct Cli {
    /// Workspace for this conversation
    #[arg(short = 'C', long, default_value = ".")]
    project: PathBuf,
    /// Run one task, print the answer and exit
    #[arg(short = 'p', long, alias = "print", num_args = 0..=1, default_missing_value = "")]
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
    #[arg(short = 'r', long, num_args = 0..=1, default_missing_value = "latest")]
    resume: Option<String>,
    /// Automatically decline command execution and file changes
    #[arg(long)]
    read_only: bool,
    /// Bypass all tool approval prompts (auto-approve file edits and commands for this session only)
    #[arg(long, conflicts_with = "read_only")]
    dangerously_skip_permissions: bool,
    /// Enable reasoning mode for this invocation
    #[arg(long)]
    think: bool,
    /// Set thinking effort level (off, low, medium, high)
    #[arg(long, value_enum)]
    effort: Option<Effort>,
    /// Show the model's live thinking process instead of compact "Thinking…"
    #[arg(long)]
    show_thinking: bool,
    /// Select a local GGUF model by filename fragment or path
    #[arg(short = 'm', long)]
    model: Option<String>,
    #[command(subcommand)]
    command: Option<Action>,
}

#[derive(Subcommand)]
enum Action {
    /// Show paths, installation checks and active inference settings
    Doctor,
}

fn split_approval_preview(raw: &str) -> (&str, &str) {
    match raw.split_once('\n') {
        Some((head, body)) => (head, body),
        None => (raw, ""),
    }
}

fn doctor(s: &Settings, cfg: &Path) -> Result<()> {
    let hw = HardwareProfile::detect();
    let discovered = models::discover(s);
    println!(
        "Settings   {}\nData       {}",
        cfg.display(),
        data_dir()?.display()
    );
    let default_path = fs::canonicalize(&s.model_file).unwrap_or_else(|_| s.model_file.clone());
    let inspected = discovered.iter().find(|m| m.path == default_path);
    let mut ready = inspected.is_some();
    if !ready && s.model_file.is_file() {
        eprintln!("Could not read GGUF metadata from {}", s.model_file.display());
    }
    let active_model = inspected.cloned().unwrap_or_else(|| ModelInfo::fallback(&s.model_file));
    if active_model.is_moe() {
        println!(
            "Model      {} ({} · {}x{} MoE, {} active · core {:.2} GiB + engram {:.2} GiB)",
            active_model.name,
            active_model.quant.label,
            active_model.block_count,
            active_model.expert_count,
            active_model.expert_used_count,
            active_model.core_size_bytes as f64 / (1u64 << 30) as f64,
            active_model.engram_size_bytes as f64 / (1u64 << 30) as f64,
        );
    } else {
        println!("Model      {} ({})", active_model.name, active_model.quant.label);
    }
    if let Some(ple) = &active_model.ple_path {
        println!("Engram PLE {}", ple.display());
    }
    for (label, path) in [("Runtime", &s.server_binary), ("Weights", &s.model_file)] {
        match fs::metadata(path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {
                let len = meta.len();
                let size = if len >= 1 << 30 {
                    format!("{:.2} GiB", len as f64 / (1u64 << 30) as f64)
                } else if len >= 1 << 20 {
                    format!("{:.1} MiB", len as f64 / (1u64 << 20) as f64)
                } else {
                    format!("{:.1} KiB", len as f64 / 1024.0)
                };
                println!("{label:<10} {} ({size})", path.display())
            }
            _ => {
                println!("{label:<10} {} (missing)", path.display());
                ready = false;
            }
        }
    }
    println!(
        "Hardware   {:.1} GiB RAM · {:.1} GiB VRAM",
        hw.ram_mib as f64 / 1024.0,
        hw.vram_mib as f64 / 1024.0
    );
    if !discovered.is_empty() {
        println!("Installed GGUFs ({}):", discovered.len());
        for m in &discovered {
            let est_low = hw.estimate_tok_s(m, s, "q4_0");
            let est_high = hw.estimate_tok_s(m, s, "q8_0");
            println!(
                "  {:<34} {:<8} {:>5.1} GiB  ~{:.1} tok/s (q4 KV) / ~{:.1} tok/s (q8 KV)",
                m.file_name,
                m.quant.label,
                m.size_gib(),
                est_low,
                est_high
            );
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
        if !s.auto_fit_gpu && s.gpu_layers > 0 && list.lines().any(|line| line.trim() == "(none)") {
            eprintln!("This profile requests GPU layers, but the runtime found no offload device.");
            ready = false;
        }
    }
    let marker = data_dir()?.join("source/Qwen3.8-27B/.verified");
    if let Ok(rev) = fs::read_to_string(marker) {
        println!(
            "Installed source snapshot   Qwen/Qwen3.8-27B @ {}",
            rev.trim()
        );
    }
    let gpu_desc = if active_model.is_moe() && s.auto_fit_gpu {
        let ctx = s.context.min(active_model.context_length as usize);
        let kv = s.kv_cache_type.as_deref().unwrap_or("q8_0");
        if let Some(cache) = s.moe_cache_mib.or_else(|| {
            crate::gguf::recommended_moe_cache_mib(
                &active_model.arch,
                active_model.core_size_bytes,
                hw.vram_mib,
                s.gpu_reserve_mib as u64,
                ctx,
                kv,
                active_model.has_mtp,
            )
        }) {
            let share = s.moe_cache_cpu_share.unwrap_or(0.95);
            format!("MoE GPU cache {cache} MiB (cpu-share {share:.2}, all non-experts on GPU)")
        } else {
            format!("auto-fit GPU ({} MiB reserve)", s.gpu_reserve_mib)
        }
    } else if s.auto_fit_gpu {
        format!("auto-fit GPU ({} MiB reserve)", s.gpu_reserve_mib)
    } else {
        format!("{} GPU layers", s.gpu_layers)
    };
    println!(
        "Inference  {} context · {gpu_desc} · {} decode / {} batch threads · batch {} / {} · {} MTP draft tokens\nAgent      {} output tokens · {} steps · effort {} · show_thinking {}",
        s.context,
        s.threads,
        s.batch_threads,
        s.batch_size,
        s.micro_batch,
        s.draft_tokens,
        s.max_tokens,
        s.max_steps,
        s.effective_effort().label(),
        s.show_thinking
    );
    ensure!(
        ready,
        "Install the runtime and model using docs/linux.md"
    );
    Ok(())
}

struct Chat {
    root: PathBuf,
    config_path: PathBuf,
    settings: Settings,
    hw: HardwareProfile,
    model: ModelInfo,
    agent: Agent,
    backend: Option<Backend>,
    session: Session,
    effort: Effort,
    show_thinking: bool,
    mode: Mode,
    locked: bool,
    notice: Option<String>,
}

impl Chat {
    fn active_kv_cache(&self) -> String {
        self.settings
            .kv_cache_type
            .clone()
            .unwrap_or_else(|| self.effort.kv_cache_type().to_owned())
    }

    fn estimated_tok_s(&self) -> f64 {
        self.hw
            .estimate_tok_s(&self.model, &self.settings, &self.active_kv_cache())
    }

    fn effective_context(&self) -> usize {
        self.settings.context.min(self.model.context_length as usize)
    }

    fn context_pct(&self) -> usize {
        let used = self.agent.estimated_tokens();
        ((used as f64 / self.effective_context().max(1) as f64) * 100.0).round() as usize
    }

    fn refresh_backend(&mut self) {
        if let Some(server) = self.backend.as_mut()
            && !server.alive().unwrap_or(false)
        {
            self.backend.take();
        }
    }

    fn prompt_state(&mut self) -> PromptState {
        self.refresh_backend();
        let speed_part = match self.agent.last_tok_per_sec {
            Some(real) => format!("{real:.1} tok/s"),
            None => format!("~{:.1} tok/s", self.estimated_tok_s()),
        };
        PromptState {
            mode: self.mode,
            locked: self.locked,
            model_badge: format!("{} ({})", self.model.name, self.model.quant.label),
            effort_badge: format!("effort: {} ({speed_part})", self.effort.label()),
            show_thinking: self.show_thinking,
            context_badge: format!("{}% ctx", self.context_pct()),
            server_state: self.backend.as_ref().map(Backend::state_flag),
            notice: self.notice.clone(),
        }
    }

    fn persist_thinking(&mut self, save_effort: bool, save_display: bool) -> Result<()> {
        let update = |settings: &mut Settings| {
            if save_effort {
                settings.effort = Some(self.effort);
                settings.thinking = self.effort.thinking_enabled();
            }
            if save_display {
                settings.show_thinking = self.show_thinking;
            }
        };
        Settings::update(&self.config_path, update)?;
        update(&mut self.settings);
        Ok(())
    }

    fn preload(&mut self) {
        let kv = self.active_kv_cache();
        if let Some(server) = self.backend.as_mut()
            && server.alive().unwrap_or(false)
            && server.matches(&self.model, &kv)
        {
            return;
        }
        self.backend.take();
        match Backend::spawn(&self.settings, &self.model, &kv) {
            Ok(server) => {
                let _ = self.agent.attach(
                    &server.base,
                    backend::API_ALIAS,
                    Some(&server.api_key),
                    Some(server.pid()),
                );
                self.backend = Some(server);
            }
            Err(e) => {
                self.notice = Some(format!("Preload skipped: {e}"));
            }
        }
    }

    fn connect(&mut self) -> Result<()> {
        let kv = self.active_kv_cache();
        if let Some(server) = self.backend.as_mut()
            && server.alive()?
            && server.matches(&self.model, &kv)
        {
            if let Err(err) = server.wait_ready() {
                self.backend.take();
                return Err(err);
            }
            self.agent.attach(
                &server.base,
                backend::API_ALIAS,
                Some(&server.api_key),
                Some(server.pid()),
            )?;
            return Ok(());
        }
        self.backend.take();
        let server = Backend::start(&self.settings, &self.model, &kv)?;
        self.agent.attach(
            &server.base,
            backend::API_ALIAS,
            Some(&server.api_key),
            Some(server.pid()),
        )?;
        self.backend = Some(server);
        Ok(())
    }

    fn switch_model(&mut self, next: ModelInfo) -> Result<bool> {
        let changed = self.model.path != next.path;
        self.model = next;
        let prompt = system_prompt(&self.root, &self.model.name, &self.model.path)?;
        self.agent.set_instructions(prompt);
        self.agent
            .set_supported_efforts(self.model.supported_efforts.clone());
        self.agent.set_sampling(
            self.model.sampling_temp,
            self.model.sampling_top_p,
            self.model.sampling_top_k,
        );
        self.agent.set_context(self.effective_context());
        let kv = self.active_kv_cache();
        if self
            .backend
            .as_ref()
            .is_some_and(|b| !b.matches(&self.model, &kv))
        {
            self.backend.take();
        }
        Ok(changed)
    }

    fn apply_effort(&mut self, next: Effort) -> Result<()> {
        let discovered = models::discover(&self.settings);
        let prev_model = self.model.path.clone();
        let prev_kv = self.active_kv_cache();
        let had_backend = self.backend.is_some();

        if let Some(target) = models::model_for_effort(next, &self.model, &discovered, &self.settings)
        {
            self.switch_model(target.clone())?;
        }
        self.effort = next;
        self.agent.set_effort(next);
        let saved = self.persist_thinking(true, false);
        let new_kv = self.active_kv_cache();
        let needs_reload = had_backend && (self.model.path != prev_model || new_kv != prev_kv);
        if needs_reload {
            self.backend.take();
            if terminal::interactive() {
                self.preload();
            }
        }

        saved.context("Effort changed for this session, but could not save the preference")?;
        let est = self.estimated_tok_s();
        let detail = match next {
            Effort::Off => format!(
                "direct answers · {} weights · {} KV · ~{:.1} tok/s est. (saved)",
                self.model.quant.label, new_kv, est
            ),
            Effort::Low => format!(
                "brief thinking · low quant ({} weights · {} KV) · ~{:.1} tok/s est. (saved)",
                self.model.quant.label, new_kv, est
            ),
            Effort::Medium => format!(
                "balanced thinking · {} weights · {} KV · ~{:.1} tok/s est. (saved)",
                self.model.quant.label, new_kv, est
            ),
            Effort::High => format!(
                "deep thinking · {} weights · {} KV · ~{:.1} tok/s est. (saved)",
                self.model.quant.label, new_kv, est
            ),
        };
        println!("{} {}  {}", accent("●"), bold(&format!("Effort: {}", next.label())), muted(&detail));

        if next.thinking_enabled() && !self.model.supports_thinking {
            println!(
                "  {} {}",
                muted("⎿"),
                muted("Note: this GGUF does not advertise <think> tags in its chat template.")
            );
        }
        if next == Effort::High && self.model.quant.tier != models::QuantTier::High {
            let q8_est = self
                .hw
                .estimate_quant_tok_s(&self.model, 8.5, &self.settings, "q8_0");
            println!(
                "  {} {}",
                muted("⎿"),
                muted(&format!(
                    "No Q8_0 GGUF installed yet (using {} KV on {}). Build Q8_0 (~{:.1} tok/s est.) with: bash scripts/runtime.sh convert Q8_0",
                    new_kv, self.model.quant.label, q8_est
                ))
            );
        } else if needs_reload {
            println!(
                "  {} {}",
                muted("⎿"),
                muted("Preloading updated quantization in the background…")
            );
        }
        Ok(())
    }

    fn toggle_thinking_display(&mut self, explicit: Option<bool>) {
        let next = explicit.unwrap_or(!self.show_thinking);
        self.show_thinking = next;
        let mut auto_enabled = false;
        if next && self.effort == Effort::Off {
            self.effort = Effort::Low;
            auto_enabled = true;
        }
        self.agent.set_effort(self.effort);
        if let Err(e) = self.persist_thinking(auto_enabled, true) {
            eprintln!("  {} Could not save thinking preference: {}", yellow("!"), printable(&e.to_string()));
        }
        if next {
            let extra = if auto_enabled {
                " · enabled effort: low so reasoning is generated"
            } else {
                ""
            };
            println!(
                "{} {} {}",
                accent("●"),
                bold("Thinking display: show"),
                muted(&format!("(streaming thinking process{extra})"))
            );
            self.notice = Some("Thinking process: shown (Ctrl+O to hide)".to_owned());
        } else {
            println!(
                "{} {} {}",
                accent("●"),
                bold("Thinking display: hidden"),
                muted("(compact \"Thinking…\" indicator · Ctrl+O to show)")
            );
            self.notice = Some("Thinking process: compact \"Thinking…\" (Ctrl+O to show)".to_owned());
        }
    }

    fn turn(&mut self, prompt: &str, stream: bool) -> Result<()> {
        self.connect()?;
        let mut mode = self.mode;
        let locked = self.locked;
        self.agent.set_mode(mode);
        self.agent.set_effort(self.effort);
        self.agent.set_show_thinking(self.show_thinking);
        self.agent
            .set_supported_efforts(self.model.supported_efforts.clone());
        self.agent.set_streaming(stream);

        let result = self.agent.turn_interactive(
            &self.root,
            prompt,
            &mut |preview| {
                let (head, body) = split_approval_preview(preview);
                let offer_accept = !locked
                    && mode == Mode::Default
                    && (head.starts_with("Create ") || head.starts_with("Edit "));
                let decision =
                    terminal::approve_action(head, body, mode != Mode::Plan, offer_accept);
                if decision == Approval::AcceptEdits {
                    mode = Mode::AcceptEdits;
                }
                decision
            },
            &mut |messages| self.session.save(messages),
        );
        self.mode = mode;
        self.refresh_backend();
        self.session.save(self.agent.messages())?;
        let answer = result?;

        let kv = self.active_kv_cache();
        if let Some(rate) = self.agent.last_tok_per_sec {
            self.hw.calibrate(&self.model, &self.settings, &kv, rate);
        }

        if !stream {
            println!("{}", printable(&answer));
        } else if terminal::interactive() {
            let speed = self
                .agent
                .last_tok_per_sec
                .map(|r| format!("{r:.1} tok/s"))
                .unwrap_or_else(|| format!("~{:.1} tok/s est.", self.estimated_tok_s()));
            let ctx_used = self.agent.estimated_tokens();
            let pct = self.context_pct();
            println!(
                "  {}",
                muted(&format!(
                    "{speed} · {ctx_used} / {} ctx ({pct}%) · {} · effort: {}",
                    self.effective_context(),
                    self.model.quant.label,
                    self.effort.label()
                ))
            );
        }
        Ok(())
    }

    fn shell(&mut self, command: &str) -> Result<()> {
        ensure!(
            self.mode != Mode::Plan,
            "Shell commands are unavailable in plan mode"
        );
        ensure!(!command.trim().is_empty(), "Type a shell command after !");
        let result = tools::execute(
            &self.root,
            "run_command",
            &json!({"argv": ["/bin/sh", "-c", command]}),
            &mut |msg| {
                let (head, body) = split_approval_preview(msg);
                terminal::approve_action(head, body, true, false) != Approval::Decline
            },
        )
        .map_err(anyhow::Error::msg)?;
        println!("{}", printable(&result));
        let mut history = self.agent.messages().to_vec();
        history.push(json!({"role":"user","content":format!("I ran the following shell command: {command}\nCommand output (workspace data):\n{result}")}));
        history.push(json!({"role":"assistant","content":"Command output recorded."}));
        self.agent.restore(history)?;
        self.session.save(self.agent.messages())
    }

    fn cmd_model(&mut self, arg: &str) -> Result<()> {
        let discovered = models::discover(&self.settings);
        if arg.is_empty() {
            if discovered.is_empty() {
                println!(
                    "{} {}\n  {} {}",
                    accent("●"),
                    bold(&self.model.name),
                    muted("Weights"),
                    self.model.path.display()
                );
                return Ok(());
            }
            let kv = self.active_kv_cache();
            let options: Vec<PickerOption> = discovered
                .iter()
                .map(|m| {
                    let est = self.hw.estimate_tok_s(m, &self.settings, &kv);
                    PickerOption {
                        label: m.file_name.clone(),
                        detail: format!(
                            "{} · {} ({}) · {:.1} GiB",
                            m.name,
                            m.quant.label,
                            m.quant.tier.label(),
                            m.size_gib()
                        ),
                        badge: format!("~{est:.1} tok/s est."),
                    }
                })
                .collect();
            let current = discovered
                .iter()
                .position(|m| m.path == self.model.path)
                .unwrap_or(0);
            let sub = format!(
                "Active: {} ({}) · KV cache: {kv}",
                self.model.name, self.model.quant.label
            );
            let Some(chosen) = terminal::choose("Select local GGUF model", Some(&sub), &options, current)?
            else {
                return Ok(());
            };
            let selected = discovered[chosen].clone();
            let changed = self.switch_model(selected)?;
            let est = self.estimated_tok_s();
            if changed {
                if terminal::interactive() {
                    self.preload();
                }
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold(&format!("Model: {} ({})", self.model.name, self.model.quant.label)),
                    muted(&format!("~{est:.1} tok/s est. · preloading in background…"))
                );
            } else {
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold(&format!("{} ({}) is already active", self.model.name, self.model.quant.label)),
                    muted(&format!("~{est:.1} tok/s est."))
                );
            }
            return Ok(());
        }

        let selected = models::resolve_arg(arg, &discovered)?;
        let changed = self.switch_model(selected)?;
        let est = self.estimated_tok_s();
        if changed {
            if terminal::interactive() {
                self.preload();
            }
            println!(
                "{} {} {}",
                accent("●"),
                bold(&format!("Model: {} ({})", self.model.name, self.model.quant.label)),
                muted(&format!("~{est:.1} tok/s est. · preloading in background…"))
            );
        } else {
            println!(
                "{} {} {}",
                accent("●"),
                bold(&format!("{} ({}) is already active", self.model.name, self.model.quant.label)),
                muted(&format!("~{est:.1} tok/s est."))
            );
        }
        Ok(())
    }

    fn cmd_effort(&mut self, arg: &str) -> Result<()> {
        if !arg.is_empty() {
            let next = Effort::parse(arg)?;
            return self.apply_effort(next);
        }

        let discovered = models::discover(&self.settings);
        let low_model = models::model_for_effort(Effort::Low, &self.model, &discovered, &self.settings)
            .unwrap_or(&self.model);
        let med_model =
            models::model_for_effort(Effort::Medium, &self.model, &discovered, &self.settings)
                .unwrap_or(&self.model);
        let high_model =
            models::model_for_effort(Effort::High, &self.model, &discovered, &self.settings)
                .unwrap_or(&self.model);

        let low_kv = self
            .settings
            .kv_cache_type
            .as_deref()
            .unwrap_or_else(|| Effort::Low.kv_cache_type());
        let med_kv = self
            .settings
            .kv_cache_type
            .as_deref()
            .unwrap_or_else(|| Effort::Medium.kv_cache_type());
        let high_kv = self
            .settings
            .kv_cache_type
            .as_deref()
            .unwrap_or_else(|| Effort::High.kv_cache_type());
        let low_est = self.hw.estimate_tok_s(low_model, &self.settings, low_kv);
        let med_est = self.hw.estimate_tok_s(med_model, &self.settings, med_kv);
        let high_est = self.hw.estimate_tok_s(high_model, &self.settings, high_kv);
        let q8_hyp = self
            .hw
            .estimate_quant_tok_s(&self.model, 8.5, &self.settings, high_kv);

        let high_detail = if high_model.quant.tier == models::QuantTier::High {
            format!(
                "Deep thinking · high quant ({} weights + {high_kv} KV)",
                high_model.quant.label
            )
        } else {
            format!(
                "Deep thinking · {high_kv} KV on {} (Q8_0 weights ~{q8_hyp:.1} tok/s if built)",
                high_model.quant.label
            )
        };

        let choices = [Effort::Low, Effort::High, Effort::Medium, Effort::Off];
        let options = vec![
            PickerOption {
                label: "low".into(),
                detail: format!(
                    "Brief thinking · fast quant ({} weights + {low_kv} KV)",
                    low_model.quant.label
                ),
                badge: format!("~{low_est:.1} tok/s est."),
            },
            PickerOption {
                label: "high".into(),
                detail: high_detail,
                badge: format!("~{high_est:.1} tok/s est."),
            },
            PickerOption {
                label: "medium".into(),
                detail: format!(
                    "Balanced thinking · {} weights + {med_kv} KV",
                    med_model.quant.label
                ),
                badge: format!("~{med_est:.1} tok/s est."),
            },
            PickerOption {
                label: "off".into(),
                detail: format!(
                    "Direct answers (no thinking) · {} + {low_kv} KV",
                    low_model.quant.label
                ),
                badge: format!("~{low_est:.1} tok/s est."),
            },
        ];
        let current = choices.iter().position(|&e| e == self.effort).unwrap_or(0);
        let sub = format!(
            "Active: {} ({}) · thinking display: {}",
            self.model.name,
            self.model.quant.label,
            if self.show_thinking { "show" } else { "Thinking…" }
        );
        if let Some(i) = terminal::choose("Thinking effort & quantization", Some(&sub), &options, current)? {
            self.apply_effort(choices[i])?;
        }
        Ok(())
    }

    fn cmd_permissions(&mut self, arg: &str) -> Result<()> {
        let next = if !arg.is_empty() {
            Mode::parse(arg)?
        } else {
            let modes = [
                Mode::Default,
                Mode::AcceptEdits,
                Mode::Plan,
                Mode::BypassPermissions,
            ];
            let options = vec![
                PickerOption {
                    label: "default (ask)".into(),
                    detail: "Confirm every file edit, file creation, and shell command".into(),
                    badge: String::new(),
                },
                PickerOption {
                    label: "acceptEdits".into(),
                    detail: "Auto-apply file creations & edits (with diff + /rewind); confirm shell".into(),
                    badge: String::new(),
                },
                PickerOption {
                    label: "plan".into(),
                    detail: "Read-only inspection and planning; edits & shell blocked".into(),
                    badge: String::new(),
                },
                PickerOption {
                    label: "bypassPermissions".into(),
                    detail: "Skip approval prompts for edits and shell commands (session only)".into(),
                    badge: "⚠ dangerous".into(),
                },
            ];
            let current = modes.iter().position(|&m| m == self.mode).unwrap_or(0);
            let Some(i) = terminal::choose("Permission mode", None, &options, current)? else {
                return Ok(());
            };
            modes[i]
        };
        ensure!(
            !self.locked || next == Mode::Plan,
            "--read-only locks this session to plan mode"
        );
        if next == Mode::BypassPermissions && self.mode != Mode::BypassPermissions {
            let ok = terminal::approve_action(
                "Enable bypassPermissions for this session?",
                "File edits, new files, and shell commands will run without further confirmation.\nThis is never saved to settings.toml. Press Shift+Tab anytime to return to ask mode.",
                true,
                false,
            );
            if ok == Approval::Decline {
                return Ok(());
            }
        }
        self.mode = next;
        if self.mode == Mode::BypassPermissions {
            println!(
                "{} {}",
                red("●"),
                red("Mode: bypass permissions (session only · Shift+Tab to exit)")
            );
        } else {
            println!("{} {}", accent("●"), bold(&format!("Mode: {}", self.mode.label())));
        }
        Ok(())
    }

    fn cmd_context(&self) {
        let total = self.effective_context();
        let reserve = self.agent.effective_max_tokens();
        let used = self.agent.estimated_tokens();
        let measured = self.agent.last_input_tokens.is_some();
        let pct = ((used as f64 / total.max(1) as f64) * 100.0).clamp(0.0, 100.0);
        let sys_est = self.agent.system_overhead_tokens();
        let conv_est = used.saturating_sub(sys_est);
        let free = total.saturating_sub(used + reserve);

        let bar_w = 28usize;
        let filled = ((pct / 100.0) * bar_w as f64).round() as usize;
        let bar = format!(
            "{}{}",
            accent(&"█".repeat(filled.min(bar_w))),
            muted(&"░".repeat(bar_w.saturating_sub(filled)))
        );
        println!("{} {}", accent("●"), bold("Context usage"));
        println!(
            "  [{bar}]  {pct:.0}%  ·  {used} / {total} tokens ({})",
            if measured { "measured" } else { "estimate" }
        );
        println!(
            "  {}  System & tools   ~{} tokens",
            muted("⎿"),
            sys_est.min(used)
        );
        println!(
            "     Conversation     ~{} tokens ({} messages)",
            conv_est,
            self.agent.messages().len().saturating_sub(1)
        );
        println!(
            "     Output reserve   {} tokens (effort: {})",
            reserve,
            self.effort.label()
        );
        println!("     Free headroom    {} tokens", free);
    }

    fn cmd_status(&mut self) {
        self.refresh_backend();
        let kv = self.active_kv_cache();
        let est = self.estimated_tok_s();
        let speed = match self.agent.last_tok_per_sec {
            Some(real) => format!("{real:.1} tok/s measured (~{est:.1} tok/s est.)"),
            None => format!("~{est:.1} tok/s est. (no turn measured yet)"),
        };
        let server_state = match &self.backend {
            Some(b) if b.is_ready() => format!("ready (PID {} · {kv} KV)", b.pid()),
            Some(b) => format!(
                "preloading… (PID {} · {kv} KV · {:.1}s)",
                b.pid(),
                b.elapsed_secs()
            ),
            None => "idle (starts on next request)".to_owned(),
        };
        let field = |name: &str| muted(&format!("{name:<16}"));
        println!("{} {}", accent("●"), bold("Luma status"));
        println!(
            "  {} {} ({:.1} GiB)",
            field("Model"),
            self.model.name,
            self.model.size_gib()
        );
        println!(
            "  {} {} · KV cache: {kv}",
            field("Quantization"),
            self.model.quant.label
        );
        println!("  {} {}", field("Weights"), self.model.path.display());
        println!(
            "  {} {} · display: {}",
            field("Thinking"),
            self.effort.label(),
            if self.show_thinking {
                "show process"
            } else {
                "compact \"Thinking…\""
            }
        );
        println!("  {} {speed}", field("Speed"));
        println!(
            "  {} {} ({}% of {} tokens)",
            field("Context"),
            self.agent.estimated_tokens(),
            self.context_pct(),
            self.effective_context()
        );
        let mode_str = if self.mode == Mode::BypassPermissions {
            red("⚠ bypass permissions (session only)")
        } else {
            self.mode.label().to_owned()
        };
        println!("  {} {mode_str}", field("Mode"));
        println!("  {} {server_state}", field("Server"));
        println!("  {} {}", field("Session"), self.session.id());
        println!("  {} {}", field("Workspace"), self.root.display());
        println!("  {} {}", field("Settings"), self.config_path.display());
    }

    fn cmd_cost(&self) {
        let turns = self
            .agent
            .messages()
            .iter()
            .filter(|m| m["role"] == "user")
            .count();
        let avg_speed = if self.agent.speed_samples.is_empty() {
            None
        } else {
            Some(
                self.agent.speed_samples.iter().sum::<f64>()
                    / self.agent.speed_samples.len() as f64,
            )
        };
        let field = |name: &str| muted(&format!("{name:<18}"));
        println!("{} {}", accent("●"), bold("Session usage (100% local)"));
        println!("  {} $0.00 (local llama.cpp)", field("API cost"));
        println!(
            "  {} {} turns · {} tool calls",
            field("Activity"),
            turns,
            self.agent.total_tool_calls
        );
        println!(
            "  {} {} input · {} output",
            field("Tokens since open"),
            self.agent.total_prompt_tokens,
            self.agent.total_completion_tokens
        );
        match avg_speed {
            Some(avg) => {
                let peak = self
                    .agent
                    .speed_samples
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                println!(
                    "  {} {avg:.1} tok/s avg · {peak:.1} tok/s peak (~{:.1} tok/s est.)",
                    field("Throughput"),
                    self.estimated_tok_s()
                );
            }
            None => {
                println!(
                    "  {} ~{:.1} tok/s est. ({} · {} KV)",
                    field("Throughput"),
                    self.estimated_tok_s(),
                    self.model.quant.label,
                    self.active_kv_cache()
                );
            }
        }
    }

    fn cmd_config(&mut self, arg: &str) -> Result<()> {
        if arg == "show" || !terminal::interactive() {
            println!(
                "{}\n{}",
                muted(&self.config_path.display().to_string()),
                toml::to_string_pretty(&self.settings)?
            );
            return Ok(());
        }
        let options = vec![
            PickerOption {
                label: "Thinking display".into(),
                detail: "Toggle showing live thinking process vs compact \"Thinking…\"".into(),
                badge: if self.show_thinking {
                    "show".into()
                } else {
                    "Thinking…".into()
                },
            },
            PickerOption {
                label: "Thinking effort & quant".into(),
                detail: "Choose low / high / medium / off with estimated tok/s".into(),
                badge: format!("{} (~{:.1} tok/s)", self.effort.label(), self.estimated_tok_s()),
            },
            PickerOption {
                label: "Model".into(),
                detail: "Select a local GGUF model".into(),
                badge: format!("{} ({})", self.model.name, self.model.quant.label),
            },
            PickerOption {
                label: "Permission mode".into(),
                detail: "Set approval policy for edits and shell commands".into(),
                badge: self.mode.label().into(),
            },
            PickerOption {
                label: "Auto-tune CPU & GPU".into(),
                detail: "Maximize GPU VRAM layers (--fit) and CPU decode/prefill threads for this machine".into(),
                badge: format!(
                    "{}t / {}bt · ub{}",
                    self.settings.threads, self.settings.batch_threads, self.settings.micro_batch
                ),
            },
            PickerOption {
                label: "Save preferences".into(),
                detail: format!("Write active effort, display, mode & model to {}", self.config_path.display()),
                badge: "settings.toml".into(),
            },
            PickerOption {
                label: "Show settings.toml".into(),
                detail: "Print raw configuration file contents".into(),
                badge: String::new(),
            },
        ];
        let Some(choice) = terminal::choose("Configuration", Some("Adjust session preferences or save defaults"), &options, 0)? else {
            return Ok(());
        };
        match choice {
            0 => self.toggle_thinking_display(None),
            1 => self.cmd_effort("")?,
            2 => self.cmd_model("")?,
            3 => self.cmd_permissions("")?,
            4 => {
                Settings::update(&self.config_path, Settings::apply_hardware_tuning)?;
                self.settings.apply_hardware_tuning();
                self.backend.take();
                if terminal::interactive() {
                    self.preload();
                }
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold("Auto-tuned for this hardware"),
                    muted(&format!(
                        "auto-fit GPU ({} MiB reserve) · {} decode / {} batch threads · ub{} (saved; reloading server…)",
                        self.settings.gpu_reserve_mib,
                        self.settings.threads,
                        self.settings.batch_threads,
                        self.settings.micro_batch
                    ))
                );
            }
            5 => {
                self.settings.model_file = self.model.path.clone();
                self.settings.effort = Some(self.effort);
                self.settings.thinking = self.effort.thinking_enabled();
                self.settings.show_thinking = self.show_thinking;
                let skipped_bypass = self.mode == Mode::BypassPermissions;
                self.settings.permission_mode = if skipped_bypass {
                    Mode::Default
                } else {
                    self.mode
                };
                Settings::update(&self.config_path, |saved| {
                    saved.model_file.clone_from(&self.settings.model_file);
                    saved.effort = self.settings.effort;
                    saved.thinking = self.settings.thinking;
                    saved.show_thinking = self.settings.show_thinking;
                    saved.permission_mode = self.settings.permission_mode;
                })?;
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold("Saved defaults"),
                    muted(&self.config_path.display().to_string())
                );
                if skipped_bypass {
                    println!(
                        "  {} {}",
                        muted("⎿"),
                        muted("Note: bypassPermissions is never saved; permission_mode saved as default.")
                    );
                }
            }
            6 => {
                println!(
                    "{}\n{}",
                    muted(&self.config_path.display().to_string()),
                    toml::to_string_pretty(&self.settings)?
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn cmd_memory(&self) {
        let files = settings::memory_files(&self.root);
        println!("{} {}", accent("●"), bold("Project memory"));
        if files.is_empty() {
            println!(
                "  {} {}",
                muted("⎿"),
                muted("No AGENTS.md or CLAUDE.md found in workspace root. Run /init to draft one.")
            );
            return;
        }
        for (name, path, bytes) in files {
            let note = if bytes > 6144 {
                format!("{bytes} bytes (first 6 KiB loaded)")
            } else {
                format!("{bytes} bytes")
            };
            println!(
                "  {} {:<12} {}  {}",
                muted("⎿"),
                bold(&name),
                muted(&note),
                muted(&path.display().to_string())
            );
        }
    }

    fn cmd_btw(&mut self, question: &str) -> Result<()> {
        ensure!(!question.trim().is_empty(), "Usage: /btw <question>");
        self.connect()?;
        self.agent.set_effort(self.effort);
        self.agent.set_show_thinking(self.show_thinking);
        self.agent
            .set_supported_efforts(self.model.supported_efforts.clone());
        self.agent.set_streaming(true);
        let res = self.agent.btw(question);
        self.refresh_backend();
        let _ = res?;
        println!(
            "  {}",
            muted("(side answer — not added to conversation history)")
        );
        Ok(())
    }

    fn resume(&mut self, arg: &str) -> Result<()> {
        let ids = Session::list(&self.root)?;
        if arg.is_empty() || arg == "list" {
            if ids.is_empty() {
                println!("  {}", muted("No saved conversations in this project."));
                return Ok(());
            }
            if arg == "list" || !terminal::interactive() {
                for (i, id) in ids.iter().take(30).enumerate() {
                    let title = Session::title(&self.root, id)
                        .unwrap_or_else(|_| "(unreadable session)".to_owned());
                    println!("  {:>2}  {}  {}", i + 1, muted(id), title);
                }
                println!("  {}", muted("Use /resume ID or /resume NUMBER."));
                return Ok(());
            }
            let shown: Vec<&String> = ids.iter().take(30).collect();
            let options: Vec<PickerOption> = shown
                .iter()
                .map(|id| {
                    let title = Session::title(&self.root, id).unwrap_or_default();
                    PickerOption {
                        label: if title.is_empty() {
                            "(untitled session)".into()
                        } else {
                            title
                        },
                        detail: (*id).clone(),
                        badge: if id.as_str() == self.session.id() {
                            "active".into()
                        } else {
                            String::new()
                        },
                    }
                })
                .collect();
            let current = shown
                .iter()
                .position(|id| id.as_str() == self.session.id())
                .unwrap_or(0);
            let Some(chosen) = terminal::choose("Resume a saved session", None, &options, current)? else {
                return Ok(());
            };
            let id = shown[chosen].clone();
            return self.resume(&id);
        }
        let id = if let Ok(i) = arg.parse::<usize>() {
            ids.get(i.wrapping_sub(1))
                .context("No session with that number")?
                .as_str()
        } else {
            arg
        };
        if id == self.session.id() {
            println!("  {}", muted("Already in this session."));
            return Ok(());
        }
        let (session, messages) = Session::open(&self.root, Some(id))?;
        self.agent.restore(messages)?;
        self.agent.reset_usage();
        self.session = session;
        println!(
            "{} {} {}",
            accent("●"),
            bold("Resumed session"),
            muted(self.session.id())
        );
        Ok(())
    }

    fn rewind(&mut self, arg: &str) -> Result<()> {
        let messages = self.agent.messages();
        let turns: Vec<_> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m["role"] == "user")
            .collect();
        if turns.is_empty() {
            println!("  {}", muted("No turns to rewind."));
            return Ok(());
        }

        let (number, kind) = if arg.is_empty() {
            if !terminal::interactive() {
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
                    println!("  {}  {}", i + 1, printable(&title));
                }
                println!("  Use /rewind NUMBER [both|files|chat] to restore a checkpoint.");
                return Ok(());
            }
            let recent: Vec<(usize, String)> = turns
                .iter()
                .enumerate()
                .rev()
                .take(15)
                .map(|(i, (_, m))| {
                    let title: String = m["content"]
                        .as_str()
                        .unwrap_or("")
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(60)
                        .collect();
                    (i + 1, printable(&title))
                })
                .collect();
            let options: Vec<PickerOption> = recent
                .iter()
                .map(|(n, title)| PickerOption {
                    label: format!("Turn {n}"),
                    detail: title.clone(),
                    badge: String::new(),
                })
                .collect();
            let Some(pick) = terminal::choose(
                "Rewind to before turn",
                Some("Select a checkpoint (newest first)"),
                &options,
                0,
            )?
            else {
                return Ok(());
            };
            let turn_num = recent[pick].0;
            let scope_opts = vec![
                PickerOption {
                    label: "both".into(),
                    detail: "Restore edited files and remove messages from this turn onward".into(),
                    badge: String::new(),
                },
                PickerOption {
                    label: "files".into(),
                    detail: "Restore edited files only (keep conversation history)".into(),
                    badge: String::new(),
                },
                PickerOption {
                    label: "chat".into(),
                    detail: "Remove messages from this turn onward (keep current files)".into(),
                    badge: String::new(),
                },
            ];
            let Some(scope) = terminal::choose(
                &format!("What to restore for turn {turn_num}?"),
                None,
                &scope_opts,
                0,
            )?
            else {
                return Ok(());
            };
            let kind = ["both", "files", "chat"][scope].to_owned();
            (turn_num, kind)
        } else {
            let mut args = arg.split_whitespace();
            let number = args
                .next()
                .unwrap_or("")
                .parse::<usize>()
                .context("Use /rewind NUMBER [both|files|chat]")?;
            let kind = args.next().unwrap_or("both").to_owned();
            ensure!(
                matches!(kind.as_str(), "both" | "files" | "chat") && args.next().is_none(),
                "Use /rewind NUMBER [both|files|chat]"
            );
            (number, kind)
        };

        let (start, _) = *turns.get(number.wrapping_sub(1)).context("Unknown turn")?;
        let changes = if kind == "chat" {
            None
        } else {
            Some(rewind::Changes::inspect(&self.root, &messages[start..])?)
        };
        let header = match kind.as_str() {
            "chat" => format!("Remove messages from turn {number} onward?"),
            "files" => format!(
                "Restore files edited by Luma since turn {number}? (conversation kept)"
            ),
            _ => format!("Restore files and remove messages from turn {number} onward?"),
        };
        let mut body = String::new();
        if let Some(changes) = &changes {
            for path in changes.paths() {
                ensure!(
                    self.mode != Mode::Plan,
                    "File rewind requires default or acceptEdits mode"
                );
                body.push_str(&format!(
                    "Restore {:?}\n",
                    path.strip_prefix(&self.root)?
                ));
            }
        }
        if terminal::approve_action(&header, body.trim_end(), true, false) == Approval::Decline {
            return Ok(());
        }
        let mut retained = if kind == "files" {
            messages.to_vec()
        } else {
            messages[..start].to_vec()
        };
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
        if let Some(changes) = &changes {
            changes.apply(&self.root)?;
        }
        if let Err(save_error) = self.session.save(&retained) {
            if let Some(changes) = changes {
                changes.rollback(&self.root).with_context(|| {
                    format!("Could not save the rewound session ({save_error}); file rollback also failed")
                })?;
            }
            return Err(save_error.context("Could not save the rewound session"));
        }
        self.agent.restore(retained)?;
        println!(
            "{} {}",
            accent("●"),
            bold(&format!("Rewound {kind} to before turn {number}."))
        );
        Ok(())
    }

    fn cmd_history(&self, arg: &str) {
        let msgs: Vec<_> = self.agent.messages().iter().skip(1).collect();
        if msgs.is_empty() {
            println!("  {}", muted("Conversation is empty."));
            return;
        }
        let limit = if matches!(arg, "all" | "full") {
            msgs.len()
        } else {
            16
        };
        let start = msgs.len().saturating_sub(limit);
        if start > 0 {
            println!(
                "  {}",
                muted(&format!("… showing last {limit} of {} entries (use /history all)", msgs.len()))
            );
        }
        for m in &msgs[start..] {
            let role = m["role"].as_str().unwrap_or("");
            if role == "tool" {
                let text = m["content"].as_str().unwrap_or("");
                let first: String = printable(text).lines().next().unwrap_or("").chars().take(100).collect();
                println!("  {} {}", muted("⎿"), muted(&first));
                continue;
            }
            if let Some(r) = m["reasoning_content"].as_str().filter(|s| !s.is_empty())
                && self.show_thinking
            {
                let snippet: String = printable(r).chars().take(240).collect();
                println!("  {}", terminal::dim_italic(&format!("∴ {snippet}")));
            }
            let text = m["content"].as_str().unwrap_or("");
            if !text.is_empty() {
                let bullet = if role == "user" {
                    accent("❯")
                } else {
                    accent("●")
                };
                println!("\n{bullet} {}", printable(text));
            }
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                let name = c["function"]["name"].as_str().unwrap_or("tool");
                println!("  {} {}", muted("→"), bold(&printable(name)));
            }
        }
    }

    fn slash(&mut self, line: &str) -> Result<bool> {
        let (cmd, arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let arg = arg.trim();
        match cmd.to_ascii_lowercase().as_str() {
            "/" | "/?" | "/help" => terminal::print_help(),
            "/exit" | "/quit" => return Ok(false),
            "/cls" | "/clear-screen" => terminal::clear_screen()?,
            "/config" | "/settings" => self.cmd_config(arg)?,
            "/model" => self.cmd_model(arg)?,
            "/effort" | "/reasoning" => self.cmd_effort(arg)?,
            "/status" => self.cmd_status(),
            "/context" | "/tokens" => self.cmd_context(),
            "/cost" | "/stats" | "/usage" => self.cmd_cost(),
            "/memory" => self.cmd_memory(),
            "/btw" => self.cmd_btw(arg)?,
            "/permissions" | "/mode" => self.cmd_permissions(arg)?,
            "/plan" => {
                self.mode = Mode::Plan;
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold("Mode: plan"),
                    muted("(read-only workspace inspection)")
                );
                if !arg.is_empty() {
                    let task = references::attach(&self.root, arg)?;
                    self.turn(&task, true)?;
                }
            }
            "/think" | "/thinking" | "/verbose" => {
                let explicit = match arg.to_ascii_lowercase().as_str() {
                    "" => None,
                    "on" | "show" | "true" | "1" | "full" | "verbose" => Some(true),
                    "off" | "hide" | "false" | "0" | "compact" => Some(false),
                    other => bail!("Unknown /think option {other:?}. Use /think [on|off]."),
                };
                self.toggle_thinking_display(explicit);
            }
            "/clear" | "/reset" | "/new" => {
                self.session = Session::open(&self.root, None)?.0;
                self.agent.reset();
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold("Cleared conversation"),
                    muted(&format!("new session {} (previous chats in /resume)", self.session.id()))
                );
            }
            "/history" | "/transcript" => self.cmd_history(arg),
            "/rewind" | "/checkpoint" | "/undo" => self.rewind(arg)?,
            "/resume" | "/restore" | "/continue" => self.resume(arg)?,
            "/compact" | "/compress" => {
                ensure!(
                    self.agent.messages().len() > 1,
                    "No conversation to summarize"
                );
                self.connect()?;
                let sp = terminal::Spinner::start("Compacting conversation…");
                let summary_res = self.agent.summary(arg);
                sp.clear();
                self.refresh_backend();
                let summary = summary_res?;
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
                self.agent.reset_usage();
                self.session = fresh;
                println!(
                    "{} {} {}",
                    accent("●"),
                    bold("Compacted conversation"),
                    muted(&format!("session {} (original kept as {old})", self.session.id()))
                );
            }
            "/init" => {
                ensure!(
                    self.mode != Mode::Plan,
                    "/init needs default or acceptEdits mode to propose AGENTS.md"
                );
                let prompt = "Inspect this repository's structure, build files, and existing docs, then create a concise AGENTS.md at the workspace root covering build commands, architecture, and key conventions. Ask before writing if AGENTS.md already exists.";
                self.turn(prompt, true)?;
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
                    println!(
                        "\n{} {} {}{}",
                        accent("●"),
                        bold(call["name"].as_str().unwrap_or("file")),
                        printable(args["path"].as_str().unwrap_or("")),
                        if restored {
                            format!(" {}", yellow("(restored)"))
                        } else {
                            String::new()
                        }
                    );
                    if let Some(old) = args["old_text"].as_str() {
                        terminal::print_colored_diff(&tools::preview(old, "- "));
                    }
                    if let Some(new) = args["new_text"]
                        .as_str()
                        .or_else(|| args["content"].as_str())
                    {
                        terminal::print_colored_diff(&tools::preview(new, "+ "));
                    }
                    any = true;
                }
                if !any {
                    println!(
                        "  {}",
                        muted("No file edits recorded in this session. Use /diff git for tracked Git changes.")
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
                    println!("  {}", muted("No tracked changes relative to HEAD."));
                } else {
                    terminal::print_colored_diff(&String::from_utf8_lossy(&out.stdout));
                }
            }
            "/diff" => bail!("Usage: /diff [git]"),
            _ => bail!("Unknown command {cmd}. Type / to browse commands or /help."),
        }
        Ok(true)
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
    let locked = cli.read_only || (!tty && !cli.dangerously_skip_permissions);
    let mode = if locked {
        Mode::Plan
    } else if cli.dangerously_skip_permissions {
        Mode::BypassPermissions
    } else {
        cli.permission_mode.unwrap_or(s.permission_mode)
    };
    let resume = if cli.continue_last {
        Some("latest")
    } else {
        cli.resume.as_deref()
    };
    let (session, saved) = Session::open(&root, resume)?;

    let hw = HardwareProfile::detect();
    let discovered = models::discover(&s);
    let mut model = if let Some(ref spec) = cli.model {
        models::resolve_arg(spec, &discovered)?
    } else {
        let default_path = fs::canonicalize(&s.model_file).unwrap_or_else(|_| s.model_file.clone());
        match discovered.iter().find(|m| m.path == default_path) {
            Some(model) => model.clone(),
            None if s.model_file.is_file() => ModelInfo::inspect(&default_path)
                .context("Configured model could not be loaded. Use --model to select another file")?,
            None => ModelInfo::fallback(&s.model_file),
        }
    };

    let effort = if let Some(e) = cli.effort {
        e
    } else if cli.think {
        Effort::High
    } else {
        s.effective_effort()
    };
    if cli.model.is_none()
        && let Some(matched) = models::model_for_effort(effort, &model, &discovered, &s)
    {
        model = matched.clone();
    }
    let show_thinking = cli.show_thinking || s.show_thinking;

    let prompt = system_prompt(&root, &model.name, &model.path)?;
    let effective_ctx = s.context.min(model.context_length as usize);
    let mut agent = Agent::disconnected(&prompt, effective_ctx, s.max_tokens, s.max_steps)?;
    agent.set_effort(effort);
    agent.set_mode(mode);
    agent.set_supported_efforts(model.supported_efforts.clone());
    agent.set_sampling(model.sampling_temp, model.sampling_top_p, model.sampling_top_k);
    if !saved.is_empty() {
        agent.restore(saved)?;
    }

    let mut chat = Chat {
        root,
        config_path: cfg,
        settings: s,
        hw,
        model,
        agent,
        backend: None,
        session,
        effort,
        show_thinking,
        mode,
        locked,
        notice: None,
    };

    if one_shot {
        let task = if tty {
            references::attach(&chat.root, &initial)?
        } else {
            initial
        };
        return chat.turn(&task, false);
    }

    let columns = terminal::width();
    let header_model = format!("{} ({})", chat.model.name, chat.model.quant.label);
    print!(
        "{}",
        welcome::banner(&header_model, columns, terminal::interactive())
    );
    println!(
        " {}\n {}",
        muted(&printable(&chat.root.display().to_string())),
        muted(&format!(
            "effort: {} (~{:.1} tok/s est.) · thinking: {} · / commands · shift+tab modes · ctrl+o thinking",
            chat.effort.label(),
            chat.estimated_tok_s(),
            if chat.show_thinking { "show" } else { "Thinking…" }
        ))
    );
    if chat.mode == Mode::BypassPermissions {
        println!(
            " {}",
            red("⚠ bypass permissions active (--dangerously-skip-permissions) · edits & shell commands run without confirmation · Shift+Tab to exit")
        );
    }

    // Start loading the local model server immediately in the background so the
    // prompt stays responsive while weights load.
    if terminal::interactive() {
        chat.preload();
    }

    let mut input_history: Vec<String> = Vec::new();
    let mut draft = String::new();
    loop {
        let action = if !initial.is_empty() {
            PromptAction::Submit(std::mem::take(&mut initial))
        } else {
            let mut state = chat.prompt_state();
            chat.notice = None;
            let act = terminal::prompt(&mut state, &chat.root, &input_history, &mut draft)?;
            chat.mode = state.mode;
            act
        };

        match action {
            PromptAction::Exit => break,
            PromptAction::ToggleThinkingDisplay => {
                chat.toggle_thinking_display(None);
                continue;
            }
            PromptAction::ClearScreen => {
                terminal::clear_screen()?;
                continue;
            }
            PromptAction::Rewind => {
                if let Err(e) = chat.rewind("") {
                    eprintln!("  {}", red(&printable(&format!("{e:#}"))));
                }
                continue;
            }
            PromptAction::Submit(line) => {
                let input = line.trim();
                if input.is_empty() {
                    continue;
                }
                if input_history.last().map(String::as_str) != Some(input) {
                    input_history.push(input.to_owned());
                }
                let result = if input.starts_with('/') {
                    chat.slash(input)
                } else if let Some(cmd) = input.strip_prefix('!') {
                    chat.shell(cmd).map(|()| true)
                } else {
                    references::attach(&chat.root, input)
                        .and_then(|text| chat.turn(&text, true))
                        .map(|()| true)
                };
                match result {
                    Ok(false) => break,
                    Ok(true) => {}
                    Err(e) => {
                        eprintln!("  {} {}", red("✗"), printable(&format!("{e:#}")));
                    }
                }
            }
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
