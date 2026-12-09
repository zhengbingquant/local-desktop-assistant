use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::IpAddr;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, redirect};
use serde_json::{Value, json};

use crate::models::Effort;
use crate::terminal::{self, Approval, Spinner, accent, bold, dim_italic, muted, red};
use crate::tools;

pub struct Agent {
    client: Client,
    base: String,
    api_key: Option<String>,
    model: String,
    context: usize,
    max_tokens: usize,
    max_steps: usize,
    effort: Effort,
    show_thinking: bool,
    supported_efforts: Vec<String>,
    sampling_temp: Option<f64>,
    sampling_top_p: Option<f64>,
    sampling_top_k: Option<u64>,
    streaming: bool,
    count_endpoint: bool,
    history: Vec<Value>,
    tools: Value,
    instructions: String,
    accept_edits: bool,
    bypass_permissions: bool,
    server_pid: Option<u32>,
    known_history_len: usize,
    pub last_input_tokens: Option<usize>,
    pub last_output_tokens: Option<usize>,
    pub last_tok_per_sec: Option<f64>,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub total_tool_calls: usize,
    pub speed_samples: Vec<f64>,
}

impl Agent {
    pub fn disconnected(
        system: &str,
        context: usize,
        max_tokens: usize,
        max_steps: usize,
    ) -> Result<Self> {
        ensure!(max_steps > 0, "max_steps must be positive");
        ensure!(
            max_tokens > 0 && context > 1,
            "max_tokens must be positive and context must be at least two tokens"
        );

        let client = Client::builder()
            .no_proxy()
            .redirect(redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(1800))
            .build()?;

        Ok(Self {
            client,
            base: String::new(),
            api_key: None,
            model: String::new(),
            context,
            max_tokens,
            max_steps,
            effort: Effort::Off,
            show_thinking: false,
            supported_efforts: Vec::new(),
            sampling_temp: None,
            sampling_top_p: None,
            sampling_top_k: None,
            streaming: false,
            count_endpoint: true,
            history: vec![json!({"role": "system", "content": system})],
            tools: tools::definitions(),
            instructions: system.to_owned(),
            accept_edits: false,
            bypass_permissions: false,
            server_pid: None,
            known_history_len: 0,
            last_input_tokens: None,
            last_output_tokens: None,
            last_tok_per_sec: None,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_tool_calls: 0,
            speed_samples: Vec::new(),
        })
    }

    #[cfg(test)]
    pub fn new(
        base: &str,
        model: &str,
        system: &str,
        context: usize,
        max_tokens: usize,
        max_steps: usize,
    ) -> Result<Self> {
        let mut agent = Self::disconnected(system, context, max_tokens, max_steps)?;
        agent.attach(base, model, None, None)?;
        Ok(agent)
    }

    pub fn attach(
        &mut self,
        base: &str,
        model: &str,
        api_key: Option<&str>,
        pid: Option<u32>,
    ) -> Result<()> {
        let url = Url::parse(base).context("invalid local server URL")?;
        let host = url.host_str().unwrap_or("").trim_matches(['[', ']']);
        ensure!(
            matches!(url.scheme(), "http" | "https")
                && (host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()))
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none(),
            "choose an http(s) server URL on localhost or a loopback IP"
        );
        ensure!(!model.trim().is_empty(), "set a model name or use auto");
        let base = base.trim_end_matches('/');
        if self.base != base || self.server_pid != pid {
            self.count_endpoint = true;
        }
        self.base = base.to_string();
        self.api_key = api_key.map(str::to_owned);
        self.model = model.to_string();
        self.server_pid = pid;
        Ok(())
    }

    fn authed(&self, req: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        match &self.api_key {
            Some(key) if !key.is_empty() => req.bearer_auth(key),
            _ => req,
        }
    }

    pub fn set_instructions(&mut self, system: String) {
        self.instructions = system;
        self.history[0]["content"] = json!(self.instructions);
    }

    pub fn set_mode(&mut self, mode: crate::terminal::Mode) {
        let enabled = mode == crate::terminal::Mode::Plan;
        self.accept_edits = mode == crate::terminal::Mode::AcceptEdits;
        self.bypass_permissions = mode == crate::terminal::Mode::BypassPermissions;
        self.history[0]["content"] = if enabled {
            json!(format!(
                "{}\nPlan mode. Inspect the workspace and propose a plan. Only the three read tools are available.",
                self.instructions
            ))
        } else {
            json!(self.instructions)
        };
        self.tools = tools::definitions();
        if enabled {
            self.tools
                .as_array_mut()
                .expect("tool schema list")
                .retain(|tool| {
                    matches!(
                        tool["function"]["name"].as_str(),
                        Some("list_files" | "search_files" | "read_file")
                    )
                });
        }
    }

    pub fn set_effort(&mut self, effort: Effort) {
        self.effort = effort;
    }

    pub fn set_show_thinking(&mut self, show: bool) {
        self.show_thinking = show;
    }

    pub fn set_supported_efforts(&mut self, supported: Vec<String>) {
        self.supported_efforts = supported;
    }

    pub fn set_sampling(&mut self, temp: Option<f64>, top_p: Option<f64>, top_k: Option<u64>) {
        self.sampling_temp = temp;
        self.sampling_top_p = top_p;
        self.sampling_top_k = top_k;
    }

    pub fn set_context(&mut self, context: usize) {
        self.context = context.max(1);
        self.last_input_tokens = None;
        self.last_output_tokens = None;
        self.last_tok_per_sec = None;
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.streaming = enabled;
    }

    pub fn messages(&self) -> &[Value] {
        &self.history
    }

    pub fn effective_max_tokens(&self) -> usize {
        let cap = (self.context / 2).max(1);
        match self.effort {
            Effort::High => self.max_tokens.max(10240).min(cap),
            Effort::Medium => self.max_tokens.max(6144).min(cap),
            Effort::Low => self.max_tokens.max(3072).min(cap),
            Effort::Off => self.max_tokens.min(cap),
        }
    }

    fn reasoning_budget(&self, max_tokens: usize) -> Option<usize> {
        let target = match self.effort {
            Effort::Off => return None,
            Effort::Low => 1024,
            Effort::Medium => 3072,
            Effort::High => 7168,
        };
        let safe_cap = max_tokens.saturating_sub(1024).min((max_tokens * 3) / 4);
        (safe_cap >= 128).then_some(target.min(safe_cap))
    }

    pub fn system_overhead_tokens(&self) -> usize {
        (self.history[0].to_string().len() + self.tools.to_string().len()) / 3 + 192
    }

    pub fn estimated_tokens(&self) -> usize {
        if let Some(base) = self.last_input_tokens
            && self.known_history_len <= self.history.len()
        {
            let delta: usize = self.history[self.known_history_len..]
                .iter()
                .map(|m| m.to_string().len() / 3 + 8)
                .sum();
            return base + delta;
        }
        (self
            .history
            .iter()
            .map(|m| m.to_string().len())
            .sum::<usize>()
            + self.tools.to_string().len())
            / 3
            + 192
    }

    pub fn reset_usage(&mut self) {
        self.total_prompt_tokens = 0;
        self.total_completion_tokens = 0;
        self.total_tool_calls = 0;
        self.speed_samples.clear();
        self.last_tok_per_sec = None;
    }

    pub fn reset(&mut self) {
        self.reset_usage();
        self.history.truncate(1);
        self.known_history_len = 0;
        self.last_input_tokens = None;
        self.last_output_tokens = None;
    }

    pub fn restore(&mut self, messages: Vec<Value>) -> Result<()> {
        let mut history = vec![self.history[0].clone()];
        let mut pending = HashSet::new();
        for (i, message) in messages.into_iter().enumerate() {
            let role = message["role"]
                .as_str()
                .context("session message lacks a role")?;
            if i == 0 && role == "system" {
                continue;
            }
            let content = &message["content"];
            match role {
                "tool" => {
                    let id = message["tool_call_id"]
                        .as_str()
                        .context("tool result lacks an ID")?;
                    ensure!(
                        content.is_string() && pending.remove(id),
                        "unexpected tool result in session"
                    );
                }
                "user" | "assistant" => {
                    ensure!(pending.is_empty(), "session has an unanswered tool call");
                    ensure!(content.is_string(), "invalid message content in session");
                    if let Some(calls) = message.get("tool_calls") {
                        ensure!(role == "assistant", "invalid tool calls in session");
                        for call in calls.as_array().context("invalid session tool calls")? {
                            let id = call["id"]
                                .as_str()
                                .context("session tool call lacks an ID")?;
                            ensure!(
                                pending.insert(id.to_string()),
                                "duplicate tool call ID in session"
                            );
                            ensure!(
                                call["function"]["name"].is_string()
                                    && call["function"]["arguments"].is_string(),
                                "invalid function call in session"
                            );
                        }
                    }
                }
                _ => bail!("unexpected message role in session"),
            }
            history.push(message);
        }
        ensure!(
            pending.is_empty(),
            "session ends with an unanswered tool call"
        );
        self.known_history_len = 0;
        self.last_input_tokens = None;
        self.last_output_tokens = None;
        self.history = history;
        Ok(())
    }

    fn resolve_model(&mut self) -> Result<()> {
        if self.model == "auto" {
            let response = self
                .authed(self.client.get(format!("{}/models", self.base)))
                .send()
                .with_context(|| {
                    format!("could not reach the local model server at {}", self.base)
                })?;
            let body = read_json(response)?;
            self.model = body
                .pointer("/data/0/id")
                .and_then(Value::as_str)
                .context("the model server lists no loaded models")?
                .to_owned();
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn turn(
        &mut self,
        root: &Path,
        prompt: &str,
        approval: &mut dyn FnMut(&str) -> bool,
        checkpoint: &mut dyn FnMut(&[Value]) -> Result<()>,
    ) -> Result<String> {
        self.turn_interactive(
            root,
            prompt,
            &mut |preview| {
                if approval(preview) {
                    Approval::AllowOnce
                } else {
                    Approval::Decline
                }
            },
            checkpoint,
        )
    }

    pub fn turn_interactive(
        &mut self,
        root: &Path,
        prompt: &str,
        approval: &mut dyn FnMut(&str) -> Approval,
        checkpoint: &mut dyn FnMut(&[Value]) -> Result<()>,
    ) -> Result<String> {
        ensure!(!prompt.trim().is_empty(), "the prompt is empty");
        self.resolve_model()?;
        let start = self.history.len();
        self.history
            .push(json!({"role": "user", "content": prompt}));
        let result = self.run_steps(root, approval, checkpoint);
        if result.is_err() {
            if self.history.len() == start + 1 {
                self.history.truncate(start);
            } else if self.history.last().is_some_and(|m| m["role"] == "tool") {
                self.history.push(json!({"role": "assistant", "content":
                    "[The run stopped after the recorded tool results, before the final response.]"}));
            }
        }
        result
    }

    /// Ask a quick side question without adding it to the main conversation history (Claude Code `/btw`).
    pub fn btw(&mut self, question: &str) -> Result<String> {
        ensure!(!question.trim().is_empty(), "Usage: /btw <question>");
        self.resolve_model()?;
        let saved_tools = std::mem::replace(&mut self.tools, json!([]));
        let saved_tokens = (
            self.last_input_tokens,
            self.last_output_tokens,
            self.known_history_len,
        );
        self.history.push(json!({
            "role": "user",
            "content": format!("Quick side question (answer concisely without tools): {question}")
        }));
        let result = (|| {
            let guard = self
                .server_pid
                .map(crate::interrupt::Inference::watch)
                .transpose()?;
            let response = self.completion();
            ensure!(
                !guard.as_ref().is_some_and(|g| g.cancelled()),
                "Generation interrupted"
            );
            drop(guard);
            let body = response?;
            self.record_metrics(&body);
            let content = body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            Ok(content)
        })();
        self.history.pop();
        self.tools = saved_tools;
        self.last_input_tokens = saved_tokens.0;
        self.last_output_tokens = saved_tokens.1;
        self.known_history_len = saved_tokens.2;
        result
    }

    fn record_metrics(&mut self, body: &Value) {
        if let Some(rate) = body
            .pointer("/timings/predicted_per_second")
            .and_then(Value::as_f64)
            .filter(|r| *r > 0.0)
        {
            self.last_tok_per_sec = Some(rate);
            self.speed_samples.push(rate);
        }
        if let Some(p) = body
            .pointer("/usage/prompt_tokens")
            .or_else(|| body.pointer("/timings/prompt_n"))
            .and_then(Value::as_u64)
        {
            self.total_prompt_tokens += p as usize;
        }
        if let Some(c) = body
            .pointer("/usage/completion_tokens")
            .or_else(|| body.pointer("/timings/predicted_n"))
            .and_then(Value::as_u64)
        {
            self.last_output_tokens = Some(c as usize);
            self.total_completion_tokens += c as usize;
        }
    }

    fn run_steps(
        &mut self,
        root: &Path,
        approval: &mut dyn FnMut(&str) -> Approval,
        checkpoint: &mut dyn FnMut(&[Value]) -> Result<()>,
    ) -> Result<String> {
        for _step in 1..=self.max_steps {
            let guard = self
                .server_pid
                .map(crate::interrupt::Inference::watch)
                .transpose()?;
            let response = self.completion();
            ensure!(
                !guard.as_ref().is_some_and(|g| g.cancelled()),
                "Generation interrupted"
            );
            drop(guard);
            let body = response?;
            self.record_metrics(&body);

            let choice = body
                .pointer("/choices/0")
                .context("server returned no completion choice")?;
            let msg = &choice["message"];
            ensure!(
                msg["role"] == "assistant",
                "server returned an invalid assistant message"
            );
            let content = msg["content"].as_str().unwrap_or("");
            let mut assistant = json!({"role": "assistant", "content": content});
            if let Some(reasoning) = msg["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
                assistant["reasoning_content"] = json!(reasoning);
            }
            let calls = match msg.get("tool_calls") {
                Some(v) if !v.is_null() => v
                    .as_array()
                    .context("server returned invalid tool_calls")?
                    .as_slice(),
                _ => &[],
            };
            if choice["finish_reason"] == "length" {
                // Incomplete arguments must never reach a tool.
                if calls.is_empty() && !content.trim().is_empty() {
                    self.history.push(assistant);
                    if self.streaming {
                        bail!("response reached max_tokens before completion");
                    }
                    bail!(
                        "response reached max_tokens before completion. Partial answer:\n{}",
                        terminal_text(content)
                    );
                }
                bail!(
                    "response reached max_tokens before a complete answer or tool call; increase max_tokens"
                );
            }
            ensure!(
                matches!(
                    choice["finish_reason"].as_str(),
                    Some("stop" | "tool_calls")
                ),
                "server did not complete the generation normally"
            );
            if calls.is_empty() {
                ensure!(
                    !content.trim().is_empty(),
                    "server returned neither an answer nor a tool call"
                );
                ensure!(
                    !content.trim_start().starts_with("<tool_call>"),
                    "server returned raw tool markup; check the backend's Jinja template and tool parser"
                );
                self.history.push(assistant);
                if let (Some(inp), Some(out)) = (self.last_input_tokens, self.last_output_tokens) {
                    self.last_input_tokens = Some(inp + out);
                    self.known_history_len = self.history.len();
                }
                return Ok(content.to_owned());
            }
            let calls = normalize_calls(calls, self.history.len())?;
            assistant["tool_calls"] = Value::Array(calls.iter().map(|c| c.wire.clone()).collect());
            self.history.push(assistant);
            let mut interrupted = false;
            for call in calls {
                let name = call.wire["function"]["name"]
                    .as_str()
                    .expect("validated tool name");
                let result = if interrupted {
                    Err("Skipped because the user stopped this turn".to_owned())
                } else if !self
                    .tools
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|tool| tool["function"]["name"] == name)
                {
                    Err(format!(
                        "Tool {name} is unavailable in this permission mode"
                    ))
                } else {
                    self.total_tool_calls += 1;
                    let args_ref = call.arguments.as_ref().ok();
                    if self.streaming {
                        print_tool_header(name, args_ref);
                    }
                    let mut promoted_accept = false;
                    let res = call.arguments.and_then(|args| {
                        if self.bypass_permissions
                            || (self.accept_edits && matches!(name, "write_file" | "edit_file"))
                        {
                            tools::execute(root, name, &args, &mut |review| {
                                if self.streaming {
                                    terminal::print_colored_diff(review);
                                } else {
                                    eprintln!("{}", terminal::printable(review));
                                }
                                true
                            })
                        } else {
                            tools::execute(root, name, &args, &mut |review| match approval(review) {
                                Approval::AllowOnce => true,
                                Approval::AcceptEdits => {
                                    promoted_accept = true;
                                    true
                                }
                                Approval::Decline => false,
                            })
                        }
                    });
                    if promoted_accept {
                        self.accept_edits = true;
                    }
                    res
                };
                let content = match result {
                    Ok(text) => {
                        if self.streaming {
                            print_tool_result(name, &text, self.show_thinking);
                        }
                        text
                    }
                    Err(error) => {
                        interrupted |= name == "run_command" && error == tools::COMMAND_INTERRUPTED;
                        if self.streaming {
                            println!("  {} {}", muted("⎿"), red(&terminal_text(&error)));
                        }
                        format!("Tool error: {error}")
                    }
                };
                self.history.push(json!({
                    "role": "tool",
                    "tool_call_id": call.wire["id"],
                    "content": content
                }));
            }
            checkpoint(&self.history).context("could not save completed tool results")?;
            ensure!(!interrupted, "{}", tools::COMMAND_INTERRUPTED);
        }
        bail!(
            "reached the limit of {} model steps; the recorded tool results are available for a follow-up",
            self.max_steps
        )
    }

    pub fn summary(&mut self, focus: &str) -> Result<String> {
        self.resolve_model()?;
        let saved_tokens = (
            self.last_input_tokens,
            self.last_output_tokens,
            self.known_history_len,
        );
        let saved_effort = self.effort;
        if self.effort.thinking_enabled() {
            self.effort = Effort::Low;
        }
        self.history.push(json!({"role":"user","content":format!("Summarize this coding session for continuation. Include the user's goal, concrete file changes, checks and unfinished work. Additional focus: {focus}")}));
        let tools = std::mem::replace(&mut self.tools, json!([]));
        let streaming = std::mem::replace(&mut self.streaming, false);
        let response = (|| {
            let guard = self
                .server_pid
                .map(crate::interrupt::Inference::watch)
                .transpose()?;
            let reply = self.completion();
            ensure!(
                !guard.as_ref().is_some_and(|g| g.cancelled()),
                "Compaction interrupted"
            );
            let reply = reply?;
            ensure!(
                reply
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("stop"),
                "Summary incomplete"
            );
            Ok(reply
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .context("Empty summary")?
                .to_owned())
        })();
        self.tools = tools;
        self.streaming = streaming;
        self.effort = saved_effort;
        self.history.pop();
        self.last_input_tokens = saved_tokens.0;
        self.last_output_tokens = saved_tokens.1;
        self.known_history_len = saved_tokens.2;
        response
    }

    fn completion(&mut self) -> Result<Value> {
        let thinking = self.effort.thinking_enabled();
        let max_tokens = self.effective_max_tokens();
        let mut chat_template_kwargs = json!({ "enable_thinking": thinking });
        if let Some(level) = self.effort.template_value(&self.supported_efforts) {
            chat_template_kwargs["reasoning_effort"] = json!(level);
        }
        let temp = if thinking {
            self.sampling_temp.unwrap_or(1.0)
        } else {
            self.sampling_temp.map(|t| t.min(0.7)).unwrap_or(0.7)
        };
        let top_p = if thinking {
            self.sampling_top_p.unwrap_or(0.95)
        } else {
            self.sampling_top_p.map(|p| p.min(0.80)).unwrap_or(0.80)
        };
        let top_k = self.sampling_top_k.unwrap_or(20);

        // Keep the full transcript for resuming. Only the view sent to the model is compacted.
        let mut body = json!({
            "model": self.model,
            "messages": self.history,
            "tools": self.tools,
            "tool_choice": "auto",
            "max_tokens": max_tokens,
            "stream": self.streaming,
            "stream_options": {"include_usage": true},
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
            "cache_prompt": true,
            "chat_template_kwargs": chat_template_kwargs
        });
        if let Some(budget) = self.reasoning_budget(max_tokens) {
            body["reasoning_budget_tokens"] = json!(budget);
            body["reasoning_budget_message"] =
                json!("\nI should conclude thinking now and provide the final answer.\n");
        }
        if self.tools.as_array().is_some_and(Vec::is_empty) {
            body.as_object_mut().unwrap().remove("tools");
            body.as_object_mut().unwrap().remove("tool_choice");
        }
        let url = format!("{}/chat/completions", self.base);
        let mut compacted = false;
        loop {
            let input_tokens = self.input_tokens(&body, &url)?;
            self.last_input_tokens = Some(input_tokens);
            self.known_history_len = self.history.len();
            if input_tokens <= self.context - max_tokens {
                let spinner = if self.streaming {
                    Some(Spinner::start(if thinking {
                        "Thinking…"
                    } else {
                        "Working…"
                    }))
                } else {
                    None
                };
                let response = self
                    .authed(self.client.post(&url))
                    .json(&body)
                    .send()
                    .with_context(|| format!("local completion request failed at {url}"));
                let response = match response {
                    Ok(r) => r,
                    Err(e) => {
                        drop(spinner);
                        return Err(e);
                    }
                };
                if response.status().is_success() {
                    if self.streaming {
                        let mut terminal = io::stdout().lock();
                        return stream_completion(
                            response,
                            &mut terminal,
                            self.show_thinking,
                            spinner,
                        );
                    }
                    drop(spinner);
                    return read_json(response);
                }
                drop(spinner);
                let status = response.status();
                let detail = error_detail(response);
                let lower = detail.to_lowercase();
                if !(matches!(status.as_u16(), 400 | 413)
                    && (lower.contains("context") || lower.contains("too long")))
                {
                    bail!("model server returned HTTP {status}: {detail}");
                }
                if !compact_messages(body["messages"].as_array_mut().unwrap()) {
                    bail!(
                        "model server context exhausted: {detail}. Shorten the prompt or increase the server context and matching client setting"
                    );
                }
            } else if !compact_messages(body["messages"].as_array_mut().unwrap()) {
                bail!(
                    "the current input needs about {input_tokens} tokens; configured context is {} with {} reserved for output. Shorten the prompt or increase the context",
                    self.context,
                    max_tokens
                );
            }
            if !compacted {
                eprintln!(
                    "  {}",
                    muted("Compacting older history to fit the context window…")
                );
                compacted = true;
            }
        }
    }

    fn input_tokens(&mut self, body: &Value, url: &str) -> Result<usize> {
        if self.count_endpoint {
            let response = self
                .authed(self.client.post(format!("{url}/input_tokens")))
                .json(body)
                .send()
                .with_context(|| {
                    format!("could not reach the local model server at {}", self.base)
                })?;
            if matches!(
                response.status(),
                StatusCode::NOT_FOUND
                    | StatusCode::METHOD_NOT_ALLOWED
                    | StatusCode::NOT_IMPLEMENTED
            ) {
                self.count_endpoint = false;
            } else {
                return read_json(response)?["input_tokens"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .context("server returned an invalid input token count");
            }
        }
        // Older OpenAI-compatible backends may lack the llama.cpp token-count endpoint.
        Ok((body["messages"].to_string().len() + self.tools.to_string().len()) / 3 + 192)
    }
}

fn format_tool_call(name: &str, args: Option<&Value>) -> (&'static str, String) {
    let display = match name {
        "read_file" => "Read",
        "search_files" => "Search",
        "list_files" => "List",
        "write_file" => "Write",
        "edit_file" => "Edit",
        "run_command" => "Bash",
        _ => "Tool",
    };
    let summary = match (name, args) {
        ("read_file", Some(a)) => {
            let path = a["path"].as_str().unwrap_or("");
            match a["start_line"].as_u64() {
                Some(line) if line > 1 => format!("{path}:{line}"),
                _ => path.to_owned(),
            }
        }
        ("search_files", Some(a)) => {
            let q = a["query"].as_str().unwrap_or("");
            match a["path"].as_str() {
                Some(p) if !p.is_empty() && p != "." => format!("{q:?} in {p}"),
                _ => format!("{q:?}"),
            }
        }
        ("list_files", Some(a)) => a["path"].as_str().unwrap_or(".").to_owned(),
        ("write_file" | "edit_file", Some(a)) => a["path"].as_str().unwrap_or("").to_owned(),
        ("run_command", Some(a)) => a["argv"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default(),
        (_, Some(a)) => a
            .get("path")
            .or_else(|| a.get("query"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    };
    let clipped: String = terminal_text(&summary).chars().take(120).collect();
    (display, clipped)
}

fn print_tool_header(name: &str, args: Option<&Value>) {
    let (display, detail) = format_tool_call(name, args);
    if detail.is_empty() {
        println!("\n{} {}", accent("●"), bold(display));
    } else {
        println!("\n{} {}({})", accent("●"), bold(display), detail);
    }
}

fn print_tool_result(name: &str, text: &str, verbose: bool) {
    let clean = terminal_text(text);
    let lines: Vec<&str> = clean.lines().collect();
    match name {
        "read_file" => {
            println!("  {} {}", muted("⎿"), muted(&format!("Read {} lines", lines.len())));
        }
        "list_files" => {
            println!("  {} {}", muted("⎿"), muted(&format!("{} entries", lines.len())));
        }
        "search_files" => {
            let summary = if clean.trim() == "[no matches]" {
                "No matches".to_owned()
            } else {
                format!("{} matches", lines.len())
            };
            println!("  {} {}", muted("⎿"), muted(&summary));
        }
        "write_file" | "edit_file" => {
            if let Ok(v) = serde_json::from_str::<Value>(&clean)
                && let Some(bytes) = v["bytes"].as_u64()
            {
                println!("  {} {}", muted("⎿"), muted(&format!("Saved ({bytes} bytes)")));
            } else {
                println!("  {} {}", muted("⎿"), muted("Saved"));
            }
        }
        "run_command" => {
            let status = lines.first().copied().unwrap_or("done");
            let body = if lines.len() > 1 { &lines[1..] } else { &[] };
            println!(
                "  {} {}",
                muted("⎿"),
                muted(&format!("{status} · {} output lines", body.len()))
            );
            let preview_limit = if verbose { 12 } else { 4 };
            for line in body.iter().take(preview_limit) {
                let short: String = line.chars().take(120).collect();
                println!("     {}", muted(&short));
            }
            if body.len() > preview_limit {
                println!(
                    "     {}",
                    muted(&format!("… (+{} more lines)", body.len() - preview_limit))
                );
            }
        }
        _ => {
            let first: String = lines.first().copied().unwrap_or("").chars().take(120).collect();
            println!("  {} {}", muted("⎿"), muted(&first));
        }
    }
}

fn error_detail(response: Response) -> String {
    let mut raw = Vec::new();
    let _ = response.take(8192).read_to_end(&mut raw);
    let json = serde_json::from_slice::<Value>(&raw).ok();
    if let Some(message) = json
        .as_ref()
        .and_then(|j| j.pointer("/error/message"))
        .and_then(Value::as_str)
    {
        terminal_text(message)
    } else {
        terminal_text(String::from_utf8_lossy(&raw).trim())
    }
}

fn read_json(response: Response) -> Result<Value> {
    let status = response.status();
    if !status.is_success() {
        bail!(
            "model server returned HTTP {status}: {}",
            error_detail(response)
        );
    }
    serde_json::from_reader(response.take(32 * 1024 * 1024))
        .context("could not decode the model server response")
}

fn terminal_text(text: &str) -> String {
    text.chars()
        .filter(|&c| !c.is_control() || matches!(c, '\n' | '\t'))
        .collect()
}

#[derive(Default)]
struct StreamCall {
    id: String,
    name: String,
    arguments: String,
}

struct StreamMessage {
    content: String,
    reasoning: String,
    calls: BTreeMap<u64, StreamCall>,
    finish: Option<String>,
    timings: Value,
    usage: Value,
    show_thinking: bool,
    spinner: Option<Spinner>,
    thinking_started: Option<Instant>,
    thinking_header_shown: bool,
    thinking_closed: bool,
    answer_started: bool,
    needs_newline: bool,
    inline_tag_buf: String,
    in_inline_think: bool,
}

impl StreamMessage {
    fn new(show_thinking: bool, spinner: Option<Spinner>) -> Self {
        Self {
            content: String::new(),
            reasoning: String::new(),
            calls: BTreeMap::new(),
            finish: None,
            timings: Value::Null,
            usage: Value::Null,
            show_thinking,
            spinner,
            thinking_started: None,
            thinking_header_shown: false,
            thinking_closed: false,
            answer_started: false,
            needs_newline: false,
            inline_tag_buf: String::new(),
            in_inline_think: false,
        }
    }

    fn stop_spinner(&mut self) {
        if let Some(sp) = self.spinner.take() {
            sp.clear();
        }
    }

    fn emit_thinking(&mut self, raw: &str, output: &mut impl Write) -> Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        if self.thinking_started.is_none() {
            self.thinking_started = Some(Instant::now());
        }
        self.reasoning.push_str(raw);

        if self.show_thinking {
            self.stop_spinner();
            let visible = terminal_text(raw);
            let visible = if !self.thinking_header_shown {
                visible.trim_start_matches(['\n', '\r'])
            } else {
                visible.as_str()
            };
            if visible.is_empty() {
                return Ok(());
            }
            if !self.thinking_header_shown {
                writeln!(output, "\n  {}", muted("∴ Thinking"))?;
                write!(output, "  ")?;
                self.thinking_header_shown = true;
            }
            let indented = visible.replace('\n', "\n  ");
            write!(output, "{}", dim_italic(&indented))?;
            output.flush()?;
            self.needs_newline = !visible.ends_with('\n');
        } else {
            let approx_toks = (self.reasoning.len() / 4).max(1);
            let label = format!("Thinking… (~{approx_toks} tok)");
            if let Some(sp) = &self.spinner {
                sp.set_label(label);
            } else {
                self.spinner = Some(Spinner::start(label));
            }
        }
        Ok(())
    }

    fn close_thinking_if_needed(&mut self, output: &mut impl Write) -> Result<()> {
        if self.thinking_closed {
            return Ok(());
        }
        self.stop_spinner();
        if !self.reasoning.trim().is_empty() {
            if self.show_thinking {
                if self.thinking_header_shown {
                    if self.needs_newline {
                        writeln!(output)?;
                        self.needs_newline = false;
                    }
                    output.flush()?;
                }
            } else if terminal::interactive() {
                let secs = self
                    .thinking_started
                    .map_or(0.0, |t| t.elapsed().as_secs_f32());
                let approx_toks = (self.reasoning.len() / 4).max(1);
                writeln!(
                    output,
                    "  {}",
                    muted(&format!(
                        "∴ Thought for {secs:.1}s (~{approx_toks} tok · ctrl+o to show)"
                    ))
                )?;
                output.flush()?;
            }
        }
        self.thinking_closed = true;
        Ok(())
    }

    fn emit_answer(&mut self, raw: &str, output: &mut impl Write) -> Result<()> {
        let visible = terminal_text(raw);
        let visible = if !self.answer_started && terminal::interactive() {
            visible.trim_start_matches(['\n', '\r'])
        } else {
            visible.as_str()
        };
        if visible.is_empty() {
            return Ok(());
        }
        self.close_thinking_if_needed(output)?;
        if !self.answer_started {
            if terminal::interactive() {
                write!(output, "\n{} ", accent("●"))?;
            }
            self.answer_started = true;
        }
        output.write_all(visible.as_bytes())?;
        output.flush()?;
        self.needs_newline = !visible.ends_with('\n');
        Ok(())
    }

    fn feed_content(&mut self, chunk: &str, final_flush: bool, output: &mut impl Write) -> Result<()> {
        // Only treat inline <think> tags as reasoning when they open before any answer text or
        // structured reasoning_content has been emitted; later occurrences are literal answer text.
        let allow_inline_think =
            self.in_inline_think || (self.content.trim().is_empty() && self.reasoning.is_empty());
        if !allow_inline_think {
            if !self.inline_tag_buf.is_empty() {
                let pending = std::mem::take(&mut self.inline_tag_buf);
                self.content.push_str(&pending);
                self.emit_answer(&pending, output)?;
            }
            if !chunk.is_empty() {
                self.content.push_str(chunk);
                self.emit_answer(chunk, output)?;
            }
            return Ok(());
        }
        self.inline_tag_buf.push_str(chunk);
        loop {
            let marker = if self.in_inline_think {
                "</think>"
            } else {
                "<think>"
            };
            if let Some(pos) = self.inline_tag_buf.find(marker) {
                let before = self.inline_tag_buf[..pos].to_owned();
                self.inline_tag_buf.drain(..pos + marker.len());
                if self.in_inline_think {
                    self.emit_thinking(&before, output)?;
                    self.in_inline_think = false;
                    // Flush remaining buffered content directly now that inline thinking ended.
                    let rest = std::mem::take(&mut self.inline_tag_buf);
                    if !rest.is_empty() {
                        self.content.push_str(&rest);
                        self.emit_answer(&rest, output)?;
                    }
                    break;
                } else {
                    if !before.trim().is_empty() {
                        // Answer text already precedes <think>, so <think> is literal text.
                        self.content.push_str(&before);
                        self.content.push_str(marker);
                        self.emit_answer(&before, output)?;
                        self.emit_answer(marker, output)?;
                        let rest = std::mem::take(&mut self.inline_tag_buf);
                        if !rest.is_empty() {
                            self.content.push_str(&rest);
                            self.emit_answer(&rest, output)?;
                        }
                        break;
                    }
                    self.in_inline_think = true;
                }
                continue;
            }
            let held = if final_flush {
                0
            } else {
                (1..marker.len())
                    .rev()
                    .find(|&n| {
                        n <= self.inline_tag_buf.len()
                            && self.inline_tag_buf.ends_with(&marker[..n])
                    })
                    .unwrap_or(0)
            };
            let emit_len = self.inline_tag_buf.len() - held;
            if emit_len > 0 {
                let piece = self.inline_tag_buf[..emit_len].to_owned();
                self.inline_tag_buf.drain(..emit_len);
                if self.in_inline_think {
                    self.emit_thinking(&piece, output)?;
                } else {
                    self.content.push_str(&piece);
                    self.emit_answer(&piece, output)?;
                }
            }
            break;
        }
        Ok(())
    }

    fn update(&mut self, chunk: &Value, output: &mut impl Write) -> Result<()> {
        if let Some(error) = chunk.get("error") {
            self.stop_spinner();
            bail!(
                "model stream failed: {}",
                terminal_text(error["message"].as_str().unwrap_or("unknown error"))
            );
        }
        if chunk["timings"].is_object() {
            self.timings = chunk["timings"].clone();
        }
        if chunk["usage"].is_object() {
            self.usage = chunk["usage"].clone();
        }
        // A usage-only event can follow the completion.
        let Some(choice) = chunk.pointer("/choices/0") else {
            return Ok(());
        };
        ensure!(
            self.finish.is_none(),
            "received data after final completion chunk"
        );
        let delta = &choice["delta"];
        if let Some(text) = delta["reasoning_content"]
            .as_str()
            .or_else(|| delta["reasoning"].as_str())
        {
            self.emit_thinking(text, output)?;
        }
        if let Some(text) = delta["content"].as_str() {
            self.feed_content(text, false, output)?;
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            self.close_thinking_if_needed(output)?;
            for call in calls {
                let index = call["index"]
                    .as_u64()
                    .context("streamed tool call lacks an index")?;
                ensure!(index < 32, "server requested too many tools in one message");
                ensure!(
                    call["type"].is_null() || call["type"] == "function",
                    "unsupported streamed tool type"
                );
                let entry = self.calls.entry(index).or_default();
                entry.id.push_str(call["id"].as_str().unwrap_or(""));
                entry
                    .name
                    .push_str(call["function"]["name"].as_str().unwrap_or(""));
                entry
                    .arguments
                    .push_str(call["function"]["arguments"].as_str().unwrap_or(""));
            }
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finish = Some(reason.to_owned());
        }
        Ok(())
    }

    fn finish(mut self, output: &mut impl Write) -> Result<Value> {
        self.feed_content("", true, output)?;
        self.close_thinking_if_needed(output)?;
        if self.needs_newline {
            writeln!(output)?;
            output.flush()?;
        }
        let reason = self
            .finish
            .context("model stream ended without a finish reason")?;
        let mut calls = Vec::new();
        for (index, call) in self.calls {
            ensure!(
                calls.len() as u64 == index,
                "missing streamed tool call fragments"
            );
            calls.push(json!({
                "type": "function",
                "id": call.id,
                "function": {"name": call.name, "arguments": call.arguments}
            }));
        }
        Ok(json!({
            "choices": [{
                "finish_reason": reason,
                "message": {
                    "role": "assistant",
                    "content": self.content,
                    "reasoning_content": self.reasoning,
                    "tool_calls": calls
                }
            }],
            "timings": self.timings,
            "usage": self.usage
        }))
    }
}

fn stream_completion(
    reader: impl Read,
    output: &mut impl Write,
    show_thinking: bool,
    spinner: Option<Spinner>,
) -> Result<Value> {
    let mut state = StreamMessage::new(show_thinking, spinner);
    let result = read_events(reader, &mut state, output);
    state.stop_spinner();
    if let Err(err) = result {
        if state.needs_newline {
            let _ = writeln!(output);
            let _ = output.flush();
        }
        return Err(err);
    }
    state.finish(output)
}

fn read_events(
    reader: impl Read,
    state: &mut StreamMessage,
    output: &mut impl Write,
) -> Result<()> {
    let mut data = String::new();
    let reader = BufReader::new(reader.take(32 * 1024 * 1024));
    for line in reader.lines() {
        let line = line.context("model stream interrupted")?;
        if let Some(field) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(field.strip_prefix(' ').unwrap_or(field));
        } else if line.is_empty() && !data.is_empty() {
            if data.trim() == "[DONE]" {
                return Ok(());
            }
            let chunk =
                serde_json::from_str::<Value>(&data).context("invalid model stream event")?;
            state.update(&chunk, output)?;
            data.clear();
        }
    }
    bail!("model stream disconnected before its completion marker")
}

struct Call {
    wire: Value,
    arguments: std::result::Result<Value, String>,
}

fn normalize_calls(calls: &[Value], position: usize) -> Result<Vec<Call>> {
    ensure!(
        calls.len() <= 32,
        "server requested too many tools in one message"
    );
    let mut ids = HashSet::new();
    calls
        .iter()
        .enumerate()
        .map(|(i, call)| {
            ensure!(
                call["type"].is_null() || call["type"] == "function",
                "unsupported tool call type"
            );
            let id = call["id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("call_{position}_{i}"));
            ensure!(ids.insert(id.clone()), "duplicate tool call ID from server");
            let function = &call["function"];
            let name = function["name"]
                .as_str()
                .filter(|s| {
                    !s.is_empty()
                        && s.bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
                })
                .ok_or_else(|| anyhow!("invalid tool name from server"))?;
            let arguments = match &function["arguments"] {
                Value::Object(_) => Ok(function["arguments"].clone()),
                Value::String(s) => serde_json::from_str(s)
                    .map_err(|e| format!("invalid JSON arguments for {name}: {e}")),
                _ => Err(format!("arguments for {name} must be a JSON object")),
            }
            .and_then(|v: Value| {
                if v.is_object() {
                    Ok(v)
                } else {
                    Err("expected an argument object".into())
                }
            });
            // A malformed argument string can break Jinja rendering on the next request.
            // Preserve a valid call/result pair and let the model correct its tool call.
            let wire_args = arguments
                .as_ref()
                .map(Value::to_string)
                .unwrap_or_else(|_| "{}".into());
            Ok(Call {
                wire: json!({
                    "type": "function",
                    "id": id,
                    "function": {"name": name, "arguments": wire_args}
                }),
                arguments,
            })
        })
        .collect()
}

fn compact_messages(messages: &mut Vec<Value>) -> bool {
    if let Some(next_turn) = messages
        .iter()
        .enumerate()
        .skip(2)
        .find_map(|(i, m)| (m["role"] == "user").then_some(i))
    {
        messages.drain(1..next_turn);
        return true;
    }
    // Bound large tool results and write/edit arguments even within a single long-running turn.
    // Leave the user prompt, system prompt, tool IDs and pairing intact.
    let mut changed = false;
    for message in messages.iter_mut() {
        if message["role"] == "tool" {
            changed |= shorten(&mut message["content"]);
        }
        if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls {
                let arguments = &mut call["function"]["arguments"];
                if let Some(mut object) = arguments
                    .as_str()
                    .and_then(|s| serde_json::from_str::<serde_json::Map<String, Value>>(s).ok())
                {
                    let mut edited = false;
                    for value in object.values_mut() {
                        edited |= shorten(value);
                    }
                    if edited {
                        *arguments = json!(Value::Object(object).to_string());
                        changed = true;
                    }
                }
            }
        }
        if let Some(reasoning) = message.get_mut("reasoning_content") {
            changed |= shorten(reasoning);
        }
    }
    changed
}

fn shorten(value: &mut Value) -> bool {
    let Some(text) = value.as_str().filter(|s| s.len() > 512) else {
        return false;
    };
    let n = text.len() / 5;
    let mut head = n;
    let mut tail = text.len() - n;
    while !text.is_char_boundary(head) {
        head -= 1;
    }
    while !text.is_char_boundary(tail) {
        tail += 1;
    }
    *value = json!(format!(
        "{}\n[… excerpt shortened to fit context …]\n{}",
        &text[..head],
        &text[tail..]
    ));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn malformed_arguments_never_execute_and_leave_replayable_history() {
        let calls = normalize_calls(
            &[json!({"function":{"name":"edit_file","arguments":"{"}})],
            8,
        )
        .unwrap();
        assert!(calls[0].arguments.is_err());
        assert_eq!(calls[0].wire["id"], "call_8_0");
        assert_eq!(calls[0].wire["function"]["arguments"], "{}");
    }

    #[test]
    fn compaction_keeps_the_latest_user_and_tool_pair_intact() {
        let mut history = vec![
            json!({"role":"system","content":"instructions"}),
            json!({"role":"user","content":"first user"}),
            json!({"role":"assistant","content":"earlier answer"}),
            json!({"role":"user","content":"current user"}),
            json!({"role":"assistant","content":"","tool_calls":[{"id":"x","function":{
                "name":"write_file","arguments":json!({"path":"example.txt","content":"文".repeat(1500)}).to_string()}}]}),
            json!({"role":"tool","tool_call_id":"x","content":"文".repeat(1500)}),
        ];
        assert!(compact_messages(&mut history));
        assert_eq!(history.len(), 4);
        assert_eq!(history[1]["content"], "current user");
        assert!(compact_messages(&mut history));
        assert_eq!(
            history[2]["tool_calls"][0]["id"],
            history[3]["tool_call_id"]
        );
        let args: Value = serde_json::from_str(
            history[2]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["path"], "example.txt");
        assert!(args["content"].as_str().unwrap().contains("shortened"));
        assert!(
            history[3]["content"]
                .as_str()
                .unwrap()
                .contains("shortened")
        );
    }

    #[test]
    fn restore_uses_current_system_and_rejects_orphan_tool_results() {
        let mut agent =
            Agent::new("http://localhost:8080/v1", "mock", "current", 2048, 256, 2).unwrap();
        agent
            .restore(vec![
                json!({"role":"system","content":"previous"}),
                json!({"role":"user","content":"hi"}),
            ])
            .unwrap();
        let snapshot = agent.messages().to_vec();
        assert_eq!(snapshot[0]["content"], "current");
        assert!(
            agent
                .restore(vec![
                    json!({"role":"tool","content":"oops","tool_call_id":"y"})
                ])
                .is_err()
        );
        assert_eq!(agent.messages(), snapshot);
    }

    #[test]
    fn streaming_assembles_indexed_calls_and_only_displays_visible_text() {
        let events = [
            json!({"choices":[{"delta":{"reasoning_content":"private"},"finish_reason":null}]}),
            json!({"choices":[{"delta":{"content":"hello\u{1b}\n"},"finish_reason":null}]}),
            json!({"choices":[{"delta":{"tool_calls":[
                {"index":1,"id":"c2","type":"function","function":{"name":"list_files","arguments":"{}"}},
                {"index":0,"id":"c","type":"function","function":{"name":"read_","arguments":"{"}}
            ]},"finish_reason":null}]}),
            json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"id":"1","function":{"name":"file","arguments":"\"path\":\"a\"}"}}
            ]},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"completion_tokens":10}}),
        ];
        let mut source = String::new();
        for event in events {
            source.push_str(&format!("data: {event}\r\n\r\n"));
        }
        source.push_str("data: [DONE]\n\n");
        let mut output = Vec::new();
        let body = stream_completion(source.as_bytes(), &mut output, false, None).unwrap();
        assert_eq!(output, b"hello\n");
        let message = &body["choices"][0]["message"];
        assert_eq!(message["reasoning_content"], "private");
        let calls = normalize_calls(message["tool_calls"].as_array().unwrap(), 2).unwrap();
        assert_eq!(calls[0].wire["id"], "c1");
        assert_eq!(calls[0].wire["function"]["name"], "read_file");
        assert_eq!(calls[0].arguments.as_ref().unwrap()["path"], "a");
        assert_eq!(calls[1].wire["id"], "c2");
    }

    #[test]
    fn truncated_stream_never_yields_an_executable_call() {
        let event = json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{
            "name":"edit_file","arguments":"{}"}}]},"finish_reason":"tool_calls"}]});
        let incomplete = format!("data: {event}\n\n");
        assert!(stream_completion(incomplete.as_bytes(), &mut Vec::new(), false, None).is_err());
        let unfinished =
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\ndata: [DONE]\n\n";
        let mut output = Vec::new();
        assert!(stream_completion(unfinished.as_bytes(), &mut output, false, None).is_err());
        assert_eq!(output, b"partial\n");
    }

    #[test]
    fn completion_round_trips_a_real_workspace_read() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            for step in 0..5 {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&socket);
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                let route = header.split_whitespace().nth(1).unwrap().to_owned();
                let mut size = 0;
                loop {
                    header.clear();
                    reader.read_line(&mut header).unwrap();
                    if header.trim().is_empty() {
                        break;
                    }
                    if let Some(n) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                        size = n.trim().parse::<usize>().unwrap();
                    }
                }
                let mut bytes = vec![0; size];
                reader.read_exact(&mut bytes).unwrap();
                let input: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                let reply = match step {
                    0 => { assert_eq!(route, "/v1/models"); json!({"data":[{"id":"qwen-local"}]}) }
                    1 | 3 => { assert_eq!(route, "/v1/chat/completions/input_tokens"); json!({"input_tokens":160}) }
                    2 => {
                        assert_eq!(route, "/v1/chat/completions");
                        assert_eq!(input["model"], "qwen-local");
                        assert_eq!(input["chat_template_kwargs"]["enable_thinking"], false);
                        assert!(input["tools"].as_array().unwrap().len() > 1);
                        json!({"choices":[{"finish_reason":"tool_calls","message":{
                            "role":"assistant","content":null,"tool_calls":[{
                                "type":"function","id":"abc","function":{"name":"read_file","arguments":"{\"path\":\"Cargo.toml\"}"}
                            }]}}]})
                    }
                    4 => {
                        let messages = input["messages"].as_array().unwrap();
                        assert_eq!(messages[2]["tool_calls"][0]["id"], "abc");
                        assert_eq!(messages[3]["tool_call_id"], "abc");
                        assert!(messages[3]["content"].as_str().unwrap().contains("[package]"));
                        json!({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Read the manifest."}}]})
                    }
                    _ => unreachable!(),
                }.to_string();
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",reply.len()).unwrap();
            }
        });
        let mut agent = Agent::new(&base, "auto", "inspect workspace", 8192, 1024, 3).unwrap();
        let mut checkpoints = vec![];
        let response = agent
            .turn(
                Path::new(env!("CARGO_MANIFEST_DIR")),
                "Read the manifest.",
                &mut |_| false,
                &mut |messages| {
                    checkpoints.push(messages.to_owned());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(response, "Read the manifest.");
        assert_eq!(checkpoints.len(), 1);
        assert_eq!(checkpoints[0].last().unwrap()["role"], "tool");
        let history = agent.messages().to_owned();
        agent.reset();
        agent.restore(checkpoints.pop().unwrap()).unwrap();
        agent.restore(history.clone()).unwrap();
        assert_eq!(agent.messages(), history);
        server.join().unwrap();
    }
}
