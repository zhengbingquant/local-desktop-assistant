use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::IpAddr;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, redirect};
use serde_json::{Value, json};

use crate::tools;

pub struct Agent {
    client: Client,
    base: String,
    model: String,
    context: usize,
    max_tokens: usize,
    max_steps: usize,
    thinking: bool,
    streaming: bool,
    count_endpoint: bool,
    history: Vec<Value>,
    tools: Value,
    instructions: String,
    accept_edits: bool,
    server_pid: Option<u32>,
    pub last_input_tokens: Option<usize>,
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
            max_tokens > 0 && max_tokens < context,
            "max_tokens must be positive and smaller than the server context"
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
            model: String::new(),
            context,
            max_tokens,
            max_steps,
            thinking: false,
            streaming: false,
            count_endpoint: true,
            history: vec![json!({"role": "system", "content": system})],
            tools: tools::definitions(),
            instructions: system.to_owned(),
            accept_edits: false,
            server_pid: None,
            last_input_tokens: None,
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
        agent.attach(base, model, None)?;
        Ok(agent)
    }

    pub fn attach(&mut self, base: &str, model: &str, pid: Option<u32>) -> Result<()> {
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
        self.base = base.trim_end_matches('/').to_string();
        self.model = model.to_string();
        self.server_pid = pid;
        self.count_endpoint = true;
        Ok(())
    }

    pub fn set_mode(&mut self, mode: crate::terminal::Mode) {
        let enabled = mode == crate::terminal::Mode::Plan;
        self.accept_edits = mode == crate::terminal::Mode::AcceptEdits;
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
    pub fn set_thinking(&mut self, enabled: bool) {
        self.thinking = enabled;
    }

    pub fn set_streaming(&mut self, enabled: bool) {
        self.streaming = enabled;
    }

    pub fn messages(&self) -> &[Value] {
        &self.history
    }

    pub fn reset(&mut self) {
        self.history.truncate(1);
        self.last_input_tokens = None;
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
        self.last_input_tokens = None;
        self.history = history;
        Ok(())
    }

    fn resolve_model(&mut self) -> Result<()> {
        if self.model == "auto" {
            let response = self
                .client
                .get(format!("{}/models", self.base))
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

    pub fn turn(
        &mut self,
        root: &Path,
        prompt: &str,
        approval: &mut dyn FnMut(&str) -> bool,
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

    fn run_steps(
        &mut self,
        root: &Path,
        approval: &mut dyn FnMut(&str) -> bool,
        checkpoint: &mut dyn FnMut(&[Value]) -> Result<()>,
    ) -> Result<String> {
        for step in 1..=self.max_steps {
            eprintln!("  Luma · step {step}/{}", self.max_steps);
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
            if let Some(rate) = body
                .pointer("/timings/predicted_per_second")
                .and_then(Value::as_f64)
            {
                eprintln!("  {:.1} tokens/s", rate);
            }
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
                    let args = call.arguments.as_ref().ok();
                    let field = if name == "search_files" {
                        "query"
                    } else {
                        "path"
                    };
                    if let Some(value) = args.and_then(|a| a[field].as_str()) {
                        let preview: String = value.chars().take(160).collect();
                        eprintln!("  tool · {name} {preview:?}");
                    } else {
                        eprintln!("  tool · {name}");
                    }
                    call.arguments.and_then(|args| {
                        if self.accept_edits && name == "write_file" {
                            tools::execute(root, name, &args, &mut |review| {
                                eprintln!("{}", terminal_text(review));
                                true
                            })
                        } else {
                            tools::execute(root, name, &args, approval)
                        }
                    })
                };
                let content = match result {
                    Ok(text) => text,
                    Err(error) => {
                        interrupted |= name == "run_command" && error == tools::COMMAND_INTERRUPTED;
                        eprintln!("  tool returned an error");
                        format!("Tool error: {error}")
                    }
                };
                self.history
                    .push(json!({"role": "tool", "tool_call_id": call.wire["id"],
                    "content": content}));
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
        self.history.pop();
        response
    }
    fn completion(&mut self) -> Result<Value> {
        // Keep the full transcript for resuming. Only the view sent to the model is compacted.
        let mut body = json!({
            "model": self.model, "messages": self.history, "tools": self.tools,
            "tool_choice": "auto", "max_tokens": self.max_tokens, "stream": self.streaming,
            "temperature": if self.thinking {1.0} else {0.7},
            "top_p": if self.thinking {0.95} else {0.80}, "top_k": 20, "min_p": 0.0,
            "presence_penalty": if self.thinking {0.0} else {1.5}, "repeat_penalty": 1.0,
            "cache_prompt": true, "chat_template_kwargs": {
                "enable_thinking": self.thinking, "reasoning_effort": "medium"
            }
        });
        if self.tools.as_array().is_some_and(Vec::is_empty) {
            body.as_object_mut().unwrap().remove("tools");
            body.as_object_mut().unwrap().remove("tool_choice");
        }
        let url = format!("{}/chat/completions", self.base);
        let mut compacted = false;
        loop {
            let input_tokens = self.input_tokens(&body, &url)?;
            self.last_input_tokens = Some(input_tokens);
            if input_tokens <= self.context - self.max_tokens {
                let response = self
                    .client
                    .post(&url)
                    .json(&body)
                    .send()
                    .with_context(|| format!("local completion request failed at {url}"))?;
                if response.status().is_success() {
                    if self.streaming {
                        let mut terminal = io::stdout().lock();
                        return stream_completion(response, &mut terminal);
                    }
                    return read_json(response);
                }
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
                    self.max_tokens
                );
            }
            if !compacted {
                eprintln!("  compacting history to fit the context window");
                compacted = true;
            }
        }
    }

    fn input_tokens(&mut self, body: &Value, url: &str) -> Result<usize> {
        if self.count_endpoint {
            let response = self
                .client
                .post(format!("{url}/input_tokens"))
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

#[derive(Default)]
struct StreamMessage {
    content: String,
    reasoning: String,
    calls: BTreeMap<u64, StreamCall>,
    finish: Option<String>,
    timings: Value,
    needs_newline: bool,
}

impl StreamMessage {
    fn update(&mut self, chunk: &Value, output: &mut impl Write) -> Result<()> {
        if let Some(error) = chunk.get("error") {
            bail!(
                "model stream failed: {}",
                terminal_text(error["message"].as_str().unwrap_or("unknown error"))
            );
        }
        if chunk["timings"].is_object() {
            self.timings = chunk["timings"].clone();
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
        if let Some(text) = delta["content"].as_str() {
            self.content.push_str(text);
            let visible = terminal_text(text);
            if !visible.is_empty() {
                output.write_all(visible.as_bytes())?;
                output.flush()?;
                self.needs_newline = !visible.ends_with('\n');
            }
        }
        if let Some(text) = delta["reasoning_content"].as_str() {
            self.reasoning.push_str(text);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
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

    fn finish(self) -> Result<Value> {
        let reason = self
            .finish
            .context("model stream ended without a finish reason")?;
        let mut calls = Vec::new();
        for (index, call) in self.calls {
            ensure!(
                calls.len() as u64 == index,
                "missing streamed tool call fragments"
            );
            calls.push(json!({"type":"function","id":call.id,
                "function":{"name":call.name,"arguments":call.arguments}}));
        }
        Ok(
            json!({"choices":[{"finish_reason":reason, "message":{"role":"assistant",
            "content":self.content, "reasoning_content":self.reasoning, "tool_calls":calls}}],
            "timings":self.timings}),
        )
    }
}

fn stream_completion(reader: impl Read, output: &mut impl Write) -> Result<Value> {
    let mut state = StreamMessage::default();
    let result = read_events(reader, &mut state, output);
    if state.needs_newline {
        writeln!(output)?;
        output.flush()?;
    }
    result?;
    state.finish()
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
                wire: json!({"type": "function", "id": id, "function": {
            "name": name, "arguments": wire_args}}),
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
        let body = stream_completion(source.as_bytes(), &mut output).unwrap();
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
        assert!(stream_completion(incomplete.as_bytes(), &mut Vec::new()).is_err());
        let unfinished =
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\ndata: [DONE]\n\n";
        let mut output = Vec::new();
        assert!(stream_completion(unfinished.as_bytes(), &mut output).is_err());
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
