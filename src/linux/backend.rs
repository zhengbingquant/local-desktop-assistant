use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    net::TcpListener,
    os::unix::{fs::OpenOptionsExt, process::CommandExt},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::models::ModelInfo;
use crate::settings::{Settings, data_dir, lock, private_dir};
use crate::terminal::{Spinner, muted};

pub const API_ALIAS: &str = "luma-local";
pub const STATE_LOADING: u8 = 0;
pub const STATE_READY: u8 = 1;
pub const STATE_FAILED: u8 = 2;

fn pid_dead(pid: u32) -> bool {
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return true;
    };
    stat.rsplit_once(") ")
        .and_then(|(_, rest)| rest.bytes().next())
        .is_some_and(|state| matches!(state, b'Z' | b'X' | b'x'))
}

fn generate_api_key() -> String {
    let mut bytes = [0u8; 24];
    if File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok()
    {
        return bytes.iter().map(|b| format!("{b:02x}")).collect();
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let digest = Sha256::digest(format!("{}-{nanos}", std::process::id()).as_bytes());
    format!("{digest:x}")
}

pub struct Backend {
    pub base: String,
    pub api_key: String,
    origin: String,
    model_path: PathBuf,
    model_name: String,
    quant_label: String,
    kv_cache: String,
    child: Child,
    _guard: File,
    log_path: PathBuf,
    started: Instant,
    state: Arc<AtomicU8>,
    stop_probe: Arc<AtomicBool>,
    probe: Option<JoinHandle<()>>,
}

impl Backend {
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn alive(&mut self) -> Result<bool> {
        let running = self.child.try_wait()?.is_none();
        if !running {
            self.state.store(STATE_FAILED, Ordering::Release);
        }
        Ok(running)
    }

    pub fn is_ready(&self) -> bool {
        self.state.load(Ordering::Acquire) == STATE_READY
    }

    pub fn state_flag(&self) -> Arc<AtomicU8> {
        self.state.clone()
    }

    pub fn elapsed_secs(&self) -> f32 {
        self.started.elapsed().as_secs_f32()
    }

    pub fn matches(&self, model: &ModelInfo, kv_cache: &str) -> bool {
        self.model_path == model.path && self.kv_cache == kv_cache
    }

    /// Spawn llama-server immediately and probe `/health` in the background without blocking the UI.
    pub fn spawn(s: &Settings, model: &ModelInfo, kv_cache: &str) -> Result<Self> {
        ensure!(
            s.server_binary.is_file(),
            "Inference runtime missing at {}",
            s.server_binary.display()
        );
        ensure!(
            model.path.is_file(),
            "Model missing at {}",
            model.path.display()
        );
        let dir = data_dir()?.join("run");
        private_dir(&dir)?;
        let guard = lock(&dir.join("inference.lock")).context(
            "One model already uses this profile. Close the other luma instance to free its memory",
        )?;
        let socket = TcpListener::bind(("127.0.0.1", 0))?;
        let port = socket.local_addr()?.port();
        let origin = format!("http://127.0.0.1:{port}");
        let api_key = generate_api_key();
        let log_path = dir.join("server.log");
        let log = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&log_path)?;

        let default_canon =
            fs::canonicalize(&s.model_file).unwrap_or_else(|_| s.model_file.clone());
        let using_default_model = model.path == default_canon;
        let ctx = s.context.min(model.context_length as usize);

        let mut cmd = Command::new(&s.server_binary);
        cmd.arg("--model")
            .arg(&model.path)
            .args([
                "--alias",
                API_ALIAS,
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--api-key",
                &api_key,
                "--parallel",
                "1",
                "--jinja",
                "--offline",
                "--no-ui",
                "--no-agent",
                "--no-reasoning-preserve",
                "--cache-ram",
                "512",
                "--ctx-size",
                &ctx.to_string(),
                "--threads",
                &s.threads.to_string(),
                "--threads-batch",
                &s.batch_threads.to_string(),
                "--batch-size",
                &s.batch_size.to_string(),
                "--ubatch-size",
                &s.micro_batch.to_string(),
                "--flash-attn",
                "on",
                "--cache-type-k",
                kv_cache,
                "--cache-type-v",
                kv_cache,
            ])
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);

        if s.auto_fit_gpu || !using_default_model {
            cmd.args([
                "--fit",
                "on",
                "--fit-target",
                &s.gpu_reserve_mib.to_string(),
            ]);
        } else {
            cmd.args(["--fit", "off", "--n-gpu-layers", &s.gpu_layers.to_string()]);
        }

        if s.draft_tokens > 0 && model.has_mtp {
            cmd.args([
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                &s.draft_tokens.to_string(),
            ]);
        }
        let parent = std::process::id() as i32;
        // A killed CLI must release its GPU allocation even when Drop cannot run.
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
        drop(socket);
        let child = cmd
            .spawn()
            .with_context(|| format!("Could not launch {}", s.server_binary.display()))?;

        let state = Arc::new(AtomicU8::new(STATE_LOADING));
        let stop_probe = Arc::new(AtomicBool::new(false));
        let health_url = format!("{origin}/health");
        let probe_key = api_key.clone();
        let state_bg = state.clone();
        let stop_bg = stop_probe.clone();
        let child_pid = child.id();
        let probe = thread::spawn(move || {
            let Ok(client) = Client::builder()
                .no_proxy()
                .timeout(Duration::from_millis(800))
                .build()
            else {
                state_bg.store(STATE_FAILED, Ordering::Release);
                return;
            };
            let start = Instant::now();
            while !stop_bg.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(240) {
                if pid_dead(child_pid) {
                    state_bg.store(STATE_FAILED, Ordering::Release);
                    return;
                }
                if let Ok(resp) = client.get(&health_url).bearer_auth(&probe_key).send()
                    && resp.status().is_success()
                {
                    state_bg.store(STATE_READY, Ordering::Release);
                    return;
                }
                for _ in 0..5 {
                    if stop_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            }
            if !stop_bg.load(Ordering::Relaxed) {
                state_bg.store(STATE_FAILED, Ordering::Release);
            }
        });

        Ok(Self {
            base: format!("{origin}/v1"),
            api_key,
            origin,
            model_path: model.path.clone(),
            model_name: model.name.clone(),
            quant_label: model.quant.label.clone(),
            kv_cache: kv_cache.to_owned(),
            child,
            _guard: guard,
            log_path,
            started: Instant::now(),
            state,
            stop_probe,
            probe: Some(probe),
        })
    }

    /// Wait until the spawned server passes `/health`, showing a spinner only if it isn't ready yet.
    pub fn wait_ready(&mut self) -> Result<()> {
        if let Some(status) = self.child.try_wait()? {
            bail!(
                "llama-server exited ({status}). See {}",
                self.log_path.display()
            );
        }
        if self.is_ready() {
            return Ok(());
        }

        let spinner = Spinner::start(format!(
            "Loading {} ({} · {} KV)…",
            self.model_name, self.quant_label, self.kv_cache
        ));
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()?;
        let guard = crate::interrupt::Inference::watch(self.pid())?;
        loop {
            if guard.cancelled() {
                spinner.clear();
                bail!("Model loading interrupted");
            }
            if let Some(status) = self.child.try_wait()? {
                spinner.clear();
                bail!(
                    "llama-server exited ({status}). See {}",
                    self.log_path.display()
                );
            }
            if self.is_ready() {
                break;
            }
            if let Ok(response) = client
                .get(format!("{}/health", self.origin))
                .bearer_auth(&self.api_key)
                .send()
                && response.status().is_success()
            {
                self.state.store(STATE_READY, Ordering::Release);
                break;
            }
            if self.started.elapsed() > Duration::from_secs(240) {
                spinner.clear();
                bail!(
                    "Model startup timed out. See {}",
                    self.log_path.display()
                );
            }
            thread::sleep(Duration::from_millis(150));
        }
        let elapsed = self.started.elapsed().as_secs_f32();
        spinner.clear();
        if crate::terminal::interactive() {
            eprintln!(
                "  {}",
                muted(&format!(
                    "Loaded {} ({} · {} KV) in {elapsed:.1}s",
                    self.model_name, self.quant_label, self.kv_cache
                ))
            );
        }
        Ok(())
    }

    pub fn start(s: &Settings, model: &ModelInfo, kv_cache: &str) -> Result<Self> {
        let mut backend = Self::spawn(s, model, kv_cache)?;
        backend.wait_ready()?;
        Ok(backend)
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.stop_probe.store(true, Ordering::Relaxed);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.probe.take() {
            let _ = handle.join();
        }
    }
}
