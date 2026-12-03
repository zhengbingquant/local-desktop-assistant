use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::Client;
use std::{
    fs::{File, OpenOptions},
    net::TcpListener,
    os::unix::{fs::OpenOptionsExt, process::CommandExt},
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use crate::settings::{Settings, data_dir, lock, private_dir};

pub const API_ALIAS: &str = "luma-local";

pub struct Backend {
    pub base: String,
    child: Child,
    _guard: File,
    log_path: PathBuf,
}

impl Backend {
    pub fn pid(&self) -> u32 {
        self.child.id()
    }
    pub fn alive(&mut self) -> Result<bool> {
        Ok(self.child.try_wait()?.is_none())
    }

    pub fn start(s: &Settings) -> Result<Self> {
        ensure!(
            s.server_binary.is_file(),
            "Inference runtime missing at {}",
            s.server_binary.display()
        );
        ensure!(
            s.model_file.is_file(),
            "Model missing at {}",
            s.model_file.display()
        );
        let dir = data_dir()?.join("run");
        private_dir(&dir)?;
        let guard = lock(&dir.join("inference.lock")).context(
            "One model already uses this profile. Close the other luma instance to free its memory",
        )?;
        let socket = TcpListener::bind(("127.0.0.1", 0))?;
        let port = socket.local_addr()?.port();
        let origin = format!("http://127.0.0.1:{port}");
        let log_path = dir.join("server.log");
        let log = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&log_path)?;
        let mut cmd = Command::new(&s.server_binary);
        cmd.arg("--model")
            .arg(&s.model_file)
            .args([
                "--alias",
                API_ALIAS,
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--parallel",
                "1",
                "--jinja",
                "--offline",
                "--no-ui",
                "--no-agent",
                "--cache-ram",
                "512",
                "--ctx-size",
                &s.context.to_string(),
                "--threads",
                &s.threads.to_string(),
                "--threads-batch",
                &s.batch_threads.to_string(),
                "--n-gpu-layers",
                &s.gpu_layers.to_string(),
                "--batch-size",
                &s.batch_size.to_string(),
                "--ubatch-size",
                &s.micro_batch.to_string(),
                "--flash-attn",
                "on",
            ])
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        if s.draft_tokens > 0 {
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
        let mut backend = Self {
            base: format!("{origin}/v1"),
            child,
            _guard: guard,
            log_path,
        };
        eprintln!(
            "Loading {} …",
            s.model_file
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        );
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()?;
        let guard = crate::interrupt::Inference::watch(backend.pid())?;
        let start = Instant::now();
        loop {
            ensure!(!guard.cancelled(), "Model loading interrupted");
            if let Some(status) = backend.child.try_wait()? {
                bail!(
                    "llama-server exited ({status}). See {}",
                    backend.log_path.display()
                );
            }
            if let Ok(response) = client.get(format!("{origin}/health")).send()
                && response.status().is_success()
            {
                break;
            }
            if start.elapsed() > Duration::from_secs(240) {
                bail!(
                    "Model startup timed out. See {}",
                    backend.log_path.display()
                );
            }
            thread::sleep(Duration::from_millis(250));
        }
        Ok(backend)
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
