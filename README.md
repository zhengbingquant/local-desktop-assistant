# Luma 0.2 — Local-First Coding Agent & Quantized Inference Harness

[Qwen4-35B-A3B Study](docs/qwen4-study.md) | [Qwen3.8 Technical Paper](docs/paper.md) | [Linux Guide](docs/linux.md) | [Agent Harness](docs/agent-harness.md) | [Model Setup](docs/model-setup.md)

![Luma 0.2 interactive terminal welcome banner running locally](docs/welcome.png)

**A native Rust local coding agent engineered for hybrid Gated DeltaNet + MoE reasoning models (`Qwen4-35B-A3B` default and `Qwen3.8-27B`) on consumer 6 GB GPUs — zero cloud telemetry, zero Ollama dependency, dynamic GPU MoE caching (`llama.cpp b13043`), and verifiable BF16-anchored quantization.**

### Qwen4-35B-A3B Variants vs. Original BF16 & Local Qwen3.8-27B (`RTX 4050 6 GB · Ryzen 5 7640HS · 30 GB RAM`)

| Model / Quantization (`llama.cpp b13023 / b13043`) | Disk (Core + Engram) | WikiText-2 PPL (Δ vs BF16) | Mean KLD vs BF16 | Prefill `pp512` | Decode (`tg` / Coding) | Context / Swap | GPQA Direct (86 Phys) | GPQA Thinking (`high`) | 20-Task Coding (`low`) | Compliance |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B Original `BF16`** | 112.8 GB (71.9 + 41.0) | 7.8689 (base) | 0.00000 | 20.8 t/s | 6.43 t/s | 4K / 541M swap | 33/86 (38.4%) | 86.9% *(official)* | — | Censored |
| **★ `SC117 abliterated-UD-Q4_K_XL` + `Q8_0`** *(study laptop, `b13043 -lm auto`)* | **46.5 GB (24.7 + 21.8)** | **7.8935 (+0.31%)** | — | 245.5 t/s | **40.7 / 42.7 t/s** (`1.0s` load) | **32K / 0M** | 33/86 (38.4%) | **18/20 (90.0%)** | 15/20 (75.0%) | **0/12 refusals, 0 caveats** |
| **`DealignAI-Uncensored-Q4_K_M`** *(runner-up, `b13043 -lm auto`)* | 37.5 GB (22.1 + 15.4) | 7.9521 (+1.06%) | — | 273.7 t/s | 39.9 / 38.1 t/s (`1.3s` load) | 32K / 0M | **38/86 (44.2%)** | 16/20 (80.0%) | 15/20 (75.0%) | 0/12 refusals, 1 caveat |
| **`UD-Q4_K_XL` + `Q8_0` Engram** *(normal censored, `b13023`)* | 46.5 GB (24.7 + 21.8) | **7.8644 (-0.06%)** | **0.03793** | **377.0 t/s** | **52.2 / 41.9 t/s** | 32K–64K / 0M | 35/86 (40.7%) | 17/20 (85.0%) | 16/20 (80.0%) | 1/12 refusal |
| **[`Luma-Q4_K_XL` V2](https://huggingface.co/zhengbingquant/Qwen4-35B-A3B-Luma-GGUF)** *(BF16 surgical + `Q8_0`, published on HF)* | 47.0 GB (25.2 + 21.8) | 7.8673 (-0.02%) | 0.04000 | 362.6 t/s | 46.5 t/s | 32K / 0M | 33/86 (38.4%) | — | **17/20 (85.0%)** | Censored |
| **Qwen3.8-27B `Q4_K_M-imatrix`** *(prior default, `b13023`)* | 18.5 GB | — | 0.01200* | 206.2 t/s | 6.91 t/s | 16K / 0M | 49/86 (57.0%) | 89.2% *(official)* | 17/20 (85.0%)* | Censored |

*\*Qwen3.8-27B KLD and 20-task scores from the prior `b12927` study in [docs/paper.md](docs/paper.md); full Qwen4-35B-A3B quantization ablations, 4-way abliterated shootout (`SC117-UD`, `DealignAI`, `SC117 LoRA`, `SC117 Strata + Loop`), and `b13043 -lm auto` runtime tuning in [docs/qwen4-study.md](docs/qwen4-study.md).*

### Prior Qwen3.8-27B Study Summary (`b12927`)

| Metric (Ryzen 5 7640HS · 30 GB RAM · RTX 4050 6 GB) | Before (`v0.1` naive `Q4_K_M`) | After Default (`Q4_K_M-imatrix`, `low`) | After Escalated (`Q6_K-imatrix`, `high`) | Net Gain |
| :--- | ---: | ---: | ---: | ---: |
| **Mean KL-Divergence vs. 51 GiB BF16** *(held-out)* | `0.02903` | **`0.01200`** | **`0.00187`** | **−58.7% / −93.5%** |
| **99th-Percentile KL-Divergence vs. BF16** | `0.43628` | **`0.16720`** | **`0.02305`** | **−61.7% / −94.7%** |
| **Token Probability Error (RMS Δp vs. BF16)** | `5.94%` | **`3.56%`** | **`1.45%`** | **−40.1% / −75.6%** |
| **Same Top-1 Token Agreement vs. BF16** | `93.79%` | **`96.21%`** | **`97.45%`** | **+2.42 / +3.66 pp** |
| **Held-Out Perplexity** *(24 chunks, 12,288 tok)* | `2.1832` | **`2.1696`** | **`2.1395`** | **−0.0136 / −0.0437** |
| **20-Task Executable Agentic Benchmark** | `13/20 (65.0%)` | **`17/20 (85.0%)`** | **`3/3` remaining misses solved** | **+20.0 pp** *(0/20 truncations)* |
| **5.5K-Token Long-Context Prefill** | `108.3 tok/s` | **`232.1 tok/s`** | `191.8 tok/s` | **2.14× faster** |
| **Tool-Schema Prompt Prefill** *(~650 tok)* | `89.6 tok/s` | **`169.7 tok/s`** | `144.4 tok/s` | **1.89× faster** |
| **Weight Footprint on Disk** | `15.84 GiB` | `17.24 GiB` | `21.61 GiB` | `+8.8%` default / `100%` local |

---

## Why Luma 0.2?

Running a frontier-class 27B reasoning model locally on a 6 GB laptop GPU usually breaks in four predictable ways:

1. **Naive 4-bit quantization corrupts recurrent state.** `Qwen3.8-27B` is a 65-block hybrid architecture (48 Gated DeltaNet linear-attention layers + 16 full-attention layers + 1 MTP speculative head). Standard `Q4_K_M` quantizes the 48 `ssm_beta_alpha` decay/step matrices (only `45.1 MiB` in BF16!) down to 4 bits, introducing `0.029` KL-divergence distortion against full BF16.
2. **Unbounded chain-of-thought starves tool turns.** Without explicit `reasoning_budget_tokens` and `--no-reasoning-preserve`, reasoning models burn the entire `max_tokens` allocation inside `<think>` blocks (`0` code characters emitted) and bloat the 16K KV cache across multi-step tool loops.
3. **CPU-spilled layers bottleneck prefill.** Splitting a 27B model across 6 GB VRAM and system DDR5 RAM stalls on PCIe weight transfers at `ubatch = 128` and drops prompt prefill to ~60–108 tok/s.
4. **Local agent harnesses drift across platforms.** Divergent GGUF parsers, secret filters, and edit-approval policies create subtle security bugs and confusion between Linux and Windows.

Luma 0.2 addresses all four with **surgical BF16-imatrix mixed-precision quantization**, **bounded effort-tiered routing**, **local `llama.cpp` serving**, and a **unified cross-platform Rust core** (`src/gguf.rs` + `src/policy.rs`).

---

## Research & Benchmark Results

The Qwen3.8 study used disjoint calibration and test corpora (`96` calibration files vs. `33` held-out test files, `0%` overlap) and an executable 20-task coding, debugging, math/VM tracing, Luma JSON tool-calling, and 5.5K-token retrieval suite. See [docs/paper.md](docs/paper.md) for the complete methodology, per-task matrix, and ablation tables.

### 1. Quantization Fidelity vs. Full 51 GiB BF16

![Figure 1: Weight Quantization Fidelity vs Full BF16](docs/benchmark-fidelity.png)

- **BF16-calibrated importance matrix + surgical tensor protection** cuts KL-divergence by **58.7%** at `Q4_K_M-imatrix` (`5.42 bpw`, `+1.4 GiB`) and **93.5%** at `Q6_K-imatrix` (`6.79 bpw`, `21.6 GiB`).
- Switching KV cache from `q4_0` to `q8_0` alone eliminates **8.6%** of KLD (`0.02903 → 0.02653`) at **zero GPU-layer cost** (`19` layers on RTX 4050 6 GB at `ub128`, because only 16 of 64 layers hold KV caches).

### 2. End-to-End 20-Task Agentic Accuracy & Throughput

![Figure 2: End-to-End 20-Task Agentic Benchmark and Throughput](docs/benchmark-accuracy-speed.png)

- **Coding accuracy jumped from `40%` (2/5) to `100%` (5/5)** and **overall accuracy rose from `65%` (13/20) to `85%` (17/20)** in the default `effort = low` profile (`reasoning_budget_tokens = 768`, `0/20` truncations).
- Escalating the 3 remaining misses (`bug_utf8_prefix`, `math_vm_trace`, `math_combinatorics`) to `/effort high` (`Q6_K-imatrix`, `xhigh`, budget `2048`) solved **3/3 (100%)**.
- Raising micro-batch to `512` with `8` decode / `12` batch threads more than **doubled long-context prefill (`2.14×`)** and nearly **doubled tool-schema prefill (`1.89×`)**.

### 3. Inside Qwen3.8-27B Surgical Mixed-Precision Quantization

![Inside Qwen3.8-27B Surgical Mixed-Precision Quantization](docs/inside-deltanet-quant.png)

- Keeping all `48× blk.*.ssm_beta_alpha.weight` matrices in **lossless BF16** adds only **32.6 MiB** over naive `Q4_K_M` (`0.2%` of the model) while protecting linear-attention state transitions across the full 16K window.
- Protecting `attn_k`, `attn_v`, `output.weight`, and the MTP draft projection `nextn.eh_proj` in `Q8_0` preserves full-attention routing, final logit fidelity, and 3-token speculative acceptance (`80.5%–85.4%`).

---

## System Architecture

![Luma 0.2 end-to-end architecture, hybrid 65-block runtime, and 20-task verified scores](docs/luma-architecture.png)

Luma ships as a **single Rust crate (`luma`)** supporting **Linux and Windows** with shared GGUF metadata inspection (`src/gguf.rs`), shared workspace security policy (`src/policy.rs`), bounded reasoning budgets (`reasoning_budget_tokens` + `--no-reasoning-preserve`), and replaceable local `llama.cpp` inference.

### Cross-Platform Module Architecture

| Layer | Shared Core | Linux (`src/linux/`) | Windows (`src/*.rs`) |
| :--- | :--- | :--- | :--- |
| **GGUF & Effort Routing** | `src/gguf.rs` (`QuantInfo`, `QuantTier`, shard skip, effort template mapping, bandwidth TPS model) | `src/linux/models.rs` (auto-pair `low`/`high` weights, hardware probe) | `src/model.rs` (auto-pair `low`/`high` weights, GPU-resident 7B vs. 27B tuning) |
| **Security & File Policy** | `src/policy.rs` (`.env` / SSH / key / credential guards, ignored dirs, root `.gitignore`, binary filter) | `src/linux/tools.rs` (symlink/path-escape check, atomic replacement and no-clobber creation, `case_insensitive` search) | `src/workspace.rs` (junction/symlink check, no-clobber create, root `.gitignore`, 2 MiB text cap) |
| **Inference Runtime** | `llama.cpp b13023` installer pin, loopback server, `--offline --no-ui --no-agent --no-reasoning-preserve` | `src/linux/backend.rs` (async preload, 3-state live probe, `/proc` health, `--fit on --fit-target 400`) | `src/runtime.rs`, `src/process.rs` (interactive preload, Windows Job Objects kill-on-close, `--fit on`) |
| **Sessions & Recovery** | Local-only persistence (never uploaded) | `src/linux/session.rs`, `rewind.rs` (JSON sessions + SHA-256 inverse-edit `/rewind` + `/diff`) | `src/sessions.rs` (bundled SQLite `history.sqlite3` with atomic transactions + secure delete) |
| **Web Research** | Off by default on both platforms | Disabled (100% offline local-first) | `src/web.rs` (explicit `/web auto`, per-request approval, DNS pinning, public HTTPS only) |

---

## Quickstart

Once the binary, runtime, and weights are installed, Luma can work offline. Inference uses a loopback connection. The setup commands below explicitly download artifacts. Both installers pin `b13023` and the Qwen4 download supplies the base UD weights. The `b13043` figures above come from a separately installed runtime on the study laptop.

### Pre-Built Surgical IMatrix Weights (Hugging Face)

Download our verified BF16-imatrix GGUF weights directly from **[`blue1ambient/Qwen3.8-27B-Luma-GGUF`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF)** (Apache-2.0, quantized from pinned `Qwen/Qwen3.8-27B` BF16), or rebuild locally from BF16 below:

| Artifact | Size | Role | SHA-256 |
| :--- | ---: | :--- | :--- |
| [`Qwen3.8-27B-Q4_K_M-imatrix.gguf`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF/blob/main/Qwen3.8-27B-Q4_K_M-imatrix.gguf) | `17.24 GiB` | Default fast/low tier (`−58.7%` KLD) | `e5180db10c94c2a2a23b6b97793383d6ba0517283a31e26fdf842c1bc0290c90` |
| [`Qwen3.8-27B-Q6_K-imatrix.gguf`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF/blob/main/Qwen3.8-27B-Q6_K-imatrix.gguf) | `21.61 GiB` | High-precision `/effort high` tier (`−93.5%` KLD) | `933a092ee730f989c35cf3631ee2bbd43be19476128572292cec106e40269892` |
| [`Qwen3.8-27B.imatrix`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF/blob/main/Qwen3.8-27B.imatrix) | `23 MiB` | 24-chunk BF16 importance matrix (400 tensors) | Included on Hugging Face |

### Linux (NVIDIA CUDA · Direct Download or Local BF16 Rebuild)

The Linux download requires Python 3, curl, and an NVIDIA driver compatible with the CUDA runtime. The build uses Rust and Git. The optional Qwen3.8 BF16 conversion also requires uv and about 130 GiB of free disk.

```bash
git clone https://github.com/zhengbingquant/local-desktop-assistant.git
cd local-desktop-assistant

# 1. Install pinned llama.cpp b13023 CUDA 13.5 runtime
bash scripts/runtime.sh install

# 2a. Fastest (recommended): download verified Qwen4-35B-A3B UD-Q4_K_XL core + Q8_0 Engram
python3 scripts/download.py qwen4

# 2b. Optional: rebuild surgical Qwen4-35B-A3B-Luma-Q4_K_XL locally from BF16 + imatrix:
# bash scripts/runtime.sh convert-qwen4

# 2c. Optional: also install Qwen3.8-27B-Q4_K_M-imatrix / Q6_K-imatrix for /model switching:
# mkdir -p ~/.local/share/luma/models
# curl -fL -o ~/.local/share/luma/models/Qwen3.8-27B-Q4_K_M-imatrix.gguf \
#   https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF/resolve/main/Qwen3.8-27B-Q4_K_M-imatrix.gguf

# 3. Build and install the luma binary
source "$HOME/.cargo/env"
cargo install --locked --path . --root "$HOME/.local"

# 4. Inspect hardware, detected weights, and launch in any project
luma doctor
cd /path/to/your/project
luma
```

> Full Linux setup, imatrix generation, and one-shot CLI flags: [docs/linux.md](docs/linux.md).

### Windows (CUDA 13 / CUDA 12 / Vulkan / CPU)

Prerequisites: Stable Rust (MSVC toolchain), Visual Studio C++ Build Tools, and Windows SDK. Cargo bundles SQLite directly into `luma.exe`.

```powershell
git clone https://github.com/zhengbingquant/local-desktop-assistant.git
cd local-desktop-assistant
cargo build --release --locked

# 1. Install pinned llama.cpp b13023 runtime (defaults to CUDA 13; or --backend vulkan / cpu)
.\target\release\luma.exe install-runtime

# 2. Download SHA-256 verified weights from Hugging Face
.\target\release\luma.exe download qwen4     # Qwen4-35B-A3B UD-Q4_K_XL + Q8_0 Engram (default)
.\target\release\luma.exe download 27b       # Optional Qwen3.8-27B-Q4_K_M-imatrix (17.24 GiB)
.\target\release\luma.exe download 27b-q6    # Optional Q6_K-imatrix (21.61 GiB) for /effort high
.\target\release\luma.exe download 7b        # Optional Qwen2.5-Coder-7B (4.36 GiB, GPU-resident)

# 3. Install luma command shim on PATH
.\target\release\luma.exe install-command

# 4. Launch in any project (or drag a folder onto Start Assistant.bat)
cd C:\path\to\your\project
luma
```

> Legacy PowerShell wrappers (`scripts\*.ps1`) forward to the same Rust binary. Put additional GGUFs in `models\` (or `~/.local/share/luma/models/` on Linux) and switch live with `/model` or `/effort`.

---

## Interactive Terminal, Permissions & Controls

Type `/` at the prompt for the live filterable command palette, `@` for workspace file completion (Linux), or `!command` on Linux for direct shell commands. Press **Shift+Tab** to cycle safe modes without losing your draft.

### Unified Permission Modes (Linux & Windows)

| Mode | Shortcut / Command | Read Workspace | Edit & Create Files | Delete Files (Windows tool) | Shell Command |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ask** *(default)* | `Shift+Tab` / `/mode ask` | Allowed *(policy-filtered)* | Show colored diff & ask | Show & ask | Show command & ask |
| **Accept edits** | `Shift+Tab` / `/mode acceptEdits` *(Win: `/mode workspace`)* | Allowed *(policy-filtered)* | Auto-apply + show diff | Show & ask | Show command & ask |
| **Plan** *(read-only)* | `Shift+Tab` / `/plan` | Allowed *(policy-filtered)* | Blocked *(removed from schema)* | Blocked | Blocked |
| **Full access** *(session-only)* | `/permissions bypassPermissions` *(Win: `/mode full`)* or `--dangerously-skip-permissions` | Allowed *(policy-filtered)* | Auto-apply + show diff | Auto-apply | Auto-run + show |

- `Shift+Tab` **never** enters Full access (`bypassPermissions`); it always cycles strictly between `Ask`, `Accept edits`, and `Plan` (and exits Full access back to `Ask`).
- Full access applies to the current session. Switching workspaces on Windows resets permissions to Ask and turns web research off.

### Keybindings & Essential Slash Commands

| Control / Command | Action |
| :--- | :--- |
| `Shift+Tab` | Cycle `Ask` → `Accept edits` → `Plan` while preserving your input draft |
| `Ctrl+O` · `/think [on\|off]` | Toggle live dimmed `<think>` stream vs. compact `Thinking…` spinner (`∴ Thought for Xs`) |
| `/effort [off\|low\|medium\|high]` | Switch reasoning budget (`0 / 1024 / 3072 / 7168`, mapping `medium → high` and `high → xhigh` on Qwen4) and auto-route paired quantizations when installed |
| `/model [name\|path]` | Inspect installed local GGUFs with quantization tier, disk footprint, and estimated `tok/s` |
| `/diff [git]` · `/rewind` (`Esc Esc`) | Inspect colored session diffs or restore `files`, `chat`, or `both` via SHA-256 verified inverse edits *(Linux)* |
| `/resume` · `/compact` · `/context` | Search & resume saved chats, summarize older turns, or inspect live context-window usage |
| `/status` · `/cost` · `/config` | View active server/quant/speed telemetry, local token totals, or interactively edit persistent defaults |
| `Ctrl+R` · `Ctrl+L` · `Ctrl+C` | Reverse-search prompt history, redraw screen, or cancel active generation cleanly |

---

## Privacy & Security Architecture

- **100% Local Inference by Default:** `llama-server` binds exclusively to `127.0.0.1` on an ephemeral port with a per-run API key supplied privately to the server process, `--offline`, `--no-ui`, and `--no-agent`. The HTTP client bypasses system proxies and rejects redirects.
- **Runtime compatibility:** Luma reads GGUF headers locally. The installed llama.cpp-compatible server must support the model architecture and selected launch options.
- **Shared Secret & Boundary Policy (`src/policy.rs`):** Both Linux and Windows enforce identical workspace containment — rejecting symlinks/junctions escaping the root, blocking `.env` / `.env.*` (while permitting `.env.example` / `.sample` / `.template`), SSH keys (`id_rsa`, `id_ed25519`), `.pem` / `.key` / `.p12`, `.npmrc`, `.netrc`, `.aws`, and service-account credential files, skipping binary assets, and respecting root `.gitignore` without false-positiving on source code like `password_hash.rs`.
- **Crash-Safe Edits:** The built-in file tools recheck the reviewed contents and publish edits through a temporary file in the destination directory. Linux additionally records SHA-256 checkpoints for `/rewind`. Approved shell commands run with the user’s OS permissions and can change files outside these controls.
- **Local files:** Linux stores its application data under `~/.local/share/luma` and settings under `~/.config/luma` by default. Windows keeps weights and runtimes in the installation directory and sessions under `%LOCALAPPDATA%\LocalAssistant`. Model and runtime directories are Git-ignored.

---

## Documentation & Research

| Document | Contents |
| :--- | :--- |
| **[Technical Research Paper (`docs/paper.md`)](docs/paper.md)** | Full quantization research, Qwen3.8-27B hybrid DeltaNet tensor anatomy, bounded-reasoning methodology, Mermaid architecture/sequence/state diagrams, 20-task per-task table, ablations, trade-offs, and reproducibility manifest. |
| **[Linux Guide (`docs/linux.md`)](docs/linux.md)** | Linux installation from verified BF16 weights, imatrix quantization, interactive terminal controls, `/rewind`, and one-shot / piped CLI usage. |
| **[Agent Harness (`docs/agent-harness.md`)](docs/agent-harness.md)** | Deep dive into streaming SSE cancellation, context compaction, structured & fallback tool parsing, cross-platform storage, and recorded engineering trade-offs. |
| **[Model & Runtime Setup (`docs/model-setup.md`)](docs/model-setup.md)** | GGUF metadata discovery, hardware auto-fit heuristics, GPU-resident 7B vs. hybrid CPU+GPU 27B tuning experiments, and Windows/Linux runtime management. |

Licensed under the [MIT License](LICENSE).
