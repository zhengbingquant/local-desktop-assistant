# Luma for Linux

![Cyan LOCALAI wordmark above the active model in Luma](welcome.png)

Run Luma from the project you want it to work on. Interactive startup opens the prompt and preloads a private loopback llama.cpp server. It stays warm between turns and exits with the CLI. A fresh Linux runtime installation uses `b13023`. When both builds are installed in their standard directories, a new profile selects `b13043`. An existing profile uses its configured `server_binary`.

```bash
luma
```

Try “Find the function that parses the config, explain its fallback behavior, and show me the relevant lines.” For a change, describe the intended behavior and ask it to run the project's tests.

| Command | Use |
| --- | --- |
| `luma -C /path/to/project` | Work in a specific project. |
| `luma --resume` | Continue the latest saved conversation for this project. |
| `luma --resume SESSION_ID` | Continue a particular conversation. |
| `luma --read-only -p 'How do I run the tests?'` | Ask one question and exit. |
| `luma --dangerously-skip-permissions` | Skip tool approval prompts for this session only (never saved as default; press `Shift+Tab` to return to `ask`). |
| `luma --think` | Enable high reasoning effort for harder tasks. |
| `luma --effort low\|high` | Start with a specific effort & quantization profile (`off`, `low`, `medium`, `high`). |
| `luma --show-thinking` | Stream the model's live thinking process instead of compact `Thinking…`. |
| `luma doctor` | Inspect the installation, GPU detection, installed GGUFs with estimated tok/s, and inference settings. |

### Interactive controls

Type `/` at the prompt to open the live filterable Claude Code-style command palette, navigate with **↑ / ↓**, press **Tab** to complete with arguments, **Enter** to run, or **Esc** to close. Type `@` to open the live workspace file picker (or reference `@src/main.rs` / `@"notes with spaces.txt"`). Type `!command` to run a shell command after confirmation and record its output. Press `?` on an empty prompt for shortcuts, **Ctrl+O** to toggle live thinking display vs. compact `Thinking…`, **Shift+Tab** to cycle modes, **Esc Esc** on an empty prompt to open `/rewind`, **Ctrl+L** to clear the screen without clearing chat, **Ctrl+R** to reverse-search prompt history, **Alt+Enter** / **Ctrl+J** to insert a newline, and **Ctrl+C** to interrupt inference or clear a draft (twice to exit). The welcome screen and status bar adapt to small terminals and `NO_COLOR`.

| Control | Behavior |
| --- | --- |
| `Shift+Tab` or `/permissions [MODE]` (`/mode`) | Cycle `default` (`ask`), `acceptEdits`, or `plan` while preserving your draft (`Shift+Tab` never enters `bypassPermissions`; it exits back to `ask`). `/permissions bypassPermissions` requires confirmation and is never saved to `settings.toml`. |
| `/effort [off\|low\|medium\|high]` | Pick thinking effort and quantization tier with estimated tokens/sec. `low` uses capped brief thinking (`1024` token budget); `medium` maps to Qwen4 `high` (`3072` budget); `high` maps to Qwen4 `xhigh` (`7168` budget, `10240` max tokens) and auto-selects high-precision paired weights when installed. All efforts default to `q8_0` KV cache so switching tiers on the same weights does not reload the server. |
| `/think [on\|off]` (`/verbose`, `Ctrl+O`) | Toggle showing the live dimmed thinking process vs. a compact `Thinking…` spinner and collapsed `∴ Thought for Xs` summary. |
| `/model [NAME\|PATH]` | Pick from installed local GGUF weights with quantization tags, sizes, and estimated tokens/sec. |
| `/plan [task]` | Switch to read-only inspection tools (optionally running a task immediately). Starting with `--read-only` locks plan mode. |
| `/diff [git]` | Review colored session edits, including new files. Use `/diff git` for tracked changes against HEAD. |
| `/rewind` (`/checkpoint`, `/undo`, `Esc Esc`) | Interactively pick a turn and restore `files`, `chat`, or `both`. Shell-command edits stay outside file rewind. |
| `/resume [ID\|N]` (`/continue`) | Search and pick a saved conversation in this workspace. `luma -c` continues the latest session. |
| `/compact [focus]` | Summarize the conversation into a concise continuation while keeping the original session. |
| `/btw <question>` | Ask a quick side question without adding it to the main conversation history. |
| `/context` | Show a visual context-window progress bar and token breakdown. |
| `/status`, `/cost` (`/stats`), `/memory`, `/init` | Inspect active model/quant/speed/server state, local token stats, loaded `AGENTS.md`/`CLAUDE.md`, or propose an `AGENTS.md`. |
| `/config` (`/settings`) | Interactively change thinking display, effort, model, or mode, or save defaults to `settings.toml`. |
| `/clear` (`/reset`, `/new`), `/history`, `/cls`, `/exit` | Start fresh, print the formatted transcript, clear the screen (`Ctrl+L`), or quit. |

Run `luma -p "question"` for a one-shot answer. With `cat build.log | luma -p "explain the failure"`, the piped text is input for the model and the session is locked to plan mode by default. Only the explicit `--dangerously-skip-permissions` flag enables edits or commands with piped input. A one-shot with terminal input can request approval. Automatically approved edits and commands show their previews on stderr in one-shot mode.

File rewind works across restarts for edits recorded with checkpoints. Luma reconstructs each inverse edit from the saved tool arguments and verifies content hashes before applying it. If an affected file has changed, Luma reports the conflict. If saving the rewound chat fails, Luma attempts to roll back the file changes and reports any rollback failure. A hard interruption between a workspace write and its transcript checkpoint can leave the two out of sync.

## Tools and settings

The model can list directories, search literal text, read lines, create a file, replace a unique passage, and run a program with an argument array. Ask mode displays each proposed edit or command for approval. Press Enter to decline. Accept-edits mode displays the diff and automatically applies file edits and creations. Shell commands still require confirmation. Commands start in the selected workspace and run with the user's normal OS permissions. The default timeout is 60 seconds and the maximum is 300 seconds.

The built-in file tools check workspace-relative paths and resolved symlink targets against the workspace boundary, blocked names and the root `.gitignore`. The same checks apply to explicit `@file` references and the picker. They block credential files such as `.env`, SSH keys, and service-account JSON files. An unquoted token such as `@dataclass` stays in the prompt when it does not refer to a file. Edits recheck the original and publish a complete temporary file. For a new file, Luma uses a hard link or a no-replace rename so an existing destination is preserved.

Use `/config` to inspect settings, change preferences or auto-tune CPU/GPU settings. Interactive `/effort` and `/think` update their preferences in the latest saved configuration under a lock. Use **Save preferences** to persist the session's selected model and permission mode. Bypass mode applies to the current run only.

Edit `~/.config/luma/settings.toml` to set the model or server path, context, output and step limits, CPU threads, batch sizes, GPU reserve, KV cache, and optional low- and high-effort models. The default for automatic GPU fitting is a 400 MiB reserve. Supported partial-offload MoE profiles can use a dynamic expert cache. Project instructions come from `AGENTS.md` followed by `CLAUDE.md` in the workspace root, up to 6 KiB each.

Transcripts are saved under `~/.local/share/luma/sessions/` after complete tool batches and turns. When inference input exceeds the context budget, Luma drops older turns from the request first, then shortens large tool payloads if needed. The complete history stays on disk. The latest backend log is `~/.local/share/luma/run/server.log`. A lock allows one model process per installation.

## Measured laptop profile

On the Ryzen 5 7640HS (6 cores / 12 threads, 30 GiB RAM) and 6 GB RTX 4050 Laptop GPU running **`llama.cpp b13043`**, the study used **`Qwen4-35B-A3B Uncensored`** (`SC117` pre-transplanted `abliterated-UD-Q4_K_XL` core + `--ple Q8_0` Engram, `43.3 GiB` total) at `32,768`-token context (`q8_0` KV cache), `6` physical decode / `12` batch threads, `batch 2048 / ubatch 512`, `--load-mode auto --lazy-mode on --cpu-moe --moe-cache-mib 1344 --moe-cache-cpu-share 0.95`, and `2` MTP draft tokens — achieving **`1.00s` cold load**, **`40.7–42.7 tok/s` thinking/coding decode** (`61%` MTP acceptance), **`0 MiB` swap**, **`7.8935` WikiText-2 PPL** (`+0.31%` vs. BF16), **`18/20 (90.0%)` GPQA Diamond Thinking**, and **`0/12` hard refusals + `0/12` caveats**. See [docs/qwen4-study.md](qwen4-study.md) for the complete Qwen4-35B-A3B and abliterated shootout study.

When switching to dense `Qwen3.8-27B` via `/model`, Luma automatically uses `--fit on --fit-target 400` and `q8_0` KV cache (`6.91 tok/s` decode / `206.2 tok/s` prefill on `b13023`, up from `4.95 tok/s` on `b12927`). Set `draft_tokens = 0` in `settings.toml` to disable speculative decoding.

### Earlier Qwen3.8-27B quantization study on b12927

Quantizing directly from the verified BF16 checkpoint with a held-out-disjoint importance matrix (`llama-imatrix`) and protecting sensitive Qwen3.8 Gated DeltaNet tensors (`ssm_beta_alpha` in `BF16`, full-attention projections, `output.weight`, and MTP `nextn.eh_proj` in `Q8_0`/`Q6_K`) plus adding `reasoning_budget_tokens` and `ub512` / `q8_0` KV tuning produced the following results on this laptop (24 held-out chunks of 512 tokens for PPL, 6 chunks vs. BF16 for KL-divergence, and 20 executable coding/debugging/math/tool/long-context tasks — full methodology and ablations in [docs/paper.md](paper.md)):

| Configuration | Weight Size | Held-out PPL | Mean KLD vs. BF16 | Same Top Token | 20-Task Accuracy | Avg Prefill | Avg Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Before**: naive `Q4_K_M`, `q4_0` KV, `ub128`, `6t/6bt` (`effort=off`) | 15.8 GiB | 2.1832 | 0.02903 | 93.79% | 13/20 (65.0%) | 61.0 tok/s | 8.71 tok/s |
| **After (fast)**: `Q4_K_M-imatrix`, `q8_0` KV, `ub512`, `8t/12bt` (`effort=off`) | 17.2 GiB | 2.1696 | 0.01200 (-58.7%) | 96.21% | 14/20 (70.0%) | 85.1 tok/s | 7.82 tok/s |
| **After (default)**: `Q4_K_M-imatrix`, `q8_0` KV, `ub512`, `8t/12bt` (`effort=low`, budget `768`) | 17.2 GiB | 2.1696 | 0.01200 (-58.7%) | 96.21% | **17/20 (85.0%)** | **89.1 tok/s** | 7.63 tok/s |
| **After (high)**: `Q6_K-imatrix`, `q8_0` KV, `ub512`, `8t/12bt` (`effort=high`, budget `2048`) | 21.6 GiB | **2.1395** | **0.00187 (-93.5%)** | **97.45%** | 5/5 on hard misses + tools/long-ctx | **99.4 tok/s** | 5.99 tok/s |

In an earlier fixed-layer bring-up run with 72-token samples on AC power, 16 GPU layers + 3 MTP draft tokens at 16K context measured 6.77–7.98 tok/s with 710 MiB VRAM free.

The installed CLI was also tested in a disposable project with a failing subtotal calculation. Qwen read the Python file, proposed the one-line fix, applied it after confirmation, ran the project's two unit tests after confirmation and streamed the passing result. An independent rerun passed both tests.

## Model provenance and rebuild

The downloader pins Qwen's original BF16 checkpoint to revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. It verifies the published SHA-256 of every weight shard and the Git blob IDs of the accompanying files. The converter builds a local text GGUF from that checkpoint and quantizes it to Q4_K_M. The GPU runs part of the model and the CPU runs the rest. This harness accepts text and terminal tool output. [Qwen source checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [Pinned b12927 conversion tools](https://github.com/ggml-org/llama.cpp/releases/tag/b12927)

On this x86-64 Linux machine, the setup uses an NVIDIA driver, Rust, Python 3, uv, curl and Git. Allow about 130 GiB of free disk for the original weights, temporary BF16 conversion, quantized output and build files. The converter removes its temporary BF16 GGUF after success and keeps the publisher checkpoint. The Python environment is for conversion. Normal sessions run the Rust CLI and native inference server.

```bash
# From the repository root
python3 scripts/download.py 27b
bash scripts/runtime.sh install
bash scripts/runtime.sh install-converter
bash scripts/runtime.sh convert Q4_K_M  # builds Q4_K_M(-imatrix) with DeltaNet tensor protection
# Optional: build Q6_K(-imatrix) weights locally for /effort high (~21.6 GiB):
# bash scripts/runtime.sh convert Q6_K
. "$HOME/.cargo/env"
cargo install --locked --path . --root "$HOME/.local"
luma doctor
```

The model and runtime default to `~/.local/share/luma`. Upgrading a Qwork installation reuses its existing data and settings when the Luma directories are absent. `luma doctor` reports the paths in use. To install elsewhere, set `LUMA_DATA` for all setup commands and luma, then check the paths in your settings file. Rerunning the downloader verifies existing files and resumes partial downloads. Use `--replace` to authorize replacement of an existing file that differs from the pinned copy. If `Qwen3.8-27B.imatrix` is present in the models directory, `scripts/runtime.sh convert` applies it automatically alongside BF16 `ssm_beta_alpha` and `Q8_0`/`Q6_K` attention/LM/MTP protection. The verified imatrix artifacts are published on Hugging Face at [`blue1ambient/Qwen3.8-27B-Luma-GGUF`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF) (so you can download them directly into `~/.local/share/luma/models/` without needing 130 GiB for BF16 conversion, or reproduce them locally with the commands above):

- `Qwen3.8-27B-Q4_K_M-imatrix.gguf` (`18,516,160,960` bytes, `17.24 GiB`): SHA-256 `e5180db10c94c2a2a23b6b97793383d6ba0517283a31e26fdf842c1bc0290c90`
- `Qwen3.8-27B-Q6_K-imatrix.gguf` (`23,211,160,000` bytes, `21.61 GiB`): SHA-256 `933a092ee730f989c35cf3631ee2bbd43be19476128572292cec106e40269892`

Their embedded chat template matches the original Qwen template byte for byte. To recheck a file, run `sha256sum -c Qwen3.8-27B-Q4_K_M-imatrix.gguf.sha256` from the models directory. See [docs/paper.md](paper.md) for the complete quantization research report.
